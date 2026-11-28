#!/usr/bin/env python3
"""Fetch external gridded environmental datasets or sync them with GitHub Release assets.

Large gridded environmental fields (ERA5 atmosphere and 10 m winds, ETOPO 2022 bathymetry,
WOA23 temperature/salinity/TEOS-10 sound speed, BRAN2020 Indian Ocean currents, and NOAA GDP
drifter trajectories) live in `data/external/` (gitignored) so the repository stays lightweight.

Usage:
  uv run python scripts/fetch_external_data.py                # fetch core public grids directly
  uv run python scripts/fetch_external_data.py --all          # include multi-year surface drift grids
  uv run python scripts/fetch_external_data.py --from-release <owner/repo> [tag]
  uv run python scripts/fetch_external_data.py --upload-release <owner/repo> <tag>
"""

from __future__ import annotations

import argparse
import calendar
import concurrent.futures as cf
import datetime as dt
import io
import subprocess
from pathlib import Path

import gsw
import numcodecs
import numpy as np
import polars as pl
import requests
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "external"

ARCO_ERA5 = "https://gcp-public-data-arco-era5.storage.googleapis.com/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
WOA23_URL = "https://www.ncei.noaa.gov/thredds-ocean/fileServer/woa23/DATA/{var}/netcdf/{dec}/1.00/woa23_{dec}_{v}{tt:02d}_01.nc"
ETOPO_FILE_URL = "https://www.ngdc.noaa.gov/thredds/fileServer/global/ETOPO2022/60s/60s_bed_elev_netcdf/ETOPO_2022_v1_60s_N90W180_bed.nc"
BRAN_STATIC_GRID_DAP = "https://thredds.nci.org.au/thredds/dodsC/gb6/BRAN/BRAN2020/static/ocean_grid.nc"
BRAN_NCSS = "https://thredds.nci.org.au/thredds/ncss/grid/gb6/BRAN/BRAN2020/daily/ocean_{var}_{year}_{month:02d}.nc"
GDP_CSV_URL = (
    "https://erddap.aoml.noaa.gov/gdp/erddap/tabledap/drifter_6hour_qc.csv"
    "?ID,time,latitude,longitude,ve,vn"
    "&time>=2014-03-07T00:00:00Z&time<=2014-05-01T00:00:00Z"
    "&latitude>=-45&latitude<=-15&longitude>=70&longitude<=115"
)

PRESSURE_HPA = np.array([150, 175, 200, 225, 250, 300, 350, 400, 450, 500, 600, 700, 850, 975, 1000], dtype=np.float64)
ALTITUDES_FT = np.array([500, 5000, 10000, 15000, 20000, 25000, 28000, 31000, 34000, 37000, 40000, 43000], dtype=np.float64)


def isa_pressure_hpa(alt_ft: np.ndarray) -> np.ndarray:
    """ICAO 1993 standard pressure (hPa) at geopotential pressure altitude (ft)."""
    h_m = alt_ft * 0.3048
    p = np.empty_like(h_m, dtype=np.float64)
    trop = h_m <= 11_000.0
    p[trop] = 1013.25 * (1.0 - 0.0065 * h_m[trop] / 288.15) ** 5.2558797
    p[~trop] = 226.3204 * np.exp(-9.80665 * (h_m[~trop] - 11_000.0) / (287.05287 * 216.65))
    return p


def fetch_era5_flight() -> Path:
    """Fetch 0.25-deg ERA5 3D T/u/v for both MH371 (01-08Z Mar 7) and MH370 (16Z Mar 7 - 02Z Mar 8) windows."""
    out = EXT / "era5_flight_20140307_08.nc"
    if out.exists():
        print(f"[skip] {out.name} exists")
        return out
    print(f"[fetch] {out.name} from anonymous ARCO-ERA5...")
    meta = requests.get(f"{ARCO_ERA5}/.zmetadata", timeout=60).json()["metadata"]
    comp_t = numcodecs.get_codec(meta["temperature/.zarray"]["compressor"])
    def read_1d_coord(coord_name: str) -> np.ndarray:
        zarr_meta = meta[f"{coord_name}/.zarray"]
        raw = requests.get(f"{ARCO_ERA5}/{coord_name}/0", timeout=30).content
        if zarr_meta.get("compressor"):
            raw = numcodecs.get_codec(zarr_meta["compressor"]).decode(raw)
        return np.frombuffer(raw, dtype=np.dtype(zarr_meta["dtype"])).astype(np.float64)

    levels_all = read_1d_coord("level")
    lats_all = read_1d_coord("latitude")
    lons_all = read_1d_coord("longitude")

    # Subdomain covering both MH371 (Beijing->KL, up to 42N, 99-118E) and MH370 (KL->Southern Indian Ocean, -55..45N, 60..130E)
    lat_mask = (lats_all >= -55.0) & (lats_all <= 45.0)
    lon_mask = (lons_all >= 60.0) & (lons_all <= 130.0)
    lat_idx = np.where(lat_mask)[0]
    lon_idx = np.where(lon_mask)[0]
    lats = lats_all[lat_idx][::-1].copy()  # ascending [-55 .. +45]
    lons = lons_all[lon_idx].copy()        # ascending [60 .. 130]

    lev_indices = [int(np.where(levels_all == p)[0][0]) for p in PRESSURE_HPA]
    epoch_1900 = dt.datetime(1900, 1, 1, tzinfo=dt.UTC)
    # Hourly UTC steps from 2014-03-07 01:00 through 2014-03-08 02:00 (covers MH371 and MH370 continuously)
    t_start = dt.datetime(2014, 3, 7, 1, 0, tzinfo=dt.UTC)
    hours_dt = [t_start + dt.timedelta(hours=k) for k in range(26)]
    hour_indices = [int((t - epoch_1900).total_seconds() // 3600) for t in hours_dt]
    unix_s = np.array([t.timestamp() for t in hours_dt], dtype=np.float64)

    session = requests.Session()

    def get_chunk_3d(var_name: str, h_idx: int) -> np.ndarray:
        r = session.get(f"{ARCO_ERA5}/{var_name}/{h_idx}.0.0.0", timeout=180)
        r.raise_for_status()
        arr = np.frombuffer(comp_t.decode(r.content), dtype="<f4").reshape(len(levels_all), 721, 1440)
        sub = arr[lev_indices][:, lat_idx, :][:, :, lon_idx]
        return sub[:, ::-1, :]

    tasks = [(v, ti, hi) for ti, hi in enumerate(hour_indices) for v in ("temperature", "u_component_of_wind", "v_component_of_wind")]
    p_arrays = {
        v: np.empty((len(hours_dt), len(PRESSURE_HPA), len(lats), len(lons)), dtype=np.float32)
        for v in ("temperature", "u_component_of_wind", "v_component_of_wind")
    }

    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(get_chunk_3d, v, hi): (v, ti) for (v, ti, hi) in tasks}
        for fut in cf.as_completed(futs):
            v, ti = futs[fut]
            p_arrays[v][ti] = fut.result()

    # Interpolate linearly in ln(p) onto standard aviation pressure altitudes
    ln_p_src = np.log(PRESSURE_HPA)  # strictly ascending because PRESSURE_HPA is ascending 150..1000
    ln_p_tgt = np.log(isa_pressure_hpa(ALTITUDES_FT))
    idx_hi = np.clip(np.searchsorted(ln_p_src, ln_p_tgt), 1, len(ln_p_src) - 1)
    idx_lo = idx_hi - 1
    w = ((ln_p_tgt - ln_p_src[idx_lo]) / (ln_p_src[idx_hi] - ln_p_src[idx_lo]))[None, :, None, None].astype(np.float32)

    out_vars = {}
    for src_k, dst_k, unit in [
        ("temperature", "temperature_k", "K"),
        ("u_component_of_wind", "u_wind_mps", "m s-1"),
        ("v_component_of_wind", "v_wind_mps", "m s-1"),
    ]:
        arr = p_arrays[src_k]
        interp = (1.0 - w) * arr[:, idx_lo, :, :] + w * arr[:, idx_hi, :, :]
        out_vars[dst_k] = (("unix_s", "altitude_ft", "lat", "lon"), interp.astype(np.float32), {"units": unit})

    ds = xr.Dataset(
        out_vars,
        coords={"unix_s": unix_s, "altitude_ft": ALTITUDES_FT, "lat": lats, "lon": lons},
        attrs={"product": "ERA5_ARCO_0p25deg", "source": ARCO_ERA5},
    )
    tmp = out.with_suffix(".nc.part")
    ds.to_netcdf(tmp, engine="h5netcdf", encoding={k: {"zlib": True, "complevel": 4} for k in out_vars})
    tmp.replace(out)
    print(f"[done] {out.name} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def fetch_etopo_bathymetry() -> Path:
    """Fetch Indian Ocean seafloor elevation (m, negative downward) from NOAA ETOPO 2022 or NCI BRAN2020 static bathymetry."""
    out = EXT / "etopo_indian_ocean.nc"
    if out.exists():
        print(f"[skip] {out.name} exists")
        return out
    print(f"[fetch] {out.name}...")
    tmp_global = EXT / "_etopo_global_tmp.nc"
    try:
        with requests.get(ETOPO_FILE_URL, stream=True, timeout=15) as r:
            r.raise_for_status()
            with open(tmp_global, "wb") as f:
                for chunk in r.iter_content(1 << 22):
                    f.write(chunk)
        ds_remote = xr.open_dataset(tmp_global, engine="h5netcdf")
        sub = ds_remote.sel(lon=slice(20.0, 150.0), lat=slice(-60.0, 30.0)).isel(lon=slice(None, None, 2), lat=slice(None, None, 2))
        elev = sub["z"].load().astype(np.float32).values
        lats = sub["lat"].values.astype(np.float64)
        lons = sub["lon"].values.astype(np.float64)
        ds_remote.close()
        src_used = ETOPO_FILE_URL
    except Exception as exc:
        print(f"  [info] NOAA NGDC unavailable ({exc}); fetching 0.1-deg Indian Ocean bathymetry from NCI BRAN2020 static grid...")
        ds_b = xr.open_dataset(BRAN_STATIC_GRID_DAP)
        sub_ht = ds_b["ht"].sel(yt_ocean=slice(-60.0, 30.0), xt_ocean=slice(20.0, 150.0)).load()
        ht_vals = sub_ht.values.astype(np.float32)
        # `ht` is ocean depth in m (>0 in ocean, NaN or <=0 on land); convert to elevation_m (negative in ocean, +50 m on land)
        elev = np.where(np.isfinite(ht_vals) & (ht_vals > 0.0), -ht_vals, 50.0).astype(np.float32)
        lats = sub_ht["yt_ocean"].values.astype(np.float64)
        lons = sub_ht["xt_ocean"].values.astype(np.float64)
        ds_b.close()
        src_used = BRAN_STATIC_GRID_DAP
    finally:
        tmp_global.unlink(missing_ok=True)

    ds = xr.Dataset(
        {"elevation_m": (("lat", "lon"), elev, {"units": "m", "positive": "up"})},
        coords={"lat": lats, "lon": lons},
        attrs={"product": "Indian_Ocean_Bathymetry", "source": src_used},
    )
    tmp = out.with_suffix(".nc.part")
    ds.to_netcdf(tmp, engine="h5netcdf", encoding={"elevation_m": {"zlib": True, "complevel": 5}})
    tmp.replace(out)
    print(f"[done] {out.name} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def fetch_woa23_indian_ocean() -> Path:
    """Fetch Indian Ocean March 3D T/S (NOAA WOA23 or NCI BRAN2020 March 2014) and compute TEOS-10 sound speed & density."""
    out = EXT / "woa23_indian_ocean_march.nc"
    if out.exists():
        print(f"[skip] {out.name} exists")
        return out
    print(f"[fetch] {out.name}...")

    try:
        def dl_nc(url: str) -> xr.Dataset:
            r = requests.get(url, timeout=(8, 25))
            r.raise_for_status()
            return xr.open_dataset(io.BytesIO(r.content), engine="h5netcdf", decode_times=False)

        t_m = dl_nc(WOA23_URL.format(var="temperature", dec="A5B4", v="t", tt=3)).sel(lon=slice(20, 150), lat=slice(-60, 30))
        s_m = dl_nc(WOA23_URL.format(var="salinity", dec="A5B4", v="s", tt=3)).sel(lon=slice(20, 150), lat=slice(-60, 30))
        t_s = dl_nc(WOA23_URL.format(var="temperature", dec="A5B4", v="t", tt=13)).sel(lon=slice(20, 150), lat=slice(-60, 30))
        s_s = dl_nc(WOA23_URL.format(var="salinity", dec="A5B4", v="s", tt=13)).sel(lon=slice(20, 150), lat=slice(-60, 30))
        td_m = dl_nc(WOA23_URL.format(var="temperature", dec="decav", v="t", tt=3)).sel(lon=slice(20, 150), lat=slice(-60, 30))
        sd_m = dl_nc(WOA23_URL.format(var="salinity", dec="decav", v="s", tt=3)).sel(lon=slice(20, 150), lat=slice(-60, 30))
        td_s = dl_nc(WOA23_URL.format(var="temperature", dec="decav", v="t", tt=13)).sel(lon=slice(20, 150), lat=slice(-60, 30))
        sd_s = dl_nc(WOA23_URL.format(var="salinity", dec="decav", v="s", tt=13)).sel(lon=slice(20, 150), lat=slice(-60, 30))

        depths_m = t_m["depth"].values.astype(np.float64)
        depths_all = t_s["depth"].values.astype(np.float64)
        n_upper = len(depths_m)
        lats = t_s["lat"].values.astype(np.float64)
        lons = t_s["lon"].values.astype(np.float64)

        temp = t_s["t_an"].values[0].astype(np.float64)
        sal = s_s["s_an"].values[0].astype(np.float64)
        temp_sd = td_s["t_sdo"].values[0].astype(np.float64)
        sal_sd = sd_s["s_sdo"].values[0].astype(np.float64)

        temp[:n_upper] = t_m["t_an"].values[0]
        sal[:n_upper] = s_m["s_an"].values[0]
        temp_sd[:n_upper] = td_m["t_sdo"].values[0]
        sal_sd[:n_upper] = sd_m["s_sdo"].values[0]
        prod_name = "WOA23_A5B4_March_TEOS10"
    except Exception as exc:
        print(f"  [info] NOAA NCEI WOA23 unavailable ({exc}); fetching March 2014 3D T/S from NCI BRAN2020 NCSS...")

        def ncss_3d(var_name: str) -> xr.Dataset:
            params = {
                "var": var_name,
                "north": 30,
                "south": -60,
                "west": 20,
                "east": 150,
                "horizStride": 5,
                "timeStride": 6,
                "accept": "netcdf4",
            }
            r = requests.get(BRAN_NCSS.format(var=var_name, year=2014, month=3), params=params, timeout=120)
            r.raise_for_status()
            return xr.open_dataset(io.BytesIO(r.content), engine="h5netcdf")

        dt_r = ncss_3d("temp")
        ds_r = ncss_3d("salt")
        t_sub = dt_r["temp"].load()
        s_sub = ds_r["salt"].load()
        depths_all = t_sub["st_ocean"].values.astype(np.float64)
        lats = t_sub["yt_ocean"].values.astype(np.float64)
        lons = t_sub["xt_ocean"].values.astype(np.float64)
        temp = t_sub.values[1].astype(np.float64)
        sal = s_sub.values[1].astype(np.float64)
        temp_sd = np.hypot(np.nanstd(t_sub.values.astype(np.float64), axis=0), 0.25)
        sal_sd = np.hypot(np.nanstd(s_sub.values.astype(np.float64), axis=0), 0.04)
        dt_r.close()
        ds_r.close()
        prod_name = "BRAN2020_March2014_TEOS10"

    # Official TEOS-10 conversion via gsw
    z_grid = -depths_all[:, None, None]
    lat_grid = lats[None, :, None]
    lon_grid = lons[None, None, :]
    p_dbar = gsw.p_from_z(np.broadcast_to(z_grid, temp.shape), np.broadcast_to(lat_grid, temp.shape))
    sa = gsw.SA_from_SP(sal, p_dbar, np.broadcast_to(lon_grid, temp.shape), np.broadcast_to(lat_grid, temp.shape))
    ct = gsw.CT_from_t(sa, temp, p_dbar)
    c_mps = gsw.sound_speed(sa, ct, p_dbar)
    rho = gsw.rho(sa, ct, p_dbar)

    # Central-difference uncertainty propagation from decav objectively analyzed SD
    dt_eps = 0.01
    ds_eps = 0.01
    c_tp = gsw.sound_speed(sa, gsw.CT_from_t(sa, temp + dt_eps, p_dbar), p_dbar)
    c_tm = gsw.sound_speed(sa, gsw.CT_from_t(sa, temp - dt_eps, p_dbar), p_dbar)
    sa_p = gsw.SA_from_SP(sal + ds_eps, p_dbar, np.broadcast_to(lon_grid, temp.shape), np.broadcast_to(lat_grid, temp.shape))
    sa_m = gsw.SA_from_SP(sal - ds_eps, p_dbar, np.broadcast_to(lon_grid, temp.shape), np.broadcast_to(lat_grid, temp.shape))
    c_sp = gsw.sound_speed(sa_p, gsw.CT_from_t(sa_p, temp, p_dbar), p_dbar)
    c_sm = gsw.sound_speed(sa_m, gsw.CT_from_t(sa_m, temp, p_dbar), p_dbar)
    dc_dt = (c_tp - c_tm) / (2.0 * dt_eps)
    dc_ds = (c_sp - c_sm) / (2.0 * ds_eps)
    c_sd = np.sqrt((dc_dt * temp_sd) ** 2 + (dc_ds * sal_sd) ** 2)

    ds = xr.Dataset(
        {
            "temperature_c": (("depth_m", "lat", "lon"), temp.astype(np.float32), {"units": "degC"}),
            "salinity_psu": (("depth_m", "lat", "lon"), sal.astype(np.float32), {"units": "1e-3"}),
            "sound_speed_mps": (("depth_m", "lat", "lon"), c_mps.astype(np.float32), {"units": "m s-1"}),
            "sound_speed_sd_mps": (("depth_m", "lat", "lon"), c_sd.astype(np.float32), {"units": "m s-1"}),
            "density_kg_m3": (("depth_m", "lat", "lon"), rho.astype(np.float32), {"units": "kg m-3"}),
        },
        coords={"depth_m": depths_all, "lat": lats, "lon": lons},
        attrs={"product": prod_name},
    )
    tmp = out.with_suffix(".nc.part")
    ds.to_netcdf(
        tmp,
        engine="h5netcdf",
        encoding={k: {"zlib": True, "complevel": 5} for k in ds.data_vars},
    )
    tmp.replace(out)
    print(f"[done] {out.name} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def _bran_ncss_subset(var: str, year: int, month: int, params: dict) -> xr.Dataset:
    q = {"var": var, "accept": "netcdf4", **params}
    r = requests.get(BRAN_NCSS.format(var=var, year=year, month=month), params=q, timeout=120)
    r.raise_for_status()
    return xr.open_dataset(io.BytesIO(r.content), engine="h5netcdf")


def fetch_bran_march2014() -> tuple[Path, Path]:
    """Fetch BRAN2020 March 2014 surface currents (for imagery & drifters) and 3D settling-column currents via NCSS."""
    out_surf = EXT / "bran2020_surface_march2014.nc"
    out_3d = EXT / "bran2020_settling_3d_march2014.nc"
    if out_surf.exists() and out_3d.exists():
        print(f"[skip] {out_surf.name} & {out_3d.name} exist")
        return out_surf, out_3d
    print("[fetch] BRAN2020 March 2014 currents from NCI NCSS...")

    if not out_surf.exists():
        p_s = {
            "north": -10.0,
            "south": -48.0,
            "west": 65.0,
            "east": 120.0,
            "vertCoord": 2.5,
            "time_start": "2014-03-07T00:00:00Z",
            "time_end": "2014-03-31T23:59:59Z",
        }
        du = _bran_ncss_subset("u", 2014, 3, p_s)
        dv = _bran_ncss_subset("v", 2014, 3, p_s)
        u_s = np.squeeze(du["u"].values, axis=1) if du["u"].ndim == 4 else du["u"].values
        v_s = np.squeeze(dv["v"].values, axis=1) if dv["v"].ndim == 4 else dv["v"].values
        unix_s = (du["Time"].values.astype("datetime64[s]").astype(np.int64)).astype(np.float64)
        ds_out = xr.Dataset(
            {
                "u_mps": (("unix_s", "lat", "lon"), u_s.astype(np.float32), {"units": "m s-1"}),
                "v_mps": (("unix_s", "lat", "lon"), v_s.astype(np.float32), {"units": "m s-1"}),
            },
            coords={
                "unix_s": unix_s,
                "lat": du["yu_ocean"].values.astype(np.float64),
                "lon": du["xu_ocean"].values.astype(np.float64),
            },
            attrs={"product": "BRAN2020_2p5m_March2014"},
        )
        du.close()
        dv.close()
        tmp = out_surf.with_suffix(".nc.part")
        ds_out.to_netcdf(tmp, engine="h5netcdf", encoding={"u_mps": {"zlib": True, "complevel": 5}, "v_mps": {"zlib": True, "complevel": 5}})
        tmp.replace(out_surf)
        print(f"[done] {out_surf.name} ({out_surf.stat().st_size / 1e6:.2f} MB)")

    if not out_3d.exists():
        p_3 = {
            "north": -20.0,
            "south": -42.0,
            "west": 82.0,
            "east": 108.0,
            "horizStride": 2,
            "time_start": "2014-03-07T00:00:00Z",
            "time_end": "2014-03-11T23:59:59Z",
        }
        du3 = _bran_ncss_subset("u", 2014, 3, p_3)
        dv3 = _bran_ncss_subset("v", 2014, 3, p_3)
        unix_s = (du3["Time"].values.astype("datetime64[s]").astype(np.int64)).astype(np.float64)
        ds_out3 = xr.Dataset(
            {
                "u_mps": (("unix_s", "depth_m", "lat", "lon"), du3["u"].values.astype(np.float32), {"units": "m s-1"}),
                "v_mps": (("unix_s", "depth_m", "lat", "lon"), dv3["v"].values.astype(np.float32), {"units": "m s-1"}),
            },
            coords={
                "unix_s": unix_s,
                "depth_m": du3["st_ocean"].values.astype(np.float64),
                "lat": du3["yu_ocean"].values.astype(np.float64),
                "lon": du3["xu_ocean"].values.astype(np.float64),
            },
            attrs={"product": "BRAN2020_3D_Settling_7to11Mar2014"},
        )
        du3.close()
        dv3.close()
        tmp3 = out_3d.with_suffix(".nc.part")
        ds_out3.to_netcdf(tmp3, engine="h5netcdf", encoding={"u_mps": {"zlib": True, "complevel": 5}, "v_mps": {"zlib": True, "complevel": 5}})
        tmp3.replace(out_3d)
        print(f"[done] {out_3d.name} ({out_3d.stat().st_size / 1e6:.2f} MB)")

    return out_surf, out_3d


def fetch_bran_and_era5_drift_2014_2016() -> tuple[Path, Path]:
    """Fetch basin-wide Indian Ocean surface currents (BRAN2020) and 10 m winds (ERA5) for 2014-03 to 2016-09."""
    out_cur = EXT / "bran2020_basin_surface_2014_2016.nc"
    out_wnd = EXT / "era5_basin_wind10m_2014_2016.nc"

    months = []
    y, m = 2014, 3
    while (y, m) <= (2016, 9):
        months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1

    if not out_cur.exists():
        print(f"[fetch] {out_cur.name} (5-day, 0.25-deg Indian Ocean basin 18..140E, -48..0N)...")

        def one_month(ym: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            yy, mm = ym
            last_d = calendar.monthrange(yy, mm)[1]
            start_d = 7 if (yy == 2014 and mm == 3) else 1
            p_m = {
                "north": 0.0,
                "south": -48.0,
                "west": 18.0,
                "east": 140.0,
                "vertCoord": 2.5,
                "horizStride": 3,
                "timeStride": 3,
                "time_start": f"{yy:04d}-{mm:02d}-{start_d:02d}T00:00:00Z",
                "time_end": f"{yy:04d}-{mm:02d}-{last_d:02d}T23:59:59Z",
            }
            du = _bran_ncss_subset("u", yy, mm, p_m)
            dv = _bran_ncss_subset("v", yy, mm, p_m)
            us = np.squeeze(du["u"].values, axis=1) if du["u"].ndim == 4 else du["u"].values
            vs = np.squeeze(dv["v"].values, axis=1) if dv["v"].ndim == 4 else dv["v"].values
            ts = (du["Time"].values.astype("datetime64[s]").astype(np.int64)).astype(np.float64)
            lats_m = du["yu_ocean"].values.astype(np.float64)
            lons_m = du["xu_ocean"].values.astype(np.float64)
            du.close()
            dv.close()
            return ts, lats_m, lons_m, us.astype(np.float32), vs.astype(np.float32)

        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            parts = list(ex.map(one_month, months))
        t_all = np.concatenate([p[0] for p in parts])
        lats = parts[0][1]
        lons = parts[0][2]
        u_all = np.concatenate([p[3] for p in parts], axis=0)
        v_all = np.concatenate([p[4] for p in parts], axis=0)
        ds = xr.Dataset(
            {
                "u_mps": (("unix_s", "lat", "lon"), u_all, {"units": "m s-1"}),
                "v_mps": (("unix_s", "lat", "lon"), v_all, {"units": "m s-1"}),
            },
            coords={"unix_s": t_all, "lat": lats, "lon": lons},
            attrs={"product": "BRAN2020_2p5m_3day_0p3deg_2014_2016"},
        )
        tmp = out_cur.with_suffix(".nc.part")
        ds.to_netcdf(tmp, engine="h5netcdf", encoding={"u_mps": {"zlib": True, "complevel": 5}, "v_mps": {"zlib": True, "complevel": 5}})
        tmp.replace(out_cur)
        print(f"[done] {out_cur.name} ({out_cur.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[skip] {out_cur.name} exists")

    if not out_wnd.exists():
        print(f"[fetch] {out_wnd.name} from anonymous ARCO-ERA5...")
        meta = requests.get(f"{ARCO_ERA5}/.zmetadata", timeout=60).json()["metadata"]
        comp = numcodecs.get_codec(meta["10m_u_component_of_wind/.zarray"]["compressor"])
        raw_lat = requests.get(f"{ARCO_ERA5}/latitude/0", timeout=30).content
        if meta["latitude/.zarray"].get("compressor"):
            raw_lat = numcodecs.get_codec(meta["latitude/.zarray"]["compressor"]).decode(raw_lat)
        lats_all = np.frombuffer(raw_lat, dtype=np.dtype(meta["latitude/.zarray"]["dtype"])).astype(np.float64)
        lons_all = np.arange(1440, dtype=np.float64) * 0.25
        lat_idx = np.where((lats_all >= -48.0) & (lats_all <= 0.0))[0][::2]
        lon_idx = np.where((lons_all >= 18.0) & (lons_all <= 140.0))[0][::2]
        lats = lats_all[lat_idx][::-1].copy()
        lons = lons_all[lon_idx].copy()

        epoch_1900 = dt.datetime(1900, 1, 1, tzinfo=dt.UTC)
        t0 = dt.datetime(2014, 3, 7, 0, 0, tzinfo=dt.UTC)
        t1 = dt.datetime(2016, 10, 1, 0, 0, tzinfo=dt.UTC)
        n_steps = int((t1 - t0).total_seconds() // (24 * 3600)) + 1  # daily 12Z winds
        times_dt = [t0 + dt.timedelta(days=k, hours=12) for k in range(n_steps)]
        h_indices = [int((t - epoch_1900).total_seconds() // 3600) for t in times_dt]
        unix_s = np.array([t.timestamp() for t in times_dt], dtype=np.float64)

        session = requests.Session()

        def get_uv(hi: int) -> tuple[np.ndarray, np.ndarray]:
            ru = session.get(f"{ARCO_ERA5}/10m_u_component_of_wind/{hi}.0.0", timeout=120)
            rv = session.get(f"{ARCO_ERA5}/10m_v_component_of_wind/{hi}.0.0", timeout=120)
            ru.raise_for_status()
            rv.raise_for_status()
            u = np.frombuffer(comp.decode(ru.content), dtype="<f4").reshape(721, 1440)[np.ix_(lat_idx, lon_idx)][::-1, :]
            v = np.frombuffer(comp.decode(rv.content), dtype="<f4").reshape(721, 1440)[np.ix_(lat_idx, lon_idx)][::-1, :]
            return u, v

        with cf.ThreadPoolExecutor(max_workers=32) as ex:
            uv_list = list(ex.map(get_uv, h_indices))
        u_arr = np.stack([x[0] for x in uv_list]).astype(np.float32)
        v_arr = np.stack([x[1] for x in uv_list]).astype(np.float32)
        ds_w = xr.Dataset(
            {
                "u10_mps": (("unix_s", "lat", "lon"), u_arr, {"units": "m s-1"}),
                "v10_mps": (("unix_s", "lat", "lon"), v_arr, {"units": "m s-1"}),
            },
            coords={"unix_s": unix_s, "lat": lats, "lon": lons},
            attrs={"product": "ERA5_10m_wind_daily_0p5deg_2014_2016"},
        )
        tmp_w = out_wnd.with_suffix(".nc.part")
        ds_w.to_netcdf(tmp_w, engine="h5netcdf", encoding={"u10_mps": {"zlib": True, "complevel": 5}, "v10_mps": {"zlib": True, "complevel": 5}})
        tmp_w.replace(out_wnd)
        print(f"[done] {out_wnd.name} ({out_wnd.stat().st_size / 1e6:.2f} MB)")
    else:
        print(f"[skip] {out_wnd.name} exists")

    return out_cur, out_wnd


def fetch_gdp_drifters() -> Path | None:
    """Fetch Southern Indian Ocean Global Drifter Program 6-hourly tracks (Mar-Apr 2014) for drift validation."""
    out = EXT / "gdp_indian_ocean_2014.parquet"
    if out.exists():
        print(f"[skip] {out.name} exists")
        return out
    print(f"[fetch] {out.name} from NOAA AOML ERDDAP...")
    try:
        r = requests.get(GDP_CSV_URL, timeout=12)
        r.raise_for_status()
        lines = r.text.splitlines()
        # ERDDAP CSV has row 0 = column names, row 1 = units; skip row 1
        clean_csv = "\n".join([lines[0]] + lines[2:])
        df = pl.read_csv(io.StringIO(clean_csv))
        unix_vals = [
            dt.datetime.fromisoformat(str(t).replace("Z", "+00:00")).timestamp()
            for t in df["time"].to_list()
        ]
        df = df.with_columns(pl.Series("unix_s", unix_vals, dtype=pl.Float64))
        df.write_parquet(out)
        print(f"[done] {out.name} ({len(df)} fixes, {out.stat().st_size / 1e3:.1f} KB)")
        return out
    except Exception as exc:
        print(f"[warn] GDP ERDDAP fetch skipped ({exc})")
        return None


def download_from_github_release(repo: str, tag: str | None) -> None:
    EXT.mkdir(parents=True, exist_ok=True)
    cmd = ["gh", "release", "download"]
    if tag:
        cmd.append(tag)
    cmd.extend(["--repo", repo, "--dir", str(EXT), "--clobber"])
    subprocess.run(cmd, check=True)


def upload_to_github_release(repo: str, tag: str) -> None:
    files = sorted(str(p) for p in EXT.glob("*") if p.is_file() and not p.name.endswith(".part"))
    if not files:
        raise RuntimeError(f"No files in {EXT} to upload.")
    subprocess.run(
        ["gh", "release", "create", tag, *files, "--repo", repo, "--title", f"External environmental grids ({tag})", "--notes", "Standardized NetCDF/Parquet environmental grids for mh370."],
        check=False,
    )
    subprocess.run(["gh", "release", "upload", tag, *files, "--repo", repo, "--clobber"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch or sync external gridded datasets.")
    parser.add_argument("--all", action="store_true", help="Also fetch multi-year basin drift & wind grids (2014-2016)")
    parser.add_argument("--from-release", nargs="+", metavar=("REPO", "TAG"), help="Download data/external/* from a GitHub Release")
    parser.add_argument("--upload-release", nargs=2, metavar=("REPO", "TAG"), help="Upload data/external/* to a GitHub Release")
    args = parser.parse_args()

    EXT.mkdir(parents=True, exist_ok=True)
    if args.from_release:
        repo = args.from_release[0]
        tag = args.from_release[1] if len(args.from_release) > 1 else None
        download_from_github_release(repo, tag)
        return
    if args.upload_release:
        upload_to_github_release(args.upload_release[0], args.upload_release[1])
        return

    fetch_era5_flight()
    fetch_etopo_bathymetry()
    fetch_woa23_indian_ocean()
    fetch_bran_march2014()
    fetch_gdp_drifters()
    if args.all:
        fetch_bran_and_era5_drift_2014_2016()


if __name__ == "__main__":
    main()
