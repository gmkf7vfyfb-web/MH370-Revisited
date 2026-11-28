"""Forward simulation of floating debris drift through the March 2014 AMSA aerial search polygons.

Because visual detection probability of dispersed, partially submerged debris from search aircraft
is uncalibrated, aerial non-sightings are modeled here as a forward exposure study rather than
multiplied into the Bayesian posterior as negative evidence.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import shapely
import xarray as xr

from mh370 import data
from mh370.lib import ocean


def simulate_surface_search_exposure(
    lat_deg: float = -34.5,
    lon_deg: float = 93.5,
    impact_unix_s: float = 1394238000.0,
    n_particles: int = 256,
    leeway_alpha: float = 0.015,
    deflection_deg: float = -12.0,
    seed: int = 20140318,
) -> dict[str, float | list[dict[str, float | str]]]:
    """Advect a synthetic surface debris cloud from `(lat_deg, lon_deg)` across March 2014 AMSA search days."""
    gdf = data.load_surface_search_2014()
    ds_c = xr.open_dataset(data.external_path("bran2020_surface_march2014.nc"), engine="h5netcdf").sortby(["unix_s", "lat", "lon"])
    ds_w = xr.open_dataset(data.external_path("era5_basin_wind10m_2014_2016.nc"), engine="h5netcdf").sortby(["unix_s", "lat", "lon"])

    cur_t = np.ascontiguousarray(ds_c["unix_s"].values, dtype=np.float64)
    cur_lat = np.ascontiguousarray(ds_c["lat"].values, dtype=np.float64)
    cur_lon = np.ascontiguousarray(ds_c["lon"].values, dtype=np.float64)
    cur_u = np.ascontiguousarray(ds_c["u_mps"].values, dtype=np.float32)
    cur_v = np.ascontiguousarray(ds_c["v_mps"].values, dtype=np.float32)

    wnd_t = np.ascontiguousarray(ds_w["unix_s"].values, dtype=np.float64)
    wnd_lat = np.ascontiguousarray(ds_w["lat"].values, dtype=np.float64)
    wnd_lon = np.ascontiguousarray(ds_w["lon"].values, dtype=np.float64)
    wnd_u = np.ascontiguousarray(ds_w["u10_mps"].values, dtype=np.float32)
    wnd_v = np.ascontiguousarray(ds_w["v10_mps"].values, dtype=np.float32)
    ds_c.close()
    ds_w.close()

    day_geoms: list[tuple[float, shapely.Geometry]] = []
    if "unix_s" in gdf.columns:
        valid_gdf = gdf[gdf["unix_s"].notna()]
        for ts_val, grp in valid_gdf.groupby("unix_s"):
            ts = float(ts_val)
            if cur_t[0] <= ts <= cur_t[-1]:
                day_geoms.append((ts, shapely.union_all(grp.geometry.values)))
    day_geoms.sort(key=lambda x: x[0])

    cur_la = np.full(n_particles, float(lat_deg), dtype=np.float64)
    cur_lo = np.full(n_particles, float(lon_deg), dtype=np.float64)
    t_prev = max(float(impact_unix_s), float(cur_t[0]))

    ever_exposed = np.zeros(n_particles, dtype=np.bool_)
    daily_exposure: list[dict[str, float | str]] = []
    for step_i, (t_day, poly) in enumerate(day_geoms):
        if t_day > t_prev:
            cur_la, cur_lo, _ft, _fst = ocean.advect_surface_ensemble_rk4(
                cur_la, cur_lo, t_prev, t_day, 3600.0,
                cur_t, cur_lat, cur_lon, cur_u, cur_v,
                wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v,
                leeway_alpha, deflection_deg, 20.0, seed + step_i,
            )
            t_prev = t_day
        shapely.prepare(poly)
        inside = shapely.contains_xy(poly, cur_lo, cur_la)
        ever_exposed |= inside
        frac = float(np.mean(inside))
        if frac > 0.0:
            daily_exposure.append(
                {
                    "date_utc": dt.datetime.fromtimestamp(t_day, tz=dt.UTC).strftime("%Y-%m-%d"),
                    "fraction_inside_search_polygon": round(frac, 4),
                }
            )

    return {
        "release_lat_deg": float(lat_deg),
        "release_lon_deg": float(lon_deg),
        "n_search_days_checked": float(len(day_geoms)),
        "ever_overflown_fraction": round(float(np.mean(ever_exposed)), 4),
        "total_particle_day_overlaps": round(sum(float(d["fraction_inside_search_polygon"]) for d in daily_exposure), 4),
        "days_with_overlap": daily_exposure,
    }
