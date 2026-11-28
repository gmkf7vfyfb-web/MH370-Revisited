"""Forward Lagrangian surface drift likelihood conditioned strictly on confirmed Western Indian Ocean debris finds."""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import math

import numpy as np
import xarray as xr

from mh370 import data
from mh370.lib import bayes, constants, earth, ocean


@dataclass(frozen=True)
class DebrisDriftConfig:
    grid_lat_min: float = -45.0
    grid_lat_max: float = -7.0
    grid_lat_step: float = 2.0
    grid_lon_min: float = 78.0
    grid_lon_max: float = 110.0
    grid_lon_step: float = 2.0
    n_particles_per_node_per_class: int = 96
    dt_advect_s: float = 10_800.0  # 3-hour RK4 step
    diffusivity_m2_s: float = 100.0
    spatial_kernel_km: float = 500.0
    temporal_kernel_days: float = 110.0
    seed: int = 20150729


def _load_basin_forcing() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ds_c = xr.open_dataset(data.external_path("bran2020_basin_surface_2014_2016.nc"), engine="h5netcdf").sortby(["unix_s", "lat", "lon"])
    ds_w = xr.open_dataset(data.external_path("era5_basin_wind10m_2014_2016.nc"), engine="h5netcdf").sortby(["unix_s", "lat", "lon"])
    out = (
        np.ascontiguousarray(ds_c["unix_s"].values, dtype=np.float64),
        np.ascontiguousarray(ds_c["lat"].values, dtype=np.float64),
        np.ascontiguousarray(ds_c["lon"].values, dtype=np.float64),
        np.ascontiguousarray(ds_c["u_mps"].values, dtype=np.float32),
        np.ascontiguousarray(ds_c["v_mps"].values, dtype=np.float32),
        np.ascontiguousarray(ds_w["unix_s"].values, dtype=np.float64),
        np.ascontiguousarray(ds_w["lat"].values, dtype=np.float64),
        np.ascontiguousarray(ds_w["lon"].values, dtype=np.float64),
        np.ascontiguousarray(ds_w["u10_mps"].values, dtype=np.float32),
        np.ascontiguousarray(ds_w["v10_mps"].values, dtype=np.float32),
    )
    ds_c.close()
    ds_w.close()
    return out


def evaluate_debris_drift_log_likelihood(
    impacts: bayes.ImpactSamples,
    cfg: DebrisDriftConfig | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-impact debris drift log-likelihoods under two windage/Stokes deflection parameterizations.

    Returns a dictionary mapping ocean-transport variant name (`"nominal_leeway"`, `"high_stokes_leeway"`)
    to its log-likelihood array over `impacts`, enabling joint marginalization in `mh370.synthesis`.
    """
    cfg = cfg or DebrisDriftConfig()
    cur_t, cur_lat, cur_lon, cur_u, cur_v, wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v = _load_basin_forcing()

    finds_df = data.load_debris_finds()
    primary = finds_df.filter(finds_df["stringent_nine"] == "yes")

    obs_records = []
    for row in primary.iter_rows(named=True):
        d_dt = dt.datetime.fromisoformat(str(row["discovery_start"]) + "T12:00:00+00:00")
        obs_records.append(
            (
                row["object_id"],
                float(row["latitude_deg"]),
                float(row["longitude_deg"]),
                d_dt.timestamp(),
                str(row["motion_class"]),
            )
        )

    lats_grid = np.arange(cfg.grid_lat_min, cfg.grid_lat_max + 0.5 * cfg.grid_lat_step, cfg.grid_lat_step, dtype=np.float64)
    lons_grid = np.arange(cfg.grid_lon_min, cfg.grid_lon_max + 0.5 * cfg.grid_lon_step, cfg.grid_lon_step, dtype=np.float64)
    nlat, nlon = len(lats_grid), len(lons_grid)

    t_release = max(1394238000.0, float(max(cur_t[0], wnd_t[0])) + 60.0)
    t_end = float(min(cur_t[-1], wnd_t[-1]))
    snap_times = np.arange(t_release, t_end, 15.0 * 86400.0, dtype=np.float64)
    if snap_times[-1] < t_end:
        snap_times = np.append(snap_times, t_end)

    # Two distinct surface-transport leeway/Stokes configurations representing structural drift uncertainty
    transport_models = {
        "nominal_leeway": {
            "flaperon": (0.016, -12.0),
            "low_exposure_exterior": (0.011, -10.0),
            "high_windage_interior": (0.028, -8.0),
        },
        "high_stokes_leeway": {
            "flaperon": (0.024, -16.0),
            "low_exposure_exterior": (0.017, -14.0),
            "high_windage_interior": (0.036, -11.0),
        },
    }

    out_by_model: dict[str, np.ndarray] = {}
    sig_d_m = cfg.spatial_kernel_km * 1e3
    sig_t_s = cfg.temporal_kernel_days * 86400.0

    node_ij = [(i, j) for i in range(nlat) for j in range(nlon)]
    n_nodes = len(node_ij)
    k_rep = cfg.n_particles_per_node_per_class
    init_la = np.repeat([lats_grid[i] for i, _ in node_ij], k_rep).astype(np.float64)
    init_lo = np.repeat([lons_grid[j] for _, j in node_ij], k_rep).astype(np.float64)
    n_snaps = len(snap_times)

    for m_idx, (m_name, class_params) in enumerate(transport_models.items()):
        per_class_snaps: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        for c_idx, (c_name, (alpha, defl)) in enumerate(class_params.items()):
            s_lat, s_lon, _f_t, _f_stat = ocean.advect_surface_snapshots_rk4(
                init_lat_deg=init_la,
                init_lon_deg=init_lo,
                snapshot_times_s=snap_times,
                dt_s=cfg.dt_advect_s,
                cur_t=cur_t,
                cur_lat=cur_lat,
                cur_lon=cur_lon,
                cur_u=cur_u,
                cur_v=cur_v,
                wnd_t=wnd_t,
                wnd_lat=wnd_lat,
                wnd_lon=wnd_lon,
                wnd_u=wnd_u,
                wnd_v=wnd_v,
                leeway_alpha=alpha,
                deflection_deg=defl,
                diffusivity_m2_s=cfg.diffusivity_m2_s,
                seed=cfg.seed + 100 * m_idx + c_idx,
            )
            per_class_snaps[c_name] = (
                s_lat.reshape(n_nodes, k_rep, n_snaps),
                s_lon.reshape(n_nodes, k_rep, n_snaps),
            )

        # Condition strictly on positive confirmed Western Indian Ocean recoveries without lack-of-debris penalties
        ll_grid = np.zeros((nlat, nlon), dtype=np.float64)
        for _oid, olat, olon, ot_s, m_cls in obs_records:
            use_cls = m_cls if m_cls in per_class_snaps else "low_exposure_exterior"
            s_la, s_lo = per_class_snaps[use_cls]
            valid_t = np.where(snap_times <= ot_s + 30.0 * 86400.0)[0]
            sub_la = s_la[:, :, valid_t].astype(np.float64)
            sub_lo = s_lo[:, :, valid_t].astype(np.float64)
            sub_ts = snap_times[valid_t][None, None, :]

            dy_m = (sub_la - olat) * constants.DEG_TO_RAD * constants.MEAN_EARTH_RADIUS_M
            dx_m = (sub_lo - olon) * constants.DEG_TO_RAD * constants.MEAN_EARTH_RADIUS_M * math.cos(olat * constants.DEG_TO_RAD)
            dist2_m2 = dx_m * dx_m + dy_m * dy_m
            dt_arr = ot_s - sub_ts
            t_scale = np.where(dt_arr >= 0.0, 1.5 * sig_t_s, 0.75 * sig_t_s)
            kern_t = np.exp(-0.5 * dist2_m2 / (sig_d_m * sig_d_m) - 0.5 * (dt_arr / t_scale) ** 2)
            best_per_particle = np.max(kern_t, axis=2)
            q_node = np.maximum(np.mean(best_per_particle, axis=1).reshape(nlat, nlon), 1e-4)
            ll_grid += np.log(q_node)

        # Bilinearly interpolate `ll_grid` onto `impacts` (assign floor log-likelihood outside release grid)
        ll_samples = np.empty(len(impacts), dtype=np.float64)
        ll_f32 = np.ascontiguousarray(ll_grid, dtype=np.float32)
        ll_floor = float(len(obs_records) * math.log(1e-4))
        for k in range(len(impacts)):
            val = ocean.interp_2d_grid(float(impacts.lat_deg[k]), float(impacts.lon_deg[k]), lats_grid, lons_grid, ll_f32)
            ll_samples[k] = val if not math.isnan(val) else ll_floor
        out_by_model[m_name] = ll_samples

    return out_by_model


def validate_gdp_drifters(horizon_days: float = 10.0) -> dict[str, float | str]:
    """Validate spherical RK4 advection against exact analytical zonal rotation and March 2014 GDP buoys (when cached)."""
    # 1. Exact analytical solid-body spherical rotation invariance check: u(lat) = u_eq * cos(lat), v = 0
    lat_ax = np.linspace(-60.0, 0.0, 61, dtype=np.float64)
    lon_ax = np.linspace(60.0, 120.0, 61, dtype=np.float64)
    t_ax = np.array([0.0, 864_000.0], dtype=np.float64)
    u_eq = 0.50  # m/s at equator
    u_rot = np.broadcast_to((u_eq * np.cos(lat_ax * constants.DEG_TO_RAD))[None, :, None], (2, 61, 61)).astype(np.float32).copy()
    v_rot = np.zeros((2, 61, 61), dtype=np.float32)
    empty_t = np.empty(0, dtype=np.float64)
    empty_2 = np.empty((0, 0, 0), dtype=np.float32)

    test_lats = np.array([-15.0, -30.0, -45.0], dtype=np.float64)
    test_lons = np.array([80.0, 80.0, 80.0], dtype=np.float64)
    f_la, f_lo, _ft, _fst = ocean.advect_surface_ensemble_rk4(
        test_lats, test_lons, 0.0, 864_000.0, 3600.0,
        t_ax, lat_ax, lon_ax, u_rot, v_rot,
        empty_t, empty_t, empty_t, empty_2, empty_2,
        0.0, 0.0, 0.0, 1,
    )
    exact_dlon_deg = (u_eq * 864_000.0 / constants.MEAN_EARTH_RADIUS_M) * constants.RAD_TO_DEG
    rot_lat_err_deg = float(np.max(np.abs(f_la - test_lats)))
    rot_lon_err_deg = float(np.max(np.abs((f_lo - test_lons) - exact_dlon_deg)))

    result: dict[str, float | str] = {
        "analytical_rotation_max_lat_err_deg": rot_lat_err_deg,
        "analytical_rotation_max_lon_err_deg": rot_lon_err_deg,
    }

    gdp_path = data.EXTERNAL_DIR / "gdp_indian_ocean_2014.parquet"
    if not gdp_path.exists():
        result["gdp_buoys_status"] = "not_cached_noaa_aoml_timeout"
        return result

    gdp_df = data.pl.read_parquet(gdp_path)
    ds_c = xr.open_dataset(data.external_path("bran2020_surface_march2014.nc"), engine="h5netcdf").sortby(["unix_s", "lat", "lon"])
    cur_t = np.ascontiguousarray(ds_c["unix_s"].values, dtype=np.float64)
    cur_lat = np.ascontiguousarray(ds_c["lat"].values, dtype=np.float64)
    cur_lon = np.ascontiguousarray(ds_c["lon"].values, dtype=np.float64)
    cur_u = np.ascontiguousarray(ds_c["u_mps"].values, dtype=np.float32)
    cur_v = np.ascontiguousarray(ds_c["v_mps"].values, dtype=np.float32)
    ds_c.close()

    horizon_s = horizon_days * 86400.0
    sep_km = []
    persistence_km = []
    for (_id,), grp in gdp_df.sort("unix_s").group_by("ID", maintain_order=True):
        ts = grp["unix_s"].to_numpy()
        las = grp["latitude"].to_numpy()
        los = grp["longitude"].to_numpy()
        if len(ts) < 2 or ts[0] < cur_t[0]:
            continue
        t_target = ts[0] + horizon_s
        if t_target > cur_t[-1] or ts[-1] < t_target:
            continue
        idx_end = int(np.argmin(np.abs(ts - t_target)))
        if abs(ts[idx_end] - t_target) > 21600.0:
            continue
        f_la, f_lo, _ft, f_st = ocean.advect_surface_ensemble_rk4(
            np.array([float(las[0])]),
            np.array([float(los[0])]),
            float(ts[0]),
            float(ts[idx_end]),
            3600.0,
            cur_t, cur_lat, cur_lon, cur_u, cur_v,
            empty_t, empty_t, empty_t, empty_2, empty_2,
            0.0, 0.0, 0.0, 1,
        )
        if f_st[0] == 0:
            err_m = earth.great_circle_distance_m(float(f_la[0]), float(f_lo[0]), float(las[idx_end]), float(los[idx_end]))
            pers_m = earth.great_circle_distance_m(float(las[0]), float(los[0]), float(las[idx_end]), float(los[idx_end]))
            sep_km.append(err_m * 1e-3)
            persistence_km.append(pers_m * 1e-3)

    result.update(
        {
            "n_drifters": float(len(sep_km)),
            "horizon_days": horizon_days,
            "mean_separation_km": float(np.mean(sep_km)) if sep_km else math.nan,
            "median_separation_km": float(np.median(sep_km)) if sep_km else math.nan,
            "no_advection_displacement_km": float(np.mean(persistence_km)) if persistence_km else math.nan,
        }
    )
    return result
