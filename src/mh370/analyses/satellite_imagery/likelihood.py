"""Conditional forward-advection likelihood of March 2014 Pléiades-1A and COSMO-SkyMed debris clusters."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import xarray as xr

from mh370 import data
from mh370.lib import bayes, constants, ocean


@dataclass(frozen=True)
class ImageryConfig:
    arm: str = "rating5"  # "rating5" | "rating45" | "cosmo_f1_f3"
    n_ensemble_per_sample: int = 32
    kernel_bandwidth_km: float = 38.0
    clutter_floor_density_km2: float = 1e-7
    seed: int = 20140323


def evaluate_satellite_imagery_log_likelihood(
    impacts: bayes.ImpactSamples,
    cfg: ImageryConfig | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate conditional log-likelihood `ln p(z_imagery | x_Impact)` under two surface leeway regimes."""
    cfg = cfg or ImageryConfig()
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

    epochs = data.load_satellite_imagery_epochs()
    if cfg.arm == "cosmo_f1_f3":
        cosmo = data.load_cosmo_contacts().filter(data.pl.col("set") == "F1-F3")
        tgt_lats = cosmo["latitude"].to_numpy().astype(np.float64)
        tgt_lons = cosmo["longitude"].to_numpy().astype(np.float64)
        tgt_w = np.full(len(tgt_lats), 1.0 / len(tgt_lats), dtype=np.float64)
        t_acq = float(epochs.filter(epochs["sensor"] == "COSMO-SkyMed").row(0, named=True)["unix_s"])
    else:
        tgts = data.load_pleiades_targets().filter((data.pl.col("arm") == cfg.arm) & (data.pl.col("rho4") == 0.0))
        tgt_lats = tgts["lat"].to_numpy().astype(np.float64)
        tgt_lons = tgts["lon"].to_numpy().astype(np.float64)
        tgt_w = tgts["w_count"].to_numpy().astype(np.float64)
        tgt_w = tgt_w / np.sum(tgt_w)
        t_acq = float(epochs.filter(epochs["sensor"] == "Pleiades-1A").row(0, named=True)["unix_s"])

    n_imp = len(impacts)
    k_ens = cfg.n_ensemble_per_sample
    init_la = np.repeat(impacts.lat_deg, k_ens).astype(np.float64)
    init_lo = np.repeat(impacts.lon_deg, k_ens).astype(np.float64)
    t_start = float(np.median(impacts.impact_unix_s[np.isfinite(impacts.impact_unix_s)]))

    bw_km = cfg.kernel_bandwidth_km
    norm_2d = 1.0 / (2.0 * math.pi * bw_km * bw_km)
    out: dict[str, np.ndarray] = {}

    for m_idx, (m_name, (alpha, defl)) in enumerate(
        [("nominal_leeway", (0.015, -11.0)), ("high_stokes_leeway", (0.024, -15.0))]
    ):
        f_lat, f_lon, _ft, _fst = ocean.advect_surface_ensemble_rk4(
            init_la, init_lo, t_start, t_acq, 3600.0,
            cur_t, cur_lat, cur_lon, cur_u, cur_v,
            wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v,
            alpha, defl, 25.0, cfg.seed + m_idx,
        )
        f_lat = f_lat.reshape(n_imp, k_ens)
        f_lon = f_lon.reshape(n_imp, k_ens)

        # Mixture KDE density (km^-2) across target cluster centroids
        dens = np.full(n_imp, cfg.clutter_floor_density_km2, dtype=np.float64)
        for tl, tlo, tw in zip(tgt_lats, tgt_lons, tgt_w, strict=True):
            dy_km = (f_lat - tl) * constants.DEG_TO_RAD * (constants.MEAN_EARTH_RADIUS_M * 1e-3)
            dx_km = (f_lon - tlo) * constants.DEG_TO_RAD * (constants.MEAN_EARTH_RADIUS_M * 1e-3) * math.cos(tl * constants.DEG_TO_RAD)
            d2 = dx_km * dx_km + dy_km * dy_km
            dens += tw * norm_2d * np.mean(np.exp(-0.5 * d2 / (bw_km * bw_km)), axis=1)
        out[m_name] = np.log(dens)
    return out
