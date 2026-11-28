"""Forward simulation of ocean-impact acoustic emission across seafloor textures and Indian Ocean station arrivals.

Calibration gaps below 16 Hz, source-depth Lloyd's mirror sensitivity, and ridge-crossing
transmission-loss scatter keep hydroacoustic non-detection predictive rather than evidential;
this module lives in `mh370.simulations` and does not enter the posterior product.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from mh370 import data
from mh370.lib import constants, earth, ocean


@dataclass(frozen=True)
class SeafloorSubstrate:
    name: str
    density_kg_m3: float
    compressional_speed_mps: float
    attenuation_db_per_wavelength: float
    slope_toward_channel_deg: float


SEAFLOOR_SUBSTRATES: dict[str, SeafloorSubstrate] = {
    "abyssal_pelagic_clay": SeafloorSubstrate("abyssal_pelagic_clay", 1420.0, 1515.0, 0.18, 0.2),
    "calcareous_foram_ooze": SeafloorSubstrate("calcareous_foram_ooze", 1680.0, 1620.0, 0.35, 0.5),
    "terrigenous_silt_sand": SeafloorSubstrate("terrigenous_silt_sand", 1920.0, 1760.0, 0.65, 1.5),
    "basalt_ridge_outcrop": SeafloorSubstrate("basalt_ridge_outcrop", 2650.0, 4800.0, 0.08, 5.5),
}


def _rayleigh_reflection_power(
    grazing_rad: np.ndarray,
    rho_w: float,
    c_w: float,
    substrate: SeafloorSubstrate,
) -> np.ndarray:
    """Plane-wave fluid-fluid Rayleigh power reflection coefficient |R(theta)|^2 with compressional attenuation."""
    sin_th = np.sin(grazing_rad)
    cos_th = np.cos(grazing_rad)
    # Complex sound speed incorporating compressional loss `alpha_db_lambda`: Im(c_b)/Re(c_b) = -alpha / (40 pi log10 e)
    loss_tan = substrate.attenuation_db_per_wavelength / 54.575
    c_b = substrate.compressional_speed_mps * (1.0 - 1j * loss_tan)
    m = substrate.density_kg_m3 / rho_w
    n = c_w / c_b
    vert_b = np.sqrt(n * n - cos_th * cos_th + 0j)
    num = m * sin_th - vert_b
    den = m * sin_th + vert_b
    r_coef = num / np.where(np.abs(den) > 1e-12, den, 1e-12)
    return np.clip(np.abs(r_coef) ** 2, 0.0, 1.0)


def simulate_seafloor_impact_radiation(
    kinetic_energy_gj: float = 10.0,
    source_depth_m: float = 10.0,
    lat_deg: float = -34.5,
    lon_deg: float = 93.5,
    coupling_efficiency_d1: float = 2.26e-3,
    frequencies_hz: tuple[float, ...] = (4.0, 8.0, 12.5, 20.0, 31.5, 50.0),
) -> list[dict[str, float | str]]:
    """Compare acoustic source exposure coupled into the SOFAR waveguide across seafloor textures.

    Models a near-surface dipole-modified impact source (`E_rad = eta * E_K`, one-pole `f^-2` spectrum
    over 1-500 Hz) interacting with local water depth, SOFAR axis depth, Lloyd's mirror surface image,
    bottom slope conversion (`2 * slope` per bounce into horizontal waveguide angles), and substrate
    Rayleigh reflection loss.
    """
    bathy = ocean.BathymetryField(data.load_bathymetry_dataset())
    woa = ocean.OceanClimatology(data.load_woa23_dataset())

    water_depth_m = bathy.ocean_depth_m(lat_deg, lon_deg)
    if math.isnan(water_depth_m) or water_depth_m < 100.0:
        water_depth_m = 4200.0
    axis_depth_m, c_axis, _csd = woa.sofar_axis(lat_deg, lon_deg)
    if math.isnan(c_axis):
        axis_depth_m, c_axis = 1050.0, 1482.0
    depths, c_prof, _, rho_prof = woa.profile(lat_deg, lon_deg)
    c_surf = float(c_prof[0]) if np.isfinite(c_prof[0]) else 1515.0
    rho_w = float(np.nanmean(rho_prof[:10])) if np.any(np.isfinite(rho_prof[:10])) else 1026.5

    # Critical waveguide trapping angle relative to bottom/channel max sound speed (~1535 m/s)
    c_max_trap = max(c_surf + 18.0, c_axis + 45.0)
    theta_trap_max = math.acos(min(0.9999, c_axis / c_max_trap))

    # Total radiated broadband acoustic energy (J) normalised over 1..500 Hz with S(f) ~ 1 / (1 + (f/f0)^2), f0 = 6 Hz
    e_rad_j = coupling_efficiency_d1 * (kinetic_energy_gj * 1e9)
    f_grid = np.linspace(1.0, 500.0, 2000)
    f0 = 6.0
    spec_shape = 1.0 / (1.0 + (f_grid / f0) ** 2)
    spec_norm_j_per_hz = e_rad_j * spec_shape / np.trapezoid(spec_shape, f_grid)

    grazing = np.linspace(0.02, 1.25, 240)
    d_th = grazing[1] - grazing[0]
    results: list[dict[str, float | str]] = []

    for sub_key, sub in SEAFLOOR_SUBSTRATES.items():
        refl = _rayleigh_reflection_power(grazing, rho_w, c_surf, sub)
        slope_rad = sub.slope_toward_channel_deg * constants.DEG_TO_RAD
        # Rays launched downward at `grazing` emerge after one upslope/downslope bottom reflection at `grazing - 2*slope`;
        # those falling below `theta_trap_max` become trapped in the deep sound channel without further bottom bounces!
        after_1_bounce = np.abs(grazing - 2.0 * slope_rad)
        trapped_1 = after_1_bounce <= theta_trap_max
        # Steeper rays require ~3 bottom interactions before stripping or scattering into channel
        effective_transfer = np.where(trapped_1, refl, 0.15 * (refl**3))

        band_sel_db: dict[str, float] = {}
        inband_coupled_j = 0.0
        for fc in frequencies_hz:
            k_w = 2.0 * math.pi * fc / c_surf
            # Lloyd's mirror interference between direct downward ray and pressure-release sea surface image (-1)
            lloyd = 4.0 * np.sin(k_w * source_depth_m * np.sin(grazing)) ** 2
            # Solid-angle-weighted (`cos(theta)`) fraction coupled into waveguide
            coup_frac = float(np.sum(lloyd * effective_transfer * np.cos(grazing)) * d_th)
            s_fc = float(np.interp(fc, f_grid, spec_norm_j_per_hz))
            bw_1_3_oct = fc * (2.0 ** (1.0 / 6.0) - 2.0 ** (-1.0 / 6.0))
            e_band_j = s_fc * bw_1_3_oct * coup_frac
            inband_coupled_j += e_band_j
            # Source Exposure Level (dB re 1 uPa^2 s @ 1 m): I_exp(1m) = E / (4 pi), p^2 dt = rho * c * E / (4 pi)
            p2_s_pa2s = (rho_w * c_axis * max(e_band_j, 1e-30)) / (4.0 * math.pi)
            sel_db = 10.0 * math.log10(p2_s_pa2s * 1e12)
            band_sel_db[f"sel_{fc:g}hz_db"] = round(sel_db, 2)

        tot_p2_s = (rho_w * c_axis * max(inband_coupled_j, 1e-30)) / (4.0 * math.pi)
        tot_sel_db = 10.0 * math.log10(tot_p2_s * 1e12)
        results.append(
            {
                "substrate": sub_key,
                "kinetic_energy_gj": kinetic_energy_gj,
                "water_depth_m": round(water_depth_m, 1),
                "sofar_axis_depth_m": round(axis_depth_m, 1),
                "coupled_inband_energy_j": inband_coupled_j,
                "inband_sel_4_50hz_db_re_1uPa2s": round(tot_sel_db, 2),
                **band_sel_db,
            }
        )
    return results


def simulate_station_arrivals_and_snr(
    lat_deg: float,
    lon_deg: float,
    impact_unix_s: float = 1394238050.0,
    kinetic_energy_gj: float = 8.5,
    stations: tuple[str, ...] = ("H01W", "H08S", "H08N", "IMOS3315", "NEAMS", "SWAMS1"),
) -> list[dict[str, float | str | bool]]:
    """Predict geodesic SOFAR arrival times, bathymetric ridge blockage, and F-35A-scaled SNR margins."""
    sites_df = data.load_hydroacoustics_table("sites")
    obs_df = data.load_hydroacoustics_table("received_observations")
    noise_df = data.load_hydroacoustics_table("noise_estimates")
    bathy = ocean.BathymetryField(data.load_bathymetry_dataset())
    woa = ocean.OceanClimatology(data.load_woa23_dataset())

    # Empirical Metz et al. (2023) F-35A -> Wake Island H11N anchor from standardized `received_observations.csv`
    f35_rows = obs_df.filter(obs_df["evidence_id"] == "E01")
    f35_sel_db = 10.0 * math.log10(float(f35_rows["exposure_Pa2s_30s"].median()) * 1e12)  # ~113.8 dB re 1 uPa^2 s
    f35_ke_gj = 0.90
    r_wake_km = 3295.0

    # Median ambient noise level per station in 4-40 Hz band (1-s RMS Pa -> 30-s exposure dB re 1 uPa^2 s)
    station_nl_db: dict[str, float] = {}
    if "site_id" in noise_df.columns or "station" in noise_df.columns:
        st_col = "site_id" if "site_id" in noise_df.columns else "station"
        for st_code in stations:
            sub = noise_df.filter(noise_df[st_col].cast(str).str.starts_with(st_code))
            if len(sub) > 0 and "median_rms_pa" in sub.columns:
                rms_pa = float(sub["median_rms_pa"].median())
                station_nl_db[st_code] = 10.0 * math.log10(max(rms_pa * rms_pa * 8.0, 1e-12) * 1e12)
    default_nl_db = {"H01W": 94.5, "H08S": 93.0, "H08N": 95.0, "IMOS3315": 103.5, "NEAMS": 98.0, "SWAMS1": 99.5}

    predictions: list[dict[str, float | str | bool]] = []
    for st_code in stations:
        s_rows = sites_df.filter(sites_df["site_id"] == st_code)
        if len(s_rows) == 0:
            continue
        s_row = s_rows.row(0, named=True)
        if s_row["lat"] is None or s_row["lon"] is None:
            continue
        slat, slon = float(s_row["lat"]), float(s_row["lon"])
        az12, back_az, dist_m = earth.geodesic_inverse(lat_deg, lon_deg, slat, slon)
        dist_km = float(dist_m) * 1e-3

        # Sample every ~5 km along the geodesic to integrate SOFAR sound speed and resolve narrow atoll/ridge barriers (e.g. Chagos Bank)
        n_pts = max(240, int(math.ceil(dist_km / 5.0)) + 1)
        pts = earth.GEOD.npts(lon_deg, lat_deg, slon, slat, n_pts - 2)
        path_lons = np.array([lon_deg] + [p[0] for p in pts] + [slon], dtype=np.float64)
        path_lats = np.array([lat_deg] + [p[1] for p in pts] + [slat], dtype=np.float64)
        ds_m = float(dist_m) / (n_pts - 1)
        ds_km = ds_m * 1e-3

        travel_s = 0.0
        travel_var_s2 = 0.0
        min_clearance_m = math.inf
        shallowest_ridge_depth_m = math.inf

        # Exclude only the immediate 18 km mooring slope at the receiver and source
        for k in range(n_pts - 1):
            la_k, lo_k = float(path_lats[k]), float(path_lons[k])
            ax_z, c_ax, c_sd = woa.sofar_axis(la_k, lo_k)
            if math.isnan(c_ax):
                ax_z, c_ax, c_sd = 1050.0, 1483.0, 1.5
            travel_s += ds_m / c_ax
            corr_steps = max(1.0, 500_000.0 / max(ds_m, 1.0))
            travel_var_s2 += corr_steps * ((ds_m * max(c_sd, 0.5) / (c_ax * c_ax)) ** 2)

            s_km = k * ds_km
            if 18.0 <= s_km <= (dist_km - 18.0):
                d_w = bathy.ocean_depth_m(la_k, lo_k)
                if not math.isnan(d_w):
                    shallowest_ridge_depth_m = min(shallowest_ridge_depth_m, d_w)
                    min_clearance_m = min(min_clearance_m, d_w - ax_z)

        blocked = shallowest_ridge_depth_m < 250.0
        ridge_loss_db = 0.0
        if blocked:
            ridge_loss_db = 80.0
        elif min_clearance_m < 0.0:
            # Ridge cuts above SOFAR axis without breaching surface (e.g. Chagos-Laccadive / Broken Ridge)
            ridge_loss_db = min(55.0, 12.0 + 0.045 * abs(min_clearance_m))

        # Cylindrical spreading + low-frequency attenuation (~0.0012 dB/km at 8-20 Hz) + abyssal site penalty (~18 dB vs Misawa slope)
        tl_diff_db = 10.0 * math.log10(r_wake_km / max(dist_km, 10.0)) + 0.0012 * (r_wake_km - dist_km) - 18.0 - ridge_loss_db
        energy_scale_db = 10.0 * math.log10(max(kinetic_energy_gj, 1e-4) / f35_ke_gj)
        nl_db = station_nl_db.get(st_code, default_nl_db.get(st_code, 96.0))
        snr_median_db = f35_sel_db + energy_scale_db + tl_diff_db - nl_db

        predictions.append(
            {
                "station": st_code,
                "range_km": round(dist_km, 1),
                "back_azimuth_deg": round(float(back_az) % 360.0, 2),
                "travel_time_s": round(travel_s, 1),
                "travel_time_sd_s": round(math.sqrt(travel_var_s2), 1),
                "arrival_unix_s": round(impact_unix_s + travel_s, 1),
                "shallowest_midpath_depth_m": round(shallowest_ridge_depth_m, 1),
                "sofar_blocked": bool(blocked),
                "ridge_excess_loss_db": round(ridge_loss_db, 1),
                "predicted_snr_median_db": round(snr_median_db, 1),
                "predicted_snr_90pct_low_db": round(snr_median_db - 18.0, 1),
                "predicted_snr_90pct_high_db": round(snr_median_db + 14.0, 1),
            }
        )
    return predictions
