"""Forward simulation of aircraft breakup and 3D water-column sinking dispersion to the seafloor."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import xarray as xr

from mh370 import data
from mh370.lib import constants, ocean


@dataclass
class SettlingFootprintResult:
    impact_lat_deg: float
    impact_lon_deg: float
    seafloor_depth_m: float
    breakup_probs: dict[str, float]
    piece_lat_deg: np.ndarray
    piece_lon_deg: np.ndarray
    piece_east_offset_m: np.ndarray
    piece_north_offset_m: np.ndarray
    piece_class: np.ndarray
    piece_mass_weight: np.ndarray
    sink_duration_s: np.ndarray
    rms_radius_m: float
    p95_radius_m: float


def _sample_spec(spec: Any, rng: np.random.Generator, size: int) -> np.ndarray:
    if isinstance(spec, (int, float)):
        return np.full(size, float(spec), dtype=np.float64)
    if isinstance(spec, dict):
        if "uniform" in spec:
            lo, hi = float(spec["uniform"][0]), float(spec["uniform"][1])
            return rng.uniform(lo, hi, size=size)
        if "log_uniform" in spec:
            lo, hi = float(spec["log_uniform"][0]), float(spec["log_uniform"][1])
            return np.exp(rng.uniform(math.log(lo), math.log(hi), size=size))
    raise ValueError(f"Unsupported breakup parameter spec: {spec!r}")


def breakup_family_probabilities(speed_mps: float, flight_path_angle_deg: float, sel_cfg: dict[str, Any]) -> dict[str, float]:
    """Soft threshold breakup regime probabilities (`intact`, `broken`, `fragmented`) from contact kinematics."""
    v = max(1.0, float(speed_mps))
    vd = abs(v * math.sin(flight_path_angle_deg * constants.DEG_TO_RAD))
    w = float(sel_cfg["log_width"])
    v_int = float(sel_cfg["intact_speed_mps"])
    vd_int = float(sel_cfg["intact_descent_mps"])
    v_frag = float(sel_cfg["fragmented_speed_mps"])

    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, x))))

    p_intact = (1.0 - sigmoid((math.log(max(vd, 0.1)) - math.log(vd_int)) / w)) * (
        1.0 - sigmoid((math.log(v) - math.log(v_int)) / w)
    )
    p_frag = (1.0 - p_intact) * sigmoid((math.log(v) - math.log(v_frag)) / w)
    p_broken = max(0.0, 1.0 - p_intact - p_frag)
    return {"intact": p_intact, "broken": p_broken, "fragmented": p_frag}


def simulate_wreckage_settling(
    lat_deg: float,
    lon_deg: float,
    impact_unix_s: float = 1394238000.0,
    speed_mps: float = 120.0,
    flight_path_angle_deg: float = -15.0,
    heading_deg: float = 185.0,
    n_draws_per_class: int = 128,
    seed: int = 447,
) -> SettlingFootprintResult:
    """Simulate structural breakup and 3D current-advected sinking footprint at `(lat_deg, lon_deg)`."""
    cfg = data.load_breakup_elements()
    bathy = ocean.BathymetryField(data.load_bathymetry_dataset())
    woa = ocean.OceanClimatology(data.load_woa23_dataset())
    ds_3d = xr.open_dataset(data.external_path("bran2020_settling_3d_march2014.nc"), engine="h5netcdf").sortby(
        ["unix_s", "depth_m", "lat", "lon"]
    )

    depth_floor_m = bathy.ocean_depth_m(lat_deg, lon_deg)
    if math.isnan(depth_floor_m) or depth_floor_m < 50.0:
        depth_floor_m = 4000.0

    # Extract local 1D depth profiles of (u_mps, v_mps) and seawater density `rho_w(z)`
    t_near = float(np.clip(impact_unix_s, float(ds_3d["unix_s"].min()), float(ds_3d["unix_s"].max())))
    la_near = float(np.clip(lat_deg, float(ds_3d["lat"].min()), float(ds_3d["lat"].max())))
    lo_near = float(np.clip(lon_deg, float(ds_3d["lon"].min()), float(ds_3d["lon"].max())))
    sub_u = ds_3d["u_mps"].interp(unix_s=t_near, lat=la_near, lon=lo_near).values.astype(np.float64)
    sub_v = ds_3d["v_mps"].interp(unix_s=t_near, lat=la_near, lon=lo_near).values.astype(np.float64)
    bran_z = ds_3d["depth_m"].values.astype(np.float64)
    ds_3d.close()

    valid_uv = np.isfinite(sub_u) & np.isfinite(sub_v)
    if np.any(valid_uv):
        last_valid_u = sub_u[valid_uv][-1]
        last_valid_v = sub_v[valid_uv][-1]
        sub_u = np.where(valid_uv, sub_u, last_valid_u * 0.25)
        sub_v = np.where(valid_uv, sub_v, last_valid_v * 0.25)
    else:
        sub_u = np.zeros_like(bran_z)
        sub_v = np.zeros_like(bran_z)

    woa_z, _c, _csd, woa_rho = woa.profile(lat_deg, lon_deg)
    valid_rho = np.isfinite(woa_rho)
    z_layers = np.linspace(0.0, depth_floor_m, 81)
    dz = z_layers[1] - z_layers[0]
    z_mid = 0.5 * (z_layers[:-1] + z_layers[1:])
    u_z = np.interp(z_mid, bran_z, sub_u)
    v_z = np.interp(z_mid, bran_z, sub_v)
    rho_z = np.interp(z_mid, woa_z[valid_rho], woa_rho[valid_rho]) if np.any(valid_rho) else np.full_like(z_mid, 1028.0)

    b_probs = breakup_family_probabilities(speed_mps, flight_path_angle_deg, cfg["selection"])
    rng = np.random.default_rng(seed)
    families = ["intact", "broken", "fragmented"]
    fam_p = np.array([b_probs[f] for f in families], dtype=np.float64)
    fam_p = fam_p / np.sum(fam_p)

    classes = list(cfg["classes"])
    all_e, all_n, all_cls, all_w, all_t = [], [], [], [], []
    hdg_rad = heading_deg * constants.DEG_TO_RAD
    horiz_spd = speed_mps * math.cos(flight_path_angle_deg * constants.DEG_TO_RAD)

    for cls_name in classes:
        base_props = dict(cfg["class"][cls_name])
        fam_draws = rng.choice(families, size=n_draws_per_class, p=fam_p)
        for fam in families:
            mask = fam_draws == fam
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            props = dict(base_props)
            fam_overrides = cfg.get("family", {}).get(fam, {}).get(cls_name, {})
            props.update(fam_overrides)

            stays_afloat = float(_sample_spec(props.get("stays_afloat", 0.0), rng, 1)[0])
            sinks_mask = rng.random(cnt) >= stays_afloat
            ns = int(np.sum(sinks_mask))
            if ns == 0:
                continue

            rho_a = _sample_spec(props["areal_density_kg_m2"], rng, ns)
            rho_m = _sample_spec(props["material_density_kg_m3"], rng, ns)
            cd = _sample_spec(props["drag_coefficient"], rng, ns)
            k_desc = _sample_spec(props["descent_factor"], rng, ns)
            glide_g = _sample_spec(props["glide_ratio"], rng, ns)
            glide_mem = _sample_spec(props["glide_memory_m"], rng, ns)
            carry_s = _sample_spec(props["carry_s"], rng, ns)
            sinks_now_p = float(_sample_spec(props.get("sinks_at_once", 1.0), rng, 1)[0])
            delayed = rng.random(ns) >= sinks_now_p
            float_t = np.where(delayed, _sample_spec(props.get("float_s", 0.0), rng, ns), 0.0)
            mass_share = float(props.get("mass_share", 0.1))

            # Surface momentum carry + temporary float drift before sinking
            lat_spread = float(props.get("carry_lateral", 0.3)) * horiz_spd * carry_s * rng.normal(0.0, 0.35, size=ns)
            fwd_carry = 0.5 * horiz_spd * carry_s
            e_rel = fwd_carry * math.sin(hdg_rad) + lat_spread * math.cos(hdg_rad) + u_z[0] * float_t
            n_rel = fwd_carry * math.cos(hdg_rad) - lat_spread * math.sin(hdg_rad) + v_z[0] * float_t

            # Integrate vertical terminal velocity, horizontal current advection, and hydrodynamic glide across z_mid
            de = e_rel.copy()
            dn = n_rel.copy()
            t_sink = np.zeros(ns, dtype=np.float64)
            beta = rng.uniform(0.0, 2.0 * math.pi, size=ns)

            for zi in range(len(z_mid)):
                rw = rho_z[zi]
                buoy = np.maximum(0.02, 1.0 - rw / rho_m)
                w_term = k_desc * np.sqrt((2.0 * constants.G0_MPS2 * rho_a * buoy) / (rw * cd))
                w_term = np.maximum(w_term, 0.08)
                dt_layer = dz / w_term
                t_sink += dt_layer
                # Ornstein-Uhlenbeck rotation of glide azimuth over characteristic memory scale `glide_mem`
                rot_sd = np.sqrt(2.0 * dz / np.maximum(glide_mem, 1.0))
                beta += rot_sd * rng.normal(0.0, 1.0, size=ns)
                # Subgrid internal-wave current fluctuation ~ 0.03 m/s
                eps_e = rng.normal(0.0, 0.03, size=ns)
                eps_n = rng.normal(0.0, 0.03, size=ns)
                de += (u_z[zi] + eps_e) * dt_layer + dz * glide_g * np.sin(beta)
                dn += (v_z[zi] + eps_n) * dt_layer + dz * glide_g * np.cos(beta)

            all_e.append(de)
            all_n.append(dn)
            all_cls.append(np.full(ns, cls_name, dtype=object))
            all_w.append(np.full(ns, mass_share / max(cnt, 1), dtype=np.float64))
            all_t.append(t_sink + float_t)

    e_arr = np.concatenate(all_e)
    n_arr = np.concatenate(all_n)
    cls_arr = np.concatenate(all_cls)
    w_arr = np.concatenate(all_w)
    w_arr = w_arr / np.sum(w_arr)
    t_arr = np.concatenate(all_t)

    p_lat = lat_deg + (n_arr / constants.MEAN_EARTH_RADIUS_M) * constants.RAD_TO_DEG
    p_lon = lon_deg + (e_arr / (constants.MEAN_EARTH_RADIUS_M * math.cos(lat_deg * constants.DEG_TO_RAD))) * constants.RAD_TO_DEG
    radii = np.hypot(e_arr, n_arr)
    rms_r = float(math.sqrt(np.sum(w_arr * radii * radii)))
    order = np.argsort(radii)
    p95_r = float(radii[order[min(len(order) - 1, int(np.searchsorted(np.cumsum(w_arr[order]), 0.95)))]])

    return SettlingFootprintResult(
        impact_lat_deg=lat_deg,
        impact_lon_deg=lon_deg,
        seafloor_depth_m=depth_floor_m,
        breakup_probs=b_probs,
        piece_lat_deg=p_lat,
        piece_lon_deg=p_lon,
        piece_east_offset_m=e_arr,
        piece_north_offset_m=n_arr,
        piece_class=cls_arr,
        piece_mass_weight=w_arr,
        sink_duration_s=t_arr,
        rms_radius_m=rms_r,
        p95_radius_m=p95_r,
    )
