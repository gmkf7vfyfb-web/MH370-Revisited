"""Ocean properties (TEOS-10 via `gsw`), bathymetry, SOFAR sound-speed, and spherical RK4 Lagrangian drift."""

from __future__ import annotations

import math

import gsw
import numba as nb
import numpy as np
import xarray as xr

from mh370.lib.atmosphere import _axis_bracket
from mh370.lib.constants import DEG_TO_RAD, MEAN_EARTH_RADIUS_M, RAD_TO_DEG


def seawater_sound_speed_and_density(
    salinity_psu: np.ndarray | float,
    temperature_c: np.ndarray | float,
    depth_m: np.ndarray | float,
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute TEOS-10 in-situ sound speed (m/s) and density (kg/m^3) from practical salinity and ITS-90 temperature."""
    p_dbar = gsw.p_from_z(-np.asarray(depth_m, dtype=np.float64), lat_deg)
    sa = gsw.SA_from_SP(salinity_psu, p_dbar, lon_deg, lat_deg)
    ct = gsw.CT_from_t(sa, temperature_c, p_dbar)
    return np.asarray(gsw.sound_speed(sa, ct, p_dbar)), np.asarray(gsw.rho(sa, ct, p_dbar))


@nb.njit(cache=True, fastmath=False)
def interp_2d_grid(
    lat_deg: float,
    lon_deg: float,
    lat_axis: np.ndarray,
    lon_axis: np.ndarray,
    field: np.ndarray,
) -> float:
    """Bilinear interpolation on an ascending (lat, lon) grid; returns NaN outside domain or on masked cells."""
    ilat, wlat = _axis_bracket(lat_axis, lat_deg)
    if ilat < 0:
        return math.nan
    ilon, wlon = _axis_bracket(lon_axis, lon_deg)
    if ilon < 0:
        return math.nan
    v00 = field[ilat, ilon]
    v01 = field[ilat, ilon + 1]
    v10 = field[ilat + 1, ilon]
    v11 = field[ilat + 1, ilon + 1]
    return (1.0 - wlat) * ((1.0 - wlon) * v00 + wlon * v01) + wlat * ((1.0 - wlon) * v10 + wlon * v11)


@nb.njit(cache=True, fastmath=False)
def interp_3d_surface_velocity(
    unix_s: float,
    lat_deg: float,
    lon_deg: float,
    t_axis: np.ndarray,
    lat_axis: np.ndarray,
    lon_axis: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
) -> tuple[float, float]:
    """Trilinear interpolation of (u_mps, v_mps) on (time, lat, lon). Returns (nan, nan) on land or out-of-bounds."""
    it, wt = _axis_bracket(t_axis, unix_s)
    if it < 0:
        return math.nan, math.nan
    ilat, wlat = _axis_bracket(lat_axis, lat_deg)
    if ilat < 0:
        return math.nan, math.nan
    ilon, wlon = _axis_bracket(lon_axis, lon_deg)
    if ilon < 0:
        return math.nan, math.nan

    u_acc = 0.0
    v_acc = 0.0
    w_sum = 0.0
    # Coastal wet-cell renormalization: if adjacent coastal cell is NaN (land) while at least one corner is wet,
    # interpolate smoothly over wet neighbors; if all surrounding corners are land, return NaN (beached).
    for dt_i in range(2):
        ct = (1.0 - wt) if dt_i == 0 else wt
        ti = it + dt_i
        for dlat_i in range(2):
            ctl = ct * ((1.0 - wlat) if dlat_i == 0 else wlat)
            li = ilat + dlat_i
            for dlon_i in range(2):
                w = ctl * ((1.0 - wlon) if dlon_i == 0 else wlon)
                ji = ilon + dlon_i
                u_val = u_grid[ti, li, ji]
                v_val = v_grid[ti, li, ji]
                if not (math.isnan(u_val) or math.isnan(v_val)):
                    u_acc += w * u_val
                    v_acc += w * v_val
                    w_sum += w
    if w_sum < 0.25:
        return math.nan, math.nan
    return u_acc / w_sum, v_acc / w_sum


@nb.njit(cache=True, fastmath=False)
def _total_surface_drift_mps(
    unix_s: float,
    lat_deg: float,
    lon_deg: float,
    cur_t: np.ndarray,
    cur_lat: np.ndarray,
    cur_lon: np.ndarray,
    cur_u: np.ndarray,
    cur_v: np.ndarray,
    wnd_t: np.ndarray,
    wnd_lat: np.ndarray,
    wnd_lon: np.ndarray,
    wnd_u: np.ndarray,
    wnd_v: np.ndarray,
    leeway_alpha: float,
    deflection_rad: float,
) -> tuple[float, float]:
    uc, vc = interp_3d_surface_velocity(unix_s, lat_deg, lon_deg, cur_t, cur_lat, cur_lon, cur_u, cur_v)
    if math.isnan(uc):
        return math.nan, math.nan
    if leeway_alpha == 0.0 or wnd_t.shape[0] == 0:
        return uc, vc
    uw, vw = interp_3d_surface_velocity(unix_s, lat_deg, lon_deg, wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v)
    if math.isnan(uw):
        return math.nan, math.nan
    # Relative windage + Ekman/Stokes deflection angle (Southern Hemisphere deflects left of wind)
    du = uw - uc
    dv = vw - vc
    c = math.cos(deflection_rad)
    s = math.sin(deflection_rad)
    u_leeway = leeway_alpha * (c * du - s * dv)
    v_leeway = leeway_alpha * (s * du + c * dv)
    return uc + u_leeway, vc + v_leeway


@nb.njit(cache=True, parallel=True, fastmath=False)
def advect_surface_ensemble_rk4(
    init_lat_deg: np.ndarray,
    init_lon_deg: np.ndarray,
    t_start_s: float,
    t_end_s: float,
    dt_s: float,
    cur_t: np.ndarray,
    cur_lat: np.ndarray,
    cur_lon: np.ndarray,
    cur_u: np.ndarray,
    cur_v: np.ndarray,
    wnd_t: np.ndarray,
    wnd_lat: np.ndarray,
    wnd_lon: np.ndarray,
    wnd_u: np.ndarray,
    wnd_v: np.ndarray,
    leeway_alpha: float,
    deflection_deg: float,
    diffusivity_m2_s: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel spherical RK4 + Euler-Maruyama subgrid diffusion Lagrangian particle integrator.

    Returns `(final_lat_deg, final_lon_deg, stop_unix_s, status_code)` where:
      - status_code == 0: still afloat at `t_end_s`
      - status_code == 1: beached / entered coastal land cell at `stop_unix_s`
      - status_code == -1: left domain bounds at `stop_unix_s`
    """
    n_p = init_lat_deg.shape[0]
    out_lat = init_lat_deg.copy()
    out_lon = init_lon_deg.copy()
    stop_t = np.full(n_p, t_end_s, dtype=np.float64)
    status = np.zeros(n_p, dtype=np.int8)

    n_steps = max(1, int(math.ceil(abs(t_end_s - t_start_s) / abs(dt_s))))
    h = (t_end_s - t_start_s) / n_steps
    sigma_m = math.sqrt(max(0.0, 2.0 * diffusivity_m2_s * abs(h)))
    defl_rad = deflection_deg * DEG_TO_RAD

    lat_min = cur_lat[0]
    lat_max = cur_lat[cur_lat.shape[0] - 1]
    lon_min = cur_lon[0]
    lon_max = cur_lon[cur_lon.shape[0] - 1]

    for p in nb.prange(n_p):
        # Deterministic per-particle SplitMix64/LCG normal generator for reproducible parallel diffusion
        rng_state = np.uint64(seed + 1) ^ (np.uint64(p + 1) * np.uint64(0x9E3779B97F4A7C15))
        lat = out_lat[p]
        lon = out_lon[p]
        t = t_start_s

        for _ in range(n_steps):
            if lat <= lat_min or lat >= lat_max or lon <= lon_min or lon >= lon_max:
                status[p] = -1
                stop_t[p] = t
                break

            u1, v1 = _total_surface_drift_mps(
                t, lat, lon, cur_t, cur_lat, cur_lon, cur_u, cur_v, wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v, leeway_alpha, defl_rad
            )
            if math.isnan(u1):
                status[p] = 1
                stop_t[p] = t
                break

            c1 = max(math.cos(lat * DEG_TO_RAD), 1e-6)
            dlat1 = (v1 / MEAN_EARTH_RADIUS_M) * RAD_TO_DEG
            dlon1 = (u1 / (MEAN_EARTH_RADIUS_M * c1)) * RAD_TO_DEG

            lat2 = lat + 0.5 * h * dlat1
            lon2 = lon + 0.5 * h * dlon1
            u2, v2 = _total_surface_drift_mps(
                t + 0.5 * h, lat2, lon2, cur_t, cur_lat, cur_lon, cur_u, cur_v, wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v, leeway_alpha, defl_rad
            )
            if math.isnan(u2):
                lat = lat2
                lon = lon2
                status[p] = 1
                stop_t[p] = t + 0.5 * h
                break
            c2 = max(math.cos(lat2 * DEG_TO_RAD), 1e-6)
            dlat2 = (v2 / MEAN_EARTH_RADIUS_M) * RAD_TO_DEG
            dlon2 = (u2 / (MEAN_EARTH_RADIUS_M * c2)) * RAD_TO_DEG

            lat3 = lat + 0.5 * h * dlat2
            lon3 = lon + 0.5 * h * dlon2
            u3, v3 = _total_surface_drift_mps(
                t + 0.5 * h, lat3, lon3, cur_t, cur_lat, cur_lon, cur_u, cur_v, wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v, leeway_alpha, defl_rad
            )
            if math.isnan(u3):
                lat = lat3
                lon = lon3
                status[p] = 1
                stop_t[p] = t + 0.5 * h
                break
            c3 = max(math.cos(lat3 * DEG_TO_RAD), 1e-6)
            dlat3 = (v3 / MEAN_EARTH_RADIUS_M) * RAD_TO_DEG
            dlon3 = (u3 / (MEAN_EARTH_RADIUS_M * c3)) * RAD_TO_DEG

            lat4 = lat + h * dlat3
            lon4 = lon + h * dlon3
            u4, v4 = _total_surface_drift_mps(
                t + h, lat4, lon4, cur_t, cur_lat, cur_lon, cur_u, cur_v, wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v, leeway_alpha, defl_rad
            )
            if math.isnan(u4):
                lat = lat4
                lon = lon4
                status[p] = 1
                stop_t[p] = t + h
                break
            c4 = max(math.cos(lat4 * DEG_TO_RAD), 1e-6)
            dlat4 = (v4 / MEAN_EARTH_RADIUS_M) * RAD_TO_DEG
            dlon4 = (u4 / (MEAN_EARTH_RADIUS_M * c4)) * RAD_TO_DEG

            lat_next = lat + (h / 6.0) * (dlat1 + 2.0 * dlat2 + 2.0 * dlat3 + dlat4)
            lon_next = lon + (h / 6.0) * (dlon1 + 2.0 * dlon2 + 2.0 * dlon3 + dlon4)

            if sigma_m > 0.0:
                rng_state = rng_state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                u_r1 = max(1e-12, (float(rng_state >> np.uint64(11)) * (1.0 / 9007199254740992.0)))
                rng_state = rng_state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                u_r2 = float(rng_state >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                rad = math.sqrt(-2.0 * math.log(u_r1)) * sigma_m
                ang = 2.0 * math.pi * u_r2
                dx_m = rad * math.cos(ang)
                dy_m = rad * math.sin(ang)
                lat_next += (dy_m / MEAN_EARTH_RADIUS_M) * RAD_TO_DEG
                lon_next += (dx_m / (MEAN_EARTH_RADIUS_M * max(math.cos(lat_next * DEG_TO_RAD), 1e-6))) * RAD_TO_DEG

            lat = lat_next
            lon = lon_next
            t += h

        out_lat[p] = lat
        out_lon[p] = lon
    return out_lat, out_lon, stop_t, status


@nb.njit(cache=True, parallel=True, fastmath=False)
def advect_surface_snapshots_rk4(
    init_lat_deg: np.ndarray,
    init_lon_deg: np.ndarray,
    snapshot_times_s: np.ndarray,
    dt_s: float,
    cur_t: np.ndarray,
    cur_lat: np.ndarray,
    cur_lon: np.ndarray,
    cur_u: np.ndarray,
    cur_v: np.ndarray,
    wnd_t: np.ndarray,
    wnd_lat: np.ndarray,
    wnd_lon: np.ndarray,
    wnd_u: np.ndarray,
    wnd_v: np.ndarray,
    leeway_alpha: float,
    deflection_deg: float,
    diffusivity_m2_s: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Advect surface ensemble across ascending `snapshot_times_s`, recording `(snap_lat, snap_lon)` at each epoch.

    Once a particle beaches (`status == 1`), its position remains fixed at the coastal stranding site for
    subsequent snapshots so delayed beach discoveries are naturally captured alongside oceanic island passages.
    """
    n_p = init_lat_deg.shape[0]
    n_snap = snapshot_times_s.shape[0]
    snap_lat = np.empty((n_p, n_snap), dtype=np.float32)
    snap_lon = np.empty((n_p, n_snap), dtype=np.float32)
    stop_t = np.full(n_p, snapshot_times_s[n_snap - 1], dtype=np.float64)
    status = np.zeros(n_p, dtype=np.int8)

    defl_rad = deflection_deg * DEG_TO_RAD
    lat_min = cur_lat[0]
    lat_max = cur_lat[cur_lat.shape[0] - 1]
    lon_min = cur_lon[0]
    lon_max = cur_lon[cur_lon.shape[0] - 1]

    for p in nb.prange(n_p):
        rng_state = np.uint64(seed + 1) ^ (np.uint64(p + 1) * np.uint64(0x9E3779B97F4A7C15))
        lat = init_lat_deg[p]
        lon = init_lon_deg[p]
        snap_lat[p, 0] = np.float32(lat)
        snap_lon[p, 0] = np.float32(lon)
        stopped = False

        for s_idx in range(n_snap - 1):
            t0 = snapshot_times_s[s_idx]
            t1 = snapshot_times_s[s_idx + 1]
            if not stopped:
                n_steps = max(1, int(math.ceil((t1 - t0) / dt_s)))
                h = (t1 - t0) / n_steps
                sigma_m = math.sqrt(max(0.0, 2.0 * diffusivity_m2_s * h))
                t = t0
                for _ in range(n_steps):
                    if lat <= lat_min or lat >= lat_max or lon <= lon_min or lon >= lon_max:
                        status[p] = -1
                        stop_t[p] = t
                        stopped = True
                        break
                    u1, v1 = _total_surface_drift_mps(
                        t, lat, lon, cur_t, cur_lat, cur_lon, cur_u, cur_v, wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v, leeway_alpha, defl_rad
                    )
                    if math.isnan(u1):
                        status[p] = 1
                        stop_t[p] = t
                        stopped = True
                        break
                    c1 = max(math.cos(lat * DEG_TO_RAD), 1e-6)
                    dlat1 = (v1 / MEAN_EARTH_RADIUS_M) * RAD_TO_DEG
                    dlon1 = (u1 / (MEAN_EARTH_RADIUS_M * c1)) * RAD_TO_DEG

                    lat2 = lat + 0.5 * h * dlat1
                    lon2 = lon + 0.5 * h * dlon1
                    u2, v2 = _total_surface_drift_mps(
                        t + 0.5 * h, lat2, lon2, cur_t, cur_lat, cur_lon, cur_u, cur_v, wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v, leeway_alpha, defl_rad
                    )
                    if math.isnan(u2):
                        lat, lon = lat2, lon2
                        status[p] = 1
                        stop_t[p] = t + 0.5 * h
                        stopped = True
                        break
                    c2 = max(math.cos(lat2 * DEG_TO_RAD), 1e-6)
                    dlat2 = (v2 / MEAN_EARTH_RADIUS_M) * RAD_TO_DEG
                    dlon2 = (u2 / (MEAN_EARTH_RADIUS_M * c2)) * RAD_TO_DEG

                    lat3 = lat + 0.5 * h * dlat2
                    lon3 = lon + 0.5 * h * dlon2
                    u3, v3 = _total_surface_drift_mps(
                        t + 0.5 * h, lat3, lon3, cur_t, cur_lat, cur_lon, cur_u, cur_v, wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v, leeway_alpha, defl_rad
                    )
                    if math.isnan(u3):
                        lat, lon = lat3, lon3
                        status[p] = 1
                        stop_t[p] = t + 0.5 * h
                        stopped = True
                        break
                    c3 = max(math.cos(lat3 * DEG_TO_RAD), 1e-6)
                    dlat3 = (v3 / MEAN_EARTH_RADIUS_M) * RAD_TO_DEG
                    dlon3 = (u3 / (MEAN_EARTH_RADIUS_M * c3)) * RAD_TO_DEG

                    lat4 = lat + h * dlat3
                    lon4 = lon + h * dlon3
                    u4, v4 = _total_surface_drift_mps(
                        t + h, lat4, lon4, cur_t, cur_lat, cur_lon, cur_u, cur_v, wnd_t, wnd_lat, wnd_lon, wnd_u, wnd_v, leeway_alpha, defl_rad
                    )
                    if math.isnan(u4):
                        lat, lon = lat4, lon4
                        status[p] = 1
                        stop_t[p] = t + h
                        stopped = True
                        break
                    c4 = max(math.cos(lat4 * DEG_TO_RAD), 1e-6)
                    dlat4 = (v4 / MEAN_EARTH_RADIUS_M) * RAD_TO_DEG
                    dlon4 = (u4 / (MEAN_EARTH_RADIUS_M * c4)) * RAD_TO_DEG

                    lat_next = lat + (h / 6.0) * (dlat1 + 2.0 * dlat2 + 2.0 * dlat3 + dlat4)
                    lon_next = lon + (h / 6.0) * (dlon1 + 2.0 * dlon2 + 2.0 * dlon3 + dlon4)

                    if sigma_m > 0.0:
                        rng_state = rng_state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                        u_r1 = max(1e-12, (float(rng_state >> np.uint64(11)) * (1.0 / 9007199254740992.0)))
                        rng_state = rng_state * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                        u_r2 = float(rng_state >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                        rad = math.sqrt(-2.0 * math.log(u_r1)) * sigma_m
                        ang = 2.0 * math.pi * u_r2
                        lat_next += (rad * math.sin(ang) / MEAN_EARTH_RADIUS_M) * RAD_TO_DEG
                        lon_next += (rad * math.cos(ang) / (MEAN_EARTH_RADIUS_M * max(math.cos(lat_next * DEG_TO_RAD), 1e-6))) * RAD_TO_DEG

                    lat = lat_next
                    lon = lon_next
                    t += h
            snap_lat[p, s_idx + 1] = np.float32(lat)
            snap_lon[p, s_idx + 1] = np.float32(lon)

    return snap_lat, snap_lon, stop_t, status


class BathymetryField:
    """Seafloor elevation (m, negative in ocean) interpolator."""

    def __init__(self, ds: xr.Dataset) -> None:
        ds_s = ds.sortby(["lat", "lon"])
        self.lat_axis = np.ascontiguousarray(ds_s["lat"].values, dtype=np.float64)
        self.lon_axis = np.ascontiguousarray(ds_s["lon"].values, dtype=np.float64)
        self.elevation_m = np.ascontiguousarray(ds_s["elevation_m"].values, dtype=np.float32)

    def elevation(self, lat_deg: float, lon_deg: float) -> float:
        return interp_2d_grid(float(lat_deg), float(lon_deg), self.lat_axis, self.lon_axis, self.elevation_m)

    def ocean_depth_m(self, lat_deg: float, lon_deg: float) -> float:
        elev = self.elevation(lat_deg, lon_deg)
        return max(0.0, -elev) if not math.isnan(elev) else math.nan


class OceanClimatology:
    """3D WOA23 TEOS-10 sound-speed and density climatology."""

    def __init__(self, ds: xr.Dataset) -> None:
        ds_s = ds.sortby(["depth_m", "lat", "lon"])
        self.depth_axis = np.ascontiguousarray(ds_s["depth_m"].values, dtype=np.float64)
        self.lat_axis = np.ascontiguousarray(ds_s["lat"].values, dtype=np.float64)
        self.lon_axis = np.ascontiguousarray(ds_s["lon"].values, dtype=np.float64)
        self.sound_speed_mps = np.ascontiguousarray(ds_s["sound_speed_mps"].values, dtype=np.float32)
        self.sound_speed_sd_mps = np.ascontiguousarray(ds_s["sound_speed_sd_mps"].values, dtype=np.float32)
        self.density_kg_m3 = np.ascontiguousarray(ds_s["density_kg_m3"].values, dtype=np.float32)

    def profile(self, lat_deg: float, lon_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(depth_m, sound_speed_mps, sound_speed_sd_mps, density_kg_m3)` at `(lat_deg, lon_deg)`."""
        nd = len(self.depth_axis)
        c = np.empty(nd, dtype=np.float64)
        c_sd = np.empty(nd, dtype=np.float64)
        rho = np.empty(nd, dtype=np.float64)
        for k in range(nd):
            c[k] = interp_2d_grid(lat_deg, lon_deg, self.lat_axis, self.lon_axis, self.sound_speed_mps[k])
            c_sd[k] = interp_2d_grid(lat_deg, lon_deg, self.lat_axis, self.lon_axis, self.sound_speed_sd_mps[k])
            rho[k] = interp_2d_grid(lat_deg, lon_deg, self.lat_axis, self.lon_axis, self.density_kg_m3[k])
        return self.depth_axis.copy(), c, c_sd, rho

    def sofar_axis(self, lat_deg: float, lon_deg: float) -> tuple[float, float, float]:
        """Return `(axis_depth_m, min_sound_speed_mps, sound_speed_sd_mps)` of the local SOFAR channel."""
        depths, c, c_sd, _rho = self.profile(lat_deg, lon_deg)
        valid = np.isfinite(c) & (depths >= 200.0) & (depths <= 2500.0)
        if not np.any(valid):
            return math.nan, math.nan, math.nan
        idx = np.where(valid)[0][int(np.argmin(c[valid]))]
        return float(depths[idx]), float(c[idx]), float(c_sd[idx])
