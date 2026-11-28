"""ICAO 1993 International Standard Atmosphere and 4D meteorological wind/temperature interpolation."""

from __future__ import annotations

import math

import numba as nb
import numpy as np
import xarray as xr

from mh370.lib.constants import (
    DRY_AIR_R_J_KG_K,
    FT_TO_M,
    G0_MPS2,
    GAMMA_AIR,
    ISA_P0_PA,
    ISA_T0_K,
)


@nb.njit(cache=True, fastmath=False)
def isa_state(altitude_ft: float) -> tuple[float, float, float, float]:
    """ICAO 1993 ISA (temperature_K, pressure_Pa, density_kg_m3, speed_of_sound_mps) up to 20 km (65,617 ft)."""
    h_m = altitude_ft * FT_TO_M
    if h_m < -2000.0 or h_m > 32000.0:
        return math.nan, math.nan, math.nan, math.nan
    if h_m <= 11_000.0:
        t_k = ISA_T0_K - 0.0065 * h_m
        p_pa = ISA_P0_PA * (t_k / ISA_T0_K) ** (G0_MPS2 / (0.0065 * DRY_AIR_R_J_KG_K))
    elif h_m <= 20_000.0:
        t_k = 216.65
        p_11 = ISA_P0_PA * (216.65 / ISA_T0_K) ** (G0_MPS2 / (0.0065 * DRY_AIR_R_J_KG_K))
        p_pa = p_11 * math.exp(-G0_MPS2 * (h_m - 11_000.0) / (DRY_AIR_R_J_KG_K * 216.65))
    else:
        t_k = 216.65 + 0.001 * (h_m - 20_000.0)
        p_11 = ISA_P0_PA * (216.65 / ISA_T0_K) ** (G0_MPS2 / (0.0065 * DRY_AIR_R_J_KG_K))
        p_20 = p_11 * math.exp(-G0_MPS2 * 9_000.0 / (DRY_AIR_R_J_KG_K * 216.65))
        p_pa = p_20 * (t_k / 216.65) ** (-G0_MPS2 / (0.001 * DRY_AIR_R_J_KG_K))
    rho = p_pa / (DRY_AIR_R_J_KG_K * t_k)
    a_mps = math.sqrt(GAMMA_AIR * DRY_AIR_R_J_KG_K * t_k)
    return t_k, p_pa, rho, a_mps


@nb.njit(cache=True, fastmath=False)
def ambient_density_and_sound_speed(altitude_ft: float, temperature_k: float) -> tuple[float, float, float]:
    """Return (pressure_Pa, density_kg_m3, speed_of_sound_mps) at pressure altitude_ft and actual temperature_k."""
    _t_isa, p_pa, _rho_isa, _a_isa = isa_state(altitude_ft)
    if math.isnan(p_pa) or math.isnan(temperature_k) or temperature_k <= 0.0:
        return math.nan, math.nan, math.nan
    rho = p_pa / (DRY_AIR_R_J_KG_K * temperature_k)
    a_mps = math.sqrt(GAMMA_AIR * DRY_AIR_R_J_KG_K * temperature_k)
    return p_pa, rho, a_mps


@nb.njit(cache=True, fastmath=False)
def _axis_bracket(axis: np.ndarray, x: float) -> tuple[int, float]:
    """Locate (i0, weight) on strictly ascending axis; returns (-1, nan) if x lies outside [axis[0], axis[-1]]."""
    n = axis.shape[0]
    if math.isnan(x) or x < axis[0] or x > axis[n - 1]:
        return -1, math.nan
    if x == axis[n - 1]:
        return n - 2, 1.0
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if axis[mid] <= x:
            lo = mid
        else:
            hi = mid
    w = (x - axis[lo]) / (axis[lo + 1] - axis[lo])
    return lo, w


@nb.njit(cache=True, fastmath=False)
def interp_4d_atmosphere(
    unix_s: float,
    altitude_ft: float,
    lat_deg: float,
    lon_deg: float,
    t_axis: np.ndarray,
    alt_axis: np.ndarray,
    lat_axis: np.ndarray,
    lon_axis: np.ndarray,
    temp_k_grid: np.ndarray,
    u_mps_grid: np.ndarray,
    v_mps_grid: np.ndarray,
    periodic_lon: bool,
) -> tuple[float, float, float]:
    """4D multilinear interpolation of (temperature_K, u_wind_mps, v_wind_mps).

    Never clamps out-of-bounds queries: any coordinate outside the domain returns (nan, nan, nan).
    """
    it, wt = _axis_bracket(t_axis, unix_s)
    if it < 0:
        return math.nan, math.nan, math.nan
    ia, wa = _axis_bracket(alt_axis, altitude_ft)
    if ia < 0:
        return math.nan, math.nan, math.nan
    ilat, wlat = _axis_bracket(lat_axis, lat_deg)
    if ilat < 0:
        return math.nan, math.nan, math.nan

    lon_q = lon_deg
    if periodic_lon:
        lon_q = lon_axis[0] + ((lon_deg - lon_axis[0]) % 360.0)
        nlon = lon_axis.shape[0]
        step_lon = lon_axis[1] - lon_axis[0]
        if lon_q > lon_axis[nlon - 1]:
            ilon = nlon - 1
            ilon1 = 0
            wlon = (lon_q - lon_axis[nlon - 1]) / step_lon
        else:
            ilon, wlon = _axis_bracket(lon_axis, lon_q)
            if ilon < 0:
                return math.nan, math.nan, math.nan
            ilon1 = ilon + 1
    else:
        if lon_q < lon_axis[0] and lon_axis[lon_axis.shape[0] - 1] > 180.0:
            lon_q = lon_q + 360.0
        ilon, wlon = _axis_bracket(lon_axis, lon_q)
        if ilon < 0:
            return math.nan, math.nan, math.nan
        ilon1 = ilon + 1

    t_acc = 0.0
    u_acc = 0.0
    v_acc = 0.0
    for dt_i in range(2):
        ct = (1.0 - wt) if dt_i == 0 else wt
        ti = it + dt_i
        for da_i in range(2):
            cta = ct * ((1.0 - wa) if da_i == 0 else wa)
            ai = ia + da_i
            for dlat_i in range(2):
                ctal = cta * ((1.0 - wlat) if dlat_i == 0 else wlat)
                li = ilat + dlat_i
                c0 = ctal * (1.0 - wlon)
                c1 = ctal * wlon
                t_acc += c0 * temp_k_grid[ti, ai, li, ilon] + c1 * temp_k_grid[ti, ai, li, ilon1]
                u_acc += c0 * u_mps_grid[ti, ai, li, ilon] + c1 * u_mps_grid[ti, ai, li, ilon1]
                v_acc += c0 * v_mps_grid[ti, ai, li, ilon] + c1 * v_mps_grid[ti, ai, li, ilon1]
    return t_acc, u_acc, v_acc


class AtmosphereField:
    """4D gridded wind and temperature field backed by xarray and Numba."""

    def __init__(self, ds: xr.Dataset) -> None:
        ds_sorted = ds.sortby(["unix_s", "altitude_ft", "lat", "lon"])
        self.t_axis = np.ascontiguousarray(ds_sorted["unix_s"].values, dtype=np.float64)
        self.alt_axis = np.ascontiguousarray(ds_sorted["altitude_ft"].values, dtype=np.float64)
        self.lat_axis = np.ascontiguousarray(ds_sorted["lat"].values, dtype=np.float64)
        self.lon_axis = np.ascontiguousarray(ds_sorted["lon"].values, dtype=np.float64)
        self.temp_k = np.ascontiguousarray(ds_sorted["temperature_k"].values, dtype=np.float32)
        self.u_mps = np.ascontiguousarray(ds_sorted["u_wind_mps"].values, dtype=np.float32)
        self.v_mps = np.ascontiguousarray(ds_sorted["v_wind_mps"].values, dtype=np.float32)
        span = (self.lon_axis[-1] - self.lon_axis[0]) + (self.lon_axis[1] - self.lon_axis[0])
        self.periodic_lon = bool(abs(span - 360.0) < 1e-3)

    def sample(self, unix_s: float, altitude_ft: float, lat_deg: float, lon_deg: float) -> tuple[float, float, float]:
        return interp_4d_atmosphere(
            float(unix_s),
            float(altitude_ft),
            float(lat_deg),
            float(lon_deg),
            self.t_axis,
            self.alt_axis,
            self.lat_axis,
            self.lon_axis,
            self.temp_k,
            self.u_mps,
            self.v_mps,
            self.periodic_lon,
        )
