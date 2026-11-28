"""Boeing 777-200ER airspeed conversions, fuel-burn tables, cruise kinematics, and 3-DOF aerodynamic descent."""

from __future__ import annotations

import math
from typing import Any

import numba as nb
import numpy as np

from mh370.lib.atmosphere import _axis_bracket, ambient_density_and_sound_speed, interp_4d_atmosphere, isa_state
from mh370.lib.constants import (
    B777_ASPECT_RATIO,
    B777_WING_AREA_M2,
    DEG_TO_RAD,
    FT_TO_M,
    G0_MPS2,
    ISA_A0_MPS,
    ISA_P0_PA,
    ISA_RHO0_KG_M3,
    M_TO_FT,
    RAD_TO_DEG,
)
from mh370.lib.earth import step_wgs84_enu


@nb.njit(cache=True, fastmath=False)
def mach_to_tas_mps(mach: float, speed_of_sound_mps: float) -> float:
    return mach * speed_of_sound_mps


@nb.njit(cache=True, fastmath=False)
def cas_mps_to_mach(cas_mps: float, pressure_pa: float) -> float:
    """Subsonic Saint-Venant compressible impact-pressure conversion from CAS (m/s) to Mach."""
    if cas_mps <= 0.0 or pressure_pa <= 0.0 or math.isnan(cas_mps) or math.isnan(pressure_pa):
        return math.nan
    qc = ISA_P0_PA * ((1.0 + 0.2 * (cas_mps / ISA_A0_MPS) ** 2) ** 3.5 - 1.0)
    return math.sqrt(5.0 * ((qc / pressure_pa + 1.0) ** (2.0 / 7.0) - 1.0))


@nb.njit(cache=True, fastmath=False)
def mach_to_cas_mps(mach: float, pressure_pa: float) -> float:
    """Subsonic Saint-Venant conversion from Mach and static pressure (Pa) to CAS (m/s)."""
    if mach < 0.0 or pressure_pa <= 0.0 or math.isnan(mach) or math.isnan(pressure_pa):
        return math.nan
    qc = pressure_pa * ((1.0 + 0.2 * mach * mach) ** 3.5 - 1.0)
    return ISA_A0_MPS * math.sqrt(5.0 * ((qc / ISA_P0_PA + 1.0) ** (2.0 / 7.0) - 1.0))


@nb.njit(cache=True, fastmath=False)
def tas_to_eas_mps(tas_mps: float, rho_kg_m3: float) -> float:
    return tas_mps * math.sqrt(max(0.0, rho_kg_m3 / ISA_RHO0_KG_M3))


@nb.njit(cache=True, fastmath=False)
def eas_to_tas_mps(eas_mps: float, rho_kg_m3: float) -> float:
    if rho_kg_m3 <= 0.0 or math.isnan(rho_kg_m3):
        return math.nan
    return eas_mps * math.sqrt(ISA_RHO0_KG_M3 / rho_kg_m3)


@nb.njit(cache=True, fastmath=False)
def resolve_wind_triangle(
    tas_mps: float,
    control_angle_deg: float,
    mode_code: int,
    declination_deg: float,
    u_wind_mps: float,
    v_wind_mps: float,
) -> tuple[float, float, float, float]:
    """Resolve horizontal ground velocity `(v_east_mps, v_north_mps, true_heading_deg, true_track_deg)`.

    `mode_code`:
      0 = constant true heading
      1 = constant magnetic heading (`true_heading = control_angle + declination`)
      2 = constant true track (solve crab angle; returns NaN if crosswind exceeds TAS)
      3 = constant magnetic track (`true_track = control_angle + declination`)
    """
    if math.isnan(tas_mps) or tas_mps <= 0.0 or math.isnan(u_wind_mps) or math.isnan(v_wind_mps):
        return math.nan, math.nan, math.nan, math.nan

    if mode_code == 0 or mode_code == 1:
        hdg_deg = control_angle_deg + (declination_deg if mode_code == 1 else 0.0)
        hdg_rad = hdg_deg * DEG_TO_RAD
        ve = tas_mps * math.sin(hdg_rad) + u_wind_mps
        vn = tas_mps * math.cos(hdg_rad) + v_wind_mps
        trk_deg = (math.atan2(ve, vn) * RAD_TO_DEG) % 360.0
        return ve, vn, hdg_deg % 360.0, trk_deg

    trk_deg = (control_angle_deg + (declination_deg if mode_code == 3 else 0.0)) % 360.0
    trk_rad = trk_deg * DEG_TO_RAD
    tx = math.sin(trk_rad)
    ty = math.cos(trk_rad)
    # Crosswind perpendicular to desired track: w_cross = u_w * cos(trk) - v_w * sin(trk)
    w_along = u_wind_mps * tx + v_wind_mps * ty
    w_cross = u_wind_mps * ty - v_wind_mps * tx
    if abs(w_cross) >= tas_mps:
        return math.nan, math.nan, math.nan, math.nan
    air_along = math.sqrt(tas_mps * tas_mps - w_cross * w_cross)
    gs = air_along + w_along
    if gs <= 0.0:
        return math.nan, math.nan, math.nan, math.nan
    ve = gs * tx
    vn = gs * ty
    ax = ve - u_wind_mps
    ay = vn - v_wind_mps
    hdg_deg = (math.atan2(ax, ay) * RAD_TO_DEG) % 360.0
    return ve, vn, hdg_deg, trk_deg


@nb.njit(cache=True, fastmath=False)
def interp_fuel_table(
    gross_weight_t: float,
    flight_level: float,
    weights_t: np.ndarray,
    fls: np.ndarray,
    values: np.ndarray,
) -> tuple[float, bool]:
    """Bilinear lookup on `(weights_t, flight_levels)` returning `(value, is_extrapolated_or_capped)`.

    Valid cells in the Boeing/Trent 892 performance tables are finite; cells above the weight-dependent
    buffet/thrust ceiling are NaN. If a query exceeds the maximum valid flight level at its gross weight,
    we return `(nan, True)` unless `cap_ceiling` is handled by the caller.
    """
    iw, ww = _axis_bracket(weights_t, gross_weight_t)
    extrap = False
    if iw < 0:
        if gross_weight_t < weights_t[0]:
            iw, ww, extrap = 0, 0.0, True
        elif gross_weight_t > weights_t[weights_t.shape[0] - 1]:
            iw, ww, extrap = weights_t.shape[0] - 2, 1.0, True
        else:
            return math.nan, True

    ifl, wfl = _axis_bracket(fls, flight_level)
    if ifl < 0 or iw + 1 >= values.shape[0] or ifl + 1 >= values.shape[1]:
        return math.nan, True

    v00 = values[iw, ifl]
    v10 = values[iw + 1, ifl]
    if wfl == 0.0:
        if math.isnan(v00) or math.isnan(v10):
            return math.nan, True
        return (1.0 - ww) * v00 + ww * v10, extrap

    v01 = values[iw, ifl + 1]
    v11 = values[iw + 1, ifl + 1]
    if math.isnan(v00) or math.isnan(v01) or math.isnan(v10) or math.isnan(v11):
        return math.nan, True
    val = (1.0 - ww) * ((1.0 - wfl) * v00 + wfl * v01) + ww * ((1.0 - wfl) * v10 + wfl * v11)
    return val, extrap


@nb.njit(cache=True, fastmath=False)
def max_valid_flight_level(gross_weight_t: float, weights_t: np.ndarray, fls: np.ndarray, values: np.ndarray) -> float:
    """Highest flight level with finite fuel-flow data at `gross_weight_t`."""
    w_clamped = min(max(gross_weight_t, weights_t[0]), weights_t[weights_t.shape[0] - 1])
    iw, _ww = _axis_bracket(weights_t, w_clamped)
    best = math.nan
    for j in range(fls.shape[0]):
        if not (math.isnan(values[iw, j]) or math.isnan(values[iw + 1, j])):
            best = fls[j]
    return best


@nb.njit(cache=True, fastmath=False)
def twin_fuel_flow_kg_h(
    gross_mass_kg: float,
    altitude_ft: float,
    mach: float,
    temperature_k: float,
    weights_t: np.ndarray,
    fls: np.ndarray,
    lrc_mach_grid: np.ndarray,
    lrc_ff_per_eng: np.ndarray,
    m084_fls: np.ndarray,
    m084_ff_per_eng: np.ndarray,
    mrc_weights_t: np.ndarray,
    mrc_fls: np.ndarray,
    mrc_mach_grid: np.ndarray,
    mrc_ff_per_eng: np.ndarray,
    hold_weights_t: np.ndarray,
    hold_fls: np.ndarray,
    hold_mach_grid: np.ndarray,
    hold_ff_per_eng: np.ndarray,
) -> tuple[float, bool]:
    """Total two-engine fuel flow (kg/h) using piecewise interpolation across Boeing holding/MRC/LRC/M0.84 tables."""
    gw_t = gross_mass_kg * 1e-3
    fl = altitude_ft * 1e-2
    fl_cap = max_valid_flight_level(gw_t, weights_t, fls, lrc_ff_per_eng)
    if math.isnan(fl_cap):
        return math.nan, True
    extrap = False
    fl_use = fl
    if fl_use > fl_cap:
        fl_use = fl_cap
        extrap = True
    elif fl_use < fls[0]:
        fl_use = fls[0]
        extrap = True

    ff_lrc, ex1 = interp_fuel_table(gw_t, fl_use, weights_t, fls, lrc_ff_per_eng)
    m_lrc, ex2 = interp_fuel_table(gw_t, fl_use, weights_t, fls, lrc_mach_grid)
    ff_84, ex3 = interp_fuel_table(gw_t, fl_use, weights_t, m084_fls, m084_ff_per_eng)
    ff_mrc, _ = interp_fuel_table(gw_t, fl_use, mrc_weights_t, mrc_fls, mrc_ff_per_eng)
    m_mrc, _ = interp_fuel_table(gw_t, fl_use, mrc_weights_t, mrc_fls, mrc_mach_grid)
    ff_hold, _ = interp_fuel_table(gw_t, fl_use, hold_weights_t, hold_fls, hold_ff_per_eng)
    m_hold, _ = interp_fuel_table(gw_t, fl_use, hold_weights_t, hold_fls, hold_mach_grid)
    extrap = extrap or ex1 or ex2

    if math.isnan(ff_lrc) or math.isnan(m_lrc) or math.isnan(temperature_k):
        return math.nan, True

    # Piecewise-linear interpolation along the actual Boeing drag-polar knots (holding -> MRC -> LRC -> M0.84)
    # so sub-LRC speeds follow the flat induced-drag bucket rather than extrapolating the M0.84 transonic wall.
    if mach >= m_lrc:
        if not math.isnan(ff_84) and abs(0.84 - m_lrc) > 1e-4:
            frac = (mach - m_lrc) / (0.84 - m_lrc)
            if frac > 1.5:
                extrap = True
            per_engine = ff_lrc + frac * (ff_84 - ff_lrc)
            extrap = extrap or ex3
        else:
            dm = mach - m_lrc
            per_engine = ff_lrc * (1.0 + 1.8 * dm + 18.0 * dm * dm)
            if dm > 0.02:
                extrap = True
    else:
        if not math.isnan(ff_mrc) and not math.isnan(m_mrc) and (m_lrc - m_mrc) > 1e-4:
            if mach >= m_mrc:
                frac = (mach - m_mrc) / (m_lrc - m_mrc)
                per_engine = ff_mrc + frac * (ff_lrc - ff_mrc)
            elif not math.isnan(ff_hold) and not math.isnan(m_hold) and (m_mrc - m_hold) > 1e-4:
                if mach >= m_hold:
                    frac = (mach - m_hold) / (m_mrc - m_hold)
                    per_engine = ff_hold + frac * (ff_mrc - ff_hold)
                else:
                    # Below holding speed, induced drag rises slowly
                    per_engine = ff_hold * (1.0 + 0.8 * (m_hold - mach))
                    extrap = True
            else:
                per_engine = ff_mrc
        elif not math.isnan(ff_hold) and not math.isnan(m_hold) and (m_lrc - m_hold) > 1e-4:
            frac = max(0.0, (mach - m_hold) / (m_lrc - m_hold))
            per_engine = ff_hold + frac * (ff_lrc - ff_hold)
        else:
            per_engine = ff_lrc * max(0.92, 1.0 + 0.9 * (mach - m_lrc))

    t_isa, _p, _rho, _a = isa_state(altitude_ft)
    dt_isa = temperature_k - t_isa
    f_temp = 1.0 + 0.003 * dt_isa * (1.0 + 0.2 * mach * mach)
    return max(400.0, 2.0 * per_engine * f_temp), extrap


@nb.njit(cache=True, fastmath=False)
def single_engine_fuel_flow_kg_h(
    gross_mass_kg: float,
    altitude_ft: float,
    mach: float,
    temperature_k: float,
    weights_t: np.ndarray,
    fls: np.ndarray,
    inop_ff_total: np.ndarray,
) -> float:
    """Single-engine-operating fuel flow (kg/h). Note `lrc_inop_ff` in the source workbook is already total 1-engine flow."""
    gw_t = gross_mass_kg * 1e-3
    fl = altitude_ft * 1e-2
    fl_cap = max_valid_flight_level(gw_t, weights_t, fls, inop_ff_total)
    if math.isnan(fl_cap):
        return math.nan
    fl_use = min(max(fl, fls[0]), fl_cap)
    ff_1e, _ex = interp_fuel_table(gw_t, fl_use, weights_t, fls, inop_ff_total)
    if math.isnan(ff_1e) or math.isnan(temperature_k):
        return math.nan
    t_isa, _p, _rho, _a = isa_state(altitude_ft)
    dt_isa = temperature_k - t_isa
    f_temp = 1.0 + 0.003 * dt_isa * (1.0 + 0.2 * mach * mach)
    return max(250.0, ff_1e * f_temp)


class B777FuelModel:
    """Boeing 777-200ER / Trent 892 fuel performance wrapper ready for Numba kernels."""

    def __init__(self, fuel_json: dict[str, Any]) -> None:
        self.zfw_kg = float(fuel_json["zfw_kg"])
        self.initial_fuel_1706z_kg = float(fuel_json["initial_fuel_1706z_kg"])
        tbls = fuel_json["tables"]

        def to_grid(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            t = tbls[name]
            w = np.ascontiguousarray(t["weights_t"], dtype=np.float64)
            fl = np.ascontiguousarray(t["flight_levels"], dtype=np.float64)
            arr = np.array(
                [[np.nan if v is None else float(v) for v in row] for row in t["values"]],
                dtype=np.float64,
            )
            if w[1] < w[0]:
                w = w[::-1].copy()
                arr = arr[::-1, :].copy()
            if fl[1] < fl[0]:
                fl = fl[::-1].copy()
                arr = arr[:, ::-1].copy()
            return w, fl, np.ascontiguousarray(arr)

        self.weights_t, self.fls, self.lrc_ff = to_grid("lrc_ff")
        _, _, self.lrc_mach = to_grid("lrc_mach")
        _, self.m084_fls, self.m084_ff = to_grid("m084_ff")
        self.mrc_weights_t, self.mrc_fls, self.mrc_ff = to_grid("mrc_ff")
        _, _, self.mrc_mach = to_grid("mrc_mach")
        self.inop_weights_t, self.inop_fls, self.lrc_inop_ff = to_grid("lrc_inop_ff")
        self.hold_weights_t, self.hold_fls, self.holding_ff = to_grid("holding_ff")
        _, _, self.holding_mach = to_grid("holding_mach")


@nb.njit(cache=True, fastmath=False)
def b777_clean_drag_and_clmax(mach: float, cl: float) -> tuple[float, float]:
    """Boeing 777-200ER compressible clean drag polar and Mach-dependent buffet/stall CL_max."""
    cd0 = 0.0155
    k_ind = 1.0 / (math.pi * B777_ASPECT_RATIO * 0.84)
    wave = 20.0 * (mach - 0.76) ** 4 if mach > 0.76 else 0.0
    cd = cd0 + k_ind * cl * cl + wave
    # Clean wing CL_max decreases from ~1.45 at low speed due to shock-induced separation at transonic Mach
    if mach <= 0.40:
        cl_max = 1.45
    elif mach <= 0.82:
        cl_max = 1.45 - 0.65 * ((mach - 0.40) / 0.42)
    else:
        cl_max = max(0.35, 0.80 - 1.5 * (mach - 0.82))
    return cd, cl_max


@nb.njit(cache=True, fastmath=False)
def _descent_rhs(
    unix_s: float,
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    tas_mps: float,
    gamma_rad: float,
    heading_rad: float,
    mass_kg: float,
    bank_rad: float,
    load_factor_cmd: float,
    t_axis: np.ndarray,
    alt_axis: np.ndarray,
    lat_axis: np.ndarray,
    lon_axis: np.ndarray,
    temp_k_grid: np.ndarray,
    u_mps_grid: np.ndarray,
    v_mps_grid: np.ndarray,
    periodic_lon: bool,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """3-DOF point-mass aerodynamic flight equations of motion with wind drift."""
    alt_ft = max(0.0, alt_m * M_TO_FT)
    temp_k, u_w, v_w = interp_4d_atmosphere(
        unix_s, alt_ft, lat_deg, lon_deg, t_axis, alt_axis, lat_axis, lon_axis, temp_k_grid, u_mps_grid, v_mps_grid, periodic_lon
    )
    if math.isnan(temp_k):
        temp_k, _p_isa, _rho_isa, _a_isa = isa_state(alt_ft)
        u_w, v_w = 0.0, 0.0
    _p_pa, rho, a_mps = ambient_density_and_sound_speed(alt_ft, temp_k)
    v = max(tas_mps, 30.0)
    mach = v / a_mps
    q_dyn = 0.5 * rho * v * v
    mg = mass_kg * G0_MPS2

    # Enforce structural manoeuvre limits [-1.0, 2.5] and aerodynamic stall limit |n| <= CL_max * q * S / (m g)
    _cd_dummy, cl_max = b777_clean_drag_and_clmax(mach, 0.5)
    n_stall = (cl_max * q_dyn * B777_WING_AREA_M2) / mg
    n = min(2.5, max(-1.0, load_factor_cmd))
    if abs(n) > n_stall:
        n = math.copysign(n_stall, n)

    cl = (n * mg) / max(q_dyn * B777_WING_AREA_M2, 1.0)
    cd, _ = b777_clean_drag_and_clmax(mach, cl)
    drag_n = q_dyn * B777_WING_AREA_M2 * cd

    dv_dt = -drag_n / mass_kg - G0_MPS2 * math.sin(gamma_rad)
    dgamma_dt = (G0_MPS2 / v) * (n * math.cos(bank_rad) - math.cos(gamma_rad))
    cos_gamma = math.cos(gamma_rad)
    cos_gamma_safe = math.copysign(max(abs(cos_gamma), 1e-3), cos_gamma)
    dpsi_dt = (G0_MPS2 * n * math.sin(bank_rad)) / (v * cos_gamma_safe)

    v_horiz = v * cos_gamma
    ve = v_horiz * math.sin(heading_rad) + u_w
    vn = v_horiz * math.cos(heading_rad) + v_w
    vu = v * math.sin(gamma_rad)

    new_lat, new_lon = step_wgs84_enu(lat_deg, lon_deg, ve, vn, alt_m, 1.0)
    dlat_dt = new_lat - lat_deg
    dlon_dt = ((new_lon - lon_deg + 180.0) % 360.0) - 180.0
    return dlat_dt, dlon_dt, vu, dv_dt, dgamma_dt, dpsi_dt, ve, vn, vu


@nb.njit(cache=True, fastmath=False)
def integrate_3dof_descent_rk4(
    t_start_s: float,
    lat0_deg: float,
    lon0_deg: float,
    alt0_ft: float,
    tas0_mps: float,
    heading0_deg: float,
    mass_kg: float,
    bank_schedule_rad: float,
    bank_rate_rad_s: float,
    target_eas_mps: float,
    pitch_pull_g_offset: float,
    dt_s: float,
    max_duration_s: float,
    query_times_s: np.ndarray,
    t_axis: np.ndarray,
    alt_axis: np.ndarray,
    lat_axis: np.ndarray,
    lon_axis: np.ndarray,
    temp_k_grid: np.ndarray,
    u_mps_grid: np.ndarray,
    v_mps_grid: np.ndarray,
    periodic_lon: bool,
    target_heading_deg: float = math.nan,
) -> tuple[float, float, float, float, float, float, float, np.ndarray]:
    """Integrate unpowered 3-DOF aerodynamic descent via RK4 until sea-surface impact (`alt_m <= 0`).

    Supports steady glide (speed-hold trim toward `target_eas_mps` at bank `bank_schedule_rad`),
    banked spiral / turn-rate buildup (`bank_rate_rad_s`), banked turn-to-heading capture when
    `target_heading_deg` is finite, and nose-down/pull-out load-factor offsets (`pitch_pull_g_offset`),
    recording exact interpolated states `(lat, lon, alt_m, ve, vn, vu, bank_deg)` at each timestamp
    in `query_times_s` (NaN if already impacted).

    Returns `(impact_unix_s, impact_lat_deg, impact_lon_deg, impact_speed_mps, impact_gamma_deg,
              impact_heading_deg, kinetic_energy_gj, queried_states)`.
    """
    t = t_start_s
    lat = lat0_deg
    lon = lon0_deg
    alt_m = alt0_ft * FT_TO_M
    v = tas0_mps
    gamma = -0.04  # initial equilibrium glide path angle (~ -2.3 deg)
    psi = heading0_deg * DEG_TO_RAD
    bank = 0.0
    has_hdg_target = not math.isnan(target_heading_deg)
    target_psi = target_heading_deg * DEG_TO_RAD if has_hdg_target else 0.0

    nq = query_times_s.shape[0]
    q_states = np.full((nq, 7), math.nan, dtype=np.float64)  # lat, lon, alt_m, ve, vn, vu, bank_deg
    n_steps = max(1, int(math.ceil(max_duration_s / dt_s)))

    ve_cur, vn_cur, vu_cur = 0.0, 0.0, 0.0

    for _ in range(n_steps):
        if alt_m <= 0.0:
            break
        tau = t - t_start_s
        if has_hdg_target:
            # Smooth physical banked turn onto target glide heading, then roll wings-level
            err = math.atan2(math.sin(target_psi - psi), math.cos(target_psi - psi))
            max_bank = abs(bank_schedule_rad)
            desired_bank = max(-max_bank, min(max_bank, 2.5 * err))
            if abs(bank_rate_rad_s) > 0.0:
                max_step = abs(bank_rate_rad_s) * dt_s
                delta_b = desired_bank - bank
                if abs(delta_b) > max_step:
                    bank += math.copysign(max_step, delta_b)
                else:
                    bank = desired_bank
            else:
                bank = desired_bank
        elif abs(bank_rate_rad_s) > 0.0:
            bank_mag = min(abs(bank_schedule_rad), abs(bank_rate_rad_s) * tau)
            bank = math.copysign(bank_mag, bank_schedule_rad)
        else:
            bank = bank_schedule_rad

        # Smooth proportional speed/flight-path trim or unpiloted fixed-trim aerodynamic response
        alt_ft_now = max(0.0, alt_m * M_TO_FT)
        _t_isa_now, _p_n, rho_n, _a_n = isa_state(alt_ft_now)
        eas_now = tas_to_eas_mps(v, rho_n)
        eas_err = (eas_now - target_eas_mps) / max(target_eas_mps, 50.0)
        cos_b = max(abs(math.cos(bank)), 0.15)
        if pitch_pull_g_offset < 0.0:
            # Unpiloted trimmed wing: fixed stabilizer trim provides ~1g aerodynamic lift without
            # pilot/autopilot bank compensation (/ cos_b), so bank growth naturally induces spiral dive
            n_cmd = 1.0 + 0.9 * eas_err + pitch_pull_g_offset
        else:
            # Active pilot/autopilot holds vertical lift component n * cos(bank) = cos(gamma) + airspeed trim
            n_cmd = (math.cos(gamma) + 1.2 * eas_err + pitch_pull_g_offset) / cos_b

        k1 = _descent_rhs(
            t, lat, lon, alt_m, v, gamma, psi, mass_kg, bank, n_cmd,
            t_axis, alt_axis, lat_axis, lon_axis, temp_k_grid, u_mps_grid, v_mps_grid, periodic_lon,
        )
        h = dt_s
        k2 = _descent_rhs(
            t + 0.5 * h,
            lat + 0.5 * h * k1[0],
            lon + 0.5 * h * k1[1],
            max(0.0, alt_m + 0.5 * h * k1[2]),
            max(35.0, v + 0.5 * h * k1[3]),
            max(-1.52, min(0.8, gamma + 0.5 * h * k1[4])),
            psi + 0.5 * h * k1[5],
            mass_kg,
            bank,
            n_cmd,
            t_axis, alt_axis, lat_axis, lon_axis, temp_k_grid, u_mps_grid, v_mps_grid, periodic_lon,
        )
        k3 = _descent_rhs(
            t + 0.5 * h,
            lat + 0.5 * h * k2[0],
            lon + 0.5 * h * k2[1],
            max(0.0, alt_m + 0.5 * h * k2[2]),
            max(35.0, v + 0.5 * h * k2[3]),
            max(-1.52, min(0.8, gamma + 0.5 * h * k2[4])),
            psi + 0.5 * h * k2[5],
            mass_kg,
            bank,
            n_cmd,
            t_axis, alt_axis, lat_axis, lon_axis, temp_k_grid, u_mps_grid, v_mps_grid, periodic_lon,
        )
        k4 = _descent_rhs(
            t + h,
            lat + h * k3[0],
            lon + h * k3[1],
            max(0.0, alt_m + h * k3[2]),
            max(35.0, v + h * k3[3]),
            max(-1.52, min(0.8, gamma + h * k3[4])),
            psi + h * k3[5],
            mass_kg,
            bank,
            n_cmd,
            t_axis, alt_axis, lat_axis, lon_axis, temp_k_grid, u_mps_grid, v_mps_grid, periodic_lon,
        )

        lat_next = lat + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        lon_next = ((lon + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) + 180.0) % 360.0) - 180.0
        alt_next = alt_m + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        v_next = max(35.0, v + (h / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]))
        gamma_next = max(-1.53, min(0.8, gamma + (h / 6.0) * (k1[4] + 2.0 * k2[4] + 2.0 * k3[4] + k4[4])))
        psi_next = psi + (h / 6.0) * (k1[5] + 2.0 * k2[5] + 2.0 * k3[5] + k4[5])
        t_next = t + h

        ve_cur, vn_cur, vu_cur = k1[6], k1[7], k1[8]
        ve_end, vn_end, vu_end = k4[6], k4[7], k4[8]

        # Record any query epochs falling within [t, t_next] while still airborne
        for qi in range(nq):
            tq = query_times_s[qi]
            if t <= tq <= t_next:
                alpha = (tq - t) / h
                alt_q = (1.0 - alpha) * alt_m + alpha * alt_next
                if alt_q > 0.0:
                    q_states[qi, 0] = (1.0 - alpha) * lat + alpha * lat_next
                    dlon_s = ((lon_next - lon + 180.0) % 360.0) - 180.0
                    q_states[qi, 1] = ((lon + alpha * dlon_s + 180.0) % 360.0) - 180.0
                    q_states[qi, 2] = alt_q
                    q_states[qi, 3] = (1.0 - alpha) * ve_cur + alpha * ve_end
                    q_states[qi, 4] = (1.0 - alpha) * vn_cur + alpha * vn_end
                    q_states[qi, 5] = (1.0 - alpha) * vu_cur + alpha * vu_end
                    q_states[qi, 6] = bank * RAD_TO_DEG

        if alt_next <= 0.0:
            # Linear surface-crossing interpolation inside the final step
            frac = alt_m / max(alt_m - alt_next, 1e-6)
            t = t + frac * h
            lat = lat + frac * (lat_next - lat)
            dlon_s = ((lon_next - lon + 180.0) % 360.0) - 180.0
            lon = ((lon + frac * dlon_s + 180.0) % 360.0) - 180.0
            v = v + frac * (v_next - v)
            gamma = gamma + frac * (gamma_next - gamma)
            psi = psi + frac * (psi_next - psi)
            ve_cur = (1.0 - frac) * ve_cur + frac * ve_end
            vn_cur = (1.0 - frac) * vn_cur + frac * vn_end
            vu_cur = (1.0 - frac) * vu_cur + frac * vu_end
            alt_m = 0.0
            break

        t = t_next
        lat = lat_next
        lon = lon_next
        alt_m = alt_next
        v = v_next
        gamma = gamma_next
        psi = psi_next

    speed_earth_mps = math.sqrt(ve_cur * ve_cur + vn_cur * vn_cur + vu_cur * vu_cur)
    ke_gj = 0.5 * mass_kg * speed_earth_mps * speed_earth_mps * 1e-9
    return t, lat, lon, speed_earth_mps, gamma * RAD_TO_DEG, (psi * RAD_TO_DEG) % 360.0, ke_gj, q_states
