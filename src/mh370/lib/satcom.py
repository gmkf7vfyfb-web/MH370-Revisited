"""Inmarsat-3F1 Classic Aero BTO range, BFO Doppler, link-budget power, and Rao-Blackwellized Kalman bias filter."""

from __future__ import annotations

import math

import numba as nb

from mh370.lib.constants import (
    BTO_CHANNEL_BIAS_US,
    DEG_TO_RAD,
    FT_TO_M,
    PERTH_GES_ECEF_KM,
    RAD_TO_DEG,
    SATCOM_DOWNLINK_SAT_TO_GES_HZ,
    SATCOM_UPLINK_AC_TO_SAT_HZ,
    SDU_NOMINAL_SAT_ALT_KM,
    SDU_NOMINAL_SAT_LON_DEG,
    SPEED_OF_LIGHT_KM_S,
)
from mh370.lib.earth import ecef_vector_to_enu, enu_velocity_to_ecef_mps, lla_to_ecef_m

_GES_X_KM, _GES_Y_KM, _GES_Z_KM = PERTH_GES_ECEF_KM


@nb.njit(cache=True, fastmath=False)
def predict_bto_us(
    lat_deg: float,
    lon_deg: float,
    altitude_ft: float,
    sat_x_km: float,
    sat_y_km: float,
    sat_z_km: float,
) -> float:
    """Round-trip Inmarsat-3F1 Burst Timing Offset (microseconds) minus fixed channel calibration."""
    ac_x_m, ac_y_m, ac_z_m = lla_to_ecef_m(lat_deg, lon_deg, altitude_ft * FT_TO_M)
    dx_as = sat_x_km - ac_x_m * 1e-3
    dy_as = sat_y_km - ac_y_m * 1e-3
    dz_as = sat_z_km - ac_z_m * 1e-3
    r_as_km = math.sqrt(dx_as * dx_as + dy_as * dy_as + dz_as * dz_as)

    dx_sg = sat_x_km - _GES_X_KM
    dy_sg = sat_y_km - _GES_Y_KM
    dz_sg = sat_z_km - _GES_Z_KM
    r_sg_km = math.sqrt(dx_sg * dx_sg + dy_sg * dy_sg + dz_sg * dz_sg)

    return 2.0 * (r_as_km + r_sg_km) / SPEED_OF_LIGHT_KM_S * 1e6 - BTO_CHANNEL_BIAS_US


@nb.njit(cache=True, fastmath=False)
def predict_bfo_no_bias_hz(
    lat_deg: float,
    lon_deg: float,
    altitude_ft: float,
    v_east_mps: float,
    v_north_mps: float,
    v_up_mps: float,
    sat_x_km: float,
    sat_y_km: float,
    sat_z_km: float,
    sat_vx_km_s: float,
    sat_vy_km_s: float,
    sat_vz_km_s: float,
    satellite_afc_hz: float,
) -> float:
    """Predicted Burst Frequency Offset (Hz) excluding unknown terminal oscillator bias `b`."""
    ac_x_m, ac_y_m, ac_z_m = lla_to_ecef_m(lat_deg, lon_deg, altitude_ft * FT_TO_M)
    ac_vx_mps, ac_vy_mps, ac_vz_mps = enu_velocity_to_ecef_mps(lat_deg, lon_deg, v_east_mps, v_north_mps, v_up_mps)
    horiz_vx_mps, horiz_vy_mps, horiz_vz_mps = enu_velocity_to_ecef_mps(lat_deg, lon_deg, v_east_mps, v_north_mps, 0.0)

    # Unit vector aircraft -> actual satellite
    dx_as = sat_x_km - ac_x_m * 1e-3
    dy_as = sat_y_km - ac_y_m * 1e-3
    dz_as = sat_z_km - ac_z_m * 1e-3
    inv_r_as = 1.0 / math.sqrt(dx_as * dx_as + dy_as * dy_as + dz_as * dz_as)
    ux_as = dx_as * inv_r_as
    uy_as = dy_as * inv_r_as
    uz_as = dz_as * inv_r_as

    dvx_km_s = ac_vx_mps * 1e-3 - sat_vx_km_s
    dvy_km_s = ac_vy_mps * 1e-3 - sat_vy_km_s
    dvz_km_s = ac_vz_mps * 1e-3 - sat_vz_km_s
    uplink_hz = (SATCOM_UPLINK_AC_TO_SAT_HZ / SPEED_OF_LIGHT_KM_S) * (dvx_km_s * ux_as + dvy_km_s * uy_as + dvz_km_s * uz_as)

    # Unit vector GES -> actual satellite
    dx_gs = sat_x_km - _GES_X_KM
    dy_gs = sat_y_km - _GES_Y_KM
    dz_gs = sat_z_km - _GES_Z_KM
    inv_r_gs = 1.0 / math.sqrt(dx_gs * dx_gs + dy_gs * dy_gs + dz_gs * dz_gs)
    downlink_hz = -(SATCOM_DOWNLINK_SAT_TO_GES_HZ / SPEED_OF_LIGHT_KM_S) * (
        sat_vx_km_s * dx_gs + sat_vy_km_s * dy_gs + sat_vz_km_s * dz_gs
    ) * inv_r_gs

    # Honeywell SDU horizontal Doppler pre-compensation (surface aircraft -> nominal equatorial satellite at 64.5E)
    ac0_x_m, ac0_y_m, ac0_z_m = lla_to_ecef_m(lat_deg, lon_deg, 0.0)
    nom_x_m, nom_y_m, nom_z_m = lla_to_ecef_m(0.0, SDU_NOMINAL_SAT_LON_DEG, SDU_NOMINAL_SAT_ALT_KM * 1e3)
    dx_an = nom_x_m - ac0_x_m
    dy_an = nom_y_m - ac0_y_m
    dz_an = nom_z_m - ac0_z_m
    inv_r_an = 1.0 / math.sqrt(dx_an * dx_an + dy_an * dy_an + dz_an * dz_an)
    comp_hz = -(SATCOM_UPLINK_AC_TO_SAT_HZ / (SPEED_OF_LIGHT_KM_S * 1e3)) * (
        horiz_vx_mps * dx_an + horiz_vy_mps * dy_an + horiz_vz_mps * dz_an
    ) * inv_r_an

    return uplink_hz + downlink_hz + comp_hz + satellite_afc_hz


@nb.njit(cache=True, fastmath=False)
def solve_arc_longitude_deg(
    lat_deg: float,
    altitude_ft: float,
    bto_obs_us: float,
    sat_x_km: float,
    sat_y_km: float,
    sat_z_km: float,
) -> float:
    """Solve east-of-subsatellite longitude (deg) matching `bto_obs_us` at `lat_deg` via bisection."""
    west = SDU_NOMINAL_SAT_LON_DEG + 0.2
    east = 155.0
    fw = predict_bto_us(lat_deg, west, altitude_ft, sat_x_km, sat_y_km, sat_z_km) - bto_obs_us
    fe = predict_bto_us(lat_deg, east, altitude_ft, sat_x_km, sat_y_km, sat_z_km) - bto_obs_us
    if fw > 0.0 or fe < 0.0:
        return math.nan
    for _ in range(56):
        mid = 0.5 * (west + east)
        fm = predict_bto_us(lat_deg, mid, altitude_ft, sat_x_km, sat_y_km, sat_z_km) - bto_obs_us
        if fm < 0.0:
            west = mid
        else:
            east = mid
    return 0.5 * (west + east)


@nb.njit(cache=True, fastmath=False)
def kalman_bfo_update(
    bfo_obs_hz: float,
    bfo_pred_no_bias_hz: float,
    bfo_sd_hz: float,
    bias_mean_hz: float,
    bias_var_hz2: float,
    dt_s: float = 0.0,
    drift_psd_hz2_per_s: float = 0.0,
) -> tuple[float, float, float]:
    """Rao-Blackwellized scalar Kalman update for aircraft oscillator BFO bias `b`.

    Supports both an exact constant terminal bias (`drift_psd_hz2_per_s == 0`) and continuous-time
    Wiener oscillator frequency walk (`P_pred = P + q * dt_s`).
    Returns `(log_marginal_likelihood, updated_bias_mean_hz, updated_bias_var_hz2)`.
    """
    p_pred = bias_var_hz2 + max(0.0, dt_s) * drift_psd_hz2_per_s
    r_var = bfo_sd_hz * bfo_sd_hz
    s_var = p_pred + r_var
    nu = bfo_obs_hz - bfo_pred_no_bias_hz - bias_mean_hz
    log_lik = -0.5 * (math.log(2.0 * math.pi * s_var) + (nu * nu) / s_var)
    k_gain = p_pred / s_var
    new_mean = bias_mean_hz + k_gain * nu
    new_var = (1.0 - k_gain) * p_pred
    return log_lik, new_mean, new_var


@nb.njit(cache=True, fastmath=False)
def body_frame_satellite_angles_deg(
    lat_deg: float,
    lon_deg: float,
    altitude_ft: float,
    heading_deg: float,
    pitch_deg: float,
    roll_right_deg: float,
    sat_x_km: float,
    sat_y_km: float,
    sat_z_km: float,
) -> tuple[float, float, float, float]:
    """Compute satellite `(body_azimuth_deg, body_elevation_deg, local_elevation_deg, range_km)`.

    Aircraft coordinates follow Boeing/Large (2019) convention: azimuth clockwise from the nose [0, 360),
    elevation above the aircraft longitudinal-lateral wing plane.
    """
    ac_x_m, ac_y_m, ac_z_m = lla_to_ecef_m(lat_deg, lon_deg, altitude_ft * FT_TO_M)
    dx_m = sat_x_km * 1e3 - ac_x_m
    dy_m = sat_y_km * 1e3 - ac_y_m
    dz_m = sat_z_km * 1e3 - ac_z_m
    east, north, up = ecef_vector_to_enu(lat_deg, lon_deg, dx_m, dy_m, dz_m)
    rng_m = math.sqrt(east * east + north * north + up * up)
    e_u = east / rng_m
    n_u = north / rng_m
    u_u = up / rng_m
    local_el_deg = math.asin(max(-1.0, min(1.0, u_u))) * RAD_TO_DEG

    # NED vector: x_ned = north, y_ned = east, z_ned = -up
    xn, yn, zn = n_u, e_u, -u_u

    # Euler rotation Z(yaw=heading) -> Y(pitch) -> X(roll_right) from NED to aircraft Forward-Right-Down
    psi = heading_deg * DEG_TO_RAD
    theta = pitch_deg * DEG_TO_RAD
    phi = roll_right_deg * DEG_TO_RAD
    cp, sp = math.cos(psi), math.sin(psi)
    ct, st = math.cos(theta), math.sin(theta)
    cf, sf = math.cos(phi), math.sin(phi)

    # Yaw into heading-aligned horizontal frame
    x1 = cp * xn + sp * yn
    y1 = -sp * xn + cp * yn
    z1 = zn
    # Pitch nose-up
    x2 = ct * x1 - st * z1
    y2 = y1
    z2 = st * x1 + ct * z1
    # Roll right-wing-down
    xf = x2
    yr = cf * y2 + sf * z2
    zd = -sf * y2 + cf * z2

    body_el_deg = math.asin(max(-1.0, min(1.0, -zd))) * RAD_TO_DEG
    body_az_deg = (math.atan2(yr, xf) * RAD_TO_DEG) % 360.0
    return body_az_deg, body_el_deg, local_el_deg, rng_m * 1e-3
