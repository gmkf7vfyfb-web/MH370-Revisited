"""Forward 3D ECEF line-of-sight ray-crossing geometry between an aircraft track and regional GNSS receivers."""

from __future__ import annotations

import math

import numpy as np

from mh370.lib import constants, earth

# Regional IGS ground stations surrounding the eastern Indian Ocean / Malacca corridor
IGS_STATIONS_LLA: dict[str, tuple[float, float, float]] = {
    "COCO": (-12.1883, 96.8340, -35.3),    # Cocos (Keeling) Islands
    "XMIS": (-10.4500, 105.6885, 261.5),   # Christmas Island
    "NTUS": (1.3458, 103.6800, 75.4),      # Singapore
    "BAKO": (-6.4911, 106.8489, 158.1),    # Cibinong, Java
    "PERT": (-31.8020, 115.8852, 12.7),    # Perth, Western Australia
    "MRO1": (-26.6966, 116.6373, 354.1),   # Murchison, Western Australia
    "DGAR": (-7.2697, 72.3702, -64.7),     # Diego Garcia
}


def _closest_approach_ray_to_point_m(
    rx_ecef: np.ndarray,
    sat_ecef: np.ndarray,
    target_ecef: np.ndarray,
) -> tuple[float, float]:
    """Return `(miss_distance_m, ray_parameter_s)` along segment `rx_ecef + s * (sat_ecef - rx_ecef)`."""
    d = sat_ecef - rx_ecef
    d_norm2 = float(np.dot(d, d))
    if d_norm2 <= 0.0:
        return math.inf, 0.0
    s = float(np.dot(target_ecef - rx_ecef, d)) / d_norm2
    s_clamped = max(0.0, min(1.0, s))
    closest = rx_ecef + s_clamped * d
    return float(np.linalg.norm(target_ecef - closest)), s_clamped


def simulate_gnss_ray_proximity(
    ac_lat_deg: np.ndarray,
    ac_lon_deg: np.ndarray,
    ac_alt_ft: np.ndarray,
    unix_s: np.ndarray,
    min_elevation_deg: float = 10.0,
) -> dict[str, float | list[dict[str, float | str]]]:
    """Simulate 24-SV GPS Walker 24/6/1 constellation rays to regional IGS stations and report closest approaches.

    Because an aircraft airframe (~61 m wingspan) subtends a Fresnel zone orders of magnitude smaller than
    dual-frequency TEC noise except within a few kilometers of a ground receiver, this forward simulation
    quantifies exact 3D line-of-sight miss distances along a trajectory.
    """
    # Nominal GPS semi-major axis (26,559.7 km) and 55-deg inclination 6-plane Walker constellation
    a_gps_m = 26_559_700.0
    inc_rad = 55.0 * constants.DEG_TO_RAD
    omega_gps = 2.0 * math.pi / 43_082.0  # sidereal half-day orbital rate (rad/s)
    t_ref = 1394150400.0  # 2014-03-07 00:00:00 UTC

    rx_ecef_map = {
        code: np.array(earth.lla_to_ecef_m(la, lo, al), dtype=np.float64)
        for code, (la, lo, al) in IGS_STATIONS_LLA.items()
    }

    best_hits: list[dict[str, float | str]] = []
    min_miss_km = math.inf

    for idx in range(len(unix_s)):
        t = float(unix_s[idx])
        la = float(ac_lat_deg[idx])
        lo = float(ac_lon_deg[idx])
        al_m = float(ac_alt_ft[idx]) * constants.FT_TO_M
        ac_ecef = np.array(earth.lla_to_ecef_m(la, lo, al_m), dtype=np.float64)
        theta_earth = constants.EARTH_OMEGA_RAD_S * (t - t_ref)

        for plane in range(6):
            raan = plane * (math.pi / 3.0) - theta_earth
            c_o, s_o = math.cos(raan), math.sin(raan)
            c_i, s_i = math.cos(inc_rad), math.sin(inc_rad)
            for slot in range(4):
                u = (slot * 0.5 * math.pi) + (plane * math.pi / 12.0) + omega_gps * (t - t_ref)
                xu, yu = a_gps_m * math.cos(u), a_gps_m * math.sin(u)
                sx = c_o * xu - s_o * c_i * yu
                sy = s_o * xu + c_o * c_i * yu
                sz = s_i * yu
                sat_ecef = np.array([sx, sy, sz], dtype=np.float64)

                for code, rx_ecef in rx_ecef_map.items():
                    rla, rlo, _ral = IGS_STATIONS_LLA[code]
                    dx, dy, dz = sat_ecef - rx_ecef
                    e_m, n_m, u_m = earth.ecef_vector_to_enu(rla, rlo, float(dx), float(dy), float(dz))
                    el_deg = math.asin(max(-1.0, min(1.0, u_m / math.sqrt(e_m * e_m + n_m * n_m + u_m * u_m)))) * constants.RAD_TO_DEG
                    if el_deg < min_elevation_deg:
                        continue
                    miss_m, _s = _closest_approach_ray_to_point_m(rx_ecef, sat_ecef, ac_ecef)
                    miss_km = miss_m * 1e-3
                    if miss_km < min_miss_km:
                        min_miss_km = miss_km
                    if miss_km < 25.0:
                        best_hits.append(
                            {
                                "unix_s": t,
                                "station": code,
                                "prn_slot": f"P{plane+1}S{slot+1}",
                                "elevation_deg": el_deg,
                                "miss_distance_km": miss_km,
                            }
                        )

    best_hits.sort(key=lambda d: float(d["miss_distance_km"]))
    return {"min_miss_distance_km": min_miss_km, "close_crossings_under_25km": best_hits[:20]}
