"""WGS-84 geodesy, ECEF/ENU coordinate transforms, IGRF magnetic declination, and landmask."""

from __future__ import annotations

import datetime as dt
import math

import numba as nb
import numpy as np
import ppigrf
from pyproj import Geod, Transformer
from roaring_landmask import RoaringLandmask

from mh370.lib.constants import (
    DEG_TO_RAD,
    EARTH_OMEGA_RAD_S,
    MEAN_EARTH_RADIUS_M,
    RAD_TO_DEG,
    WGS84_A_M,
    WGS84_E2,
)

GEOD = Geod(ellps="WGS84")
_LLA_TO_ECEF = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
_LANDMASK: RoaringLandmask | None = None


def get_landmask() -> RoaringLandmask:
    global _LANDMASK
    if _LANDMASK is None:
        _LANDMASK = RoaringLandmask.new()
    return _LANDMASK


def is_on_land(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Return boolean mask of points lying on land according to GSHHG/OSM roaring-landmask."""
    lm = get_landmask()
    lon_norm = ((np.asarray(lon_deg, dtype=np.float64) + 180.0) % 360.0) - 180.0
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    return lm.contains_many(lon_norm.ravel(), lat_arr.ravel()).reshape(lat_arr.shape)


def geodesic_inverse(
    lat1_deg: np.ndarray | float,
    lon1_deg: np.ndarray | float,
    lat2_deg: np.ndarray | float,
    lon2_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """WGS-84 forward azimuth (deg), back azimuth (deg), and geodesic distance (m) via pyproj."""
    az12, az21, dist_m = GEOD.inv(lon1_deg, lat1_deg, lon2_deg, lat2_deg)
    return np.asarray(az12), np.asarray(az21), np.asarray(dist_m)


def geodesic_forward(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    azimuth_deg: np.ndarray | float,
    distance_m: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """WGS-84 forward geodesic step returning (dest_lat_deg, dest_lon_deg, back_azimuth_deg)."""
    lon2, lat2, back_az = GEOD.fwd(lon_deg, lat_deg, azimuth_deg, distance_m)
    return np.asarray(lat2), np.asarray(lon2), np.asarray(back_az)


def lla_to_ecef_pyproj(lat_deg: np.ndarray, lon_deg: np.ndarray, alt_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference WGS-84 geodetic (deg, deg, m) to ECEF (m) via pyproj EPSG:4979 -> EPSG:4978."""
    x, y, z = _LLA_TO_ECEF.transform(lon_deg, lat_deg, alt_m)
    return np.asarray(x), np.asarray(y), np.asarray(z)


@nb.njit(cache=True, fastmath=False)
def lla_to_ecef_m(lat_deg: float, lon_deg: float, alt_m: float) -> tuple[float, float, float]:
    """Exact WGS-84 geodetic coordinates (deg, deg, m above ellipsoid) to ECEF (m)."""
    lat = lat_deg * DEG_TO_RAD
    lon = lon_deg * DEG_TO_RAD
    s_lat = math.sin(lat)
    c_lat = math.cos(lat)
    s_lon = math.sin(lon)
    c_lon = math.cos(lon)
    n_rad = WGS84_A_M / math.sqrt(1.0 - WGS84_E2 * s_lat * s_lat)
    x = (n_rad + alt_m) * c_lat * c_lon
    y = (n_rad + alt_m) * c_lat * s_lon
    z = (n_rad * (1.0 - WGS84_E2) + alt_m) * s_lat
    return x, y, z


@nb.njit(cache=True, fastmath=False)
def enu_velocity_to_ecef_mps(
    lat_deg: float,
    lon_deg: float,
    v_east_mps: float,
    v_north_mps: float,
    v_up_mps: float,
) -> tuple[float, float, float]:
    """Convert Earth-relative local ENU velocity (m/s) into ECEF velocity (m/s).

    Note: Because ECEF rotates with the Earth, an aircraft with zero groundspeed (v_east=v_north=v_up=0)
    has zero ECEF velocity; Earth rotation enters only if converting to ECI, not ECEF.
    """
    lat = lat_deg * DEG_TO_RAD
    lon = lon_deg * DEG_TO_RAD
    s_lat = math.sin(lat)
    c_lat = math.cos(lat)
    s_lon = math.sin(lon)
    c_lon = math.cos(lon)
    vx = -s_lon * v_east_mps - s_lat * c_lon * v_north_mps + c_lat * c_lon * v_up_mps
    vy = c_lon * v_east_mps - s_lat * s_lon * v_north_mps + c_lat * s_lon * v_up_mps
    vz = c_lat * v_north_mps + s_lat * v_up_mps
    return vx, vy, vz


@nb.njit(cache=True, fastmath=False)
def ecef_vector_to_enu(
    lat_deg: float,
    lon_deg: float,
    dx: float,
    dy: float,
    dz: float,
) -> tuple[float, float, float]:
    """Project an ECEF difference vector (dx, dy, dz) onto local East-North-Up axes at (lat_deg, lon_deg)."""
    lat = lat_deg * DEG_TO_RAD
    lon = lon_deg * DEG_TO_RAD
    s_lat = math.sin(lat)
    c_lat = math.cos(lat)
    s_lon = math.sin(lon)
    c_lon = math.cos(lon)
    east = -s_lon * dx + c_lon * dy
    north = -s_lat * c_lon * dx - s_lat * s_lon * dy + c_lat * dz
    up = c_lat * c_lon * dx + c_lat * s_lon * dy + s_lat * dz
    return east, north, up


@nb.njit(cache=True, fastmath=False)
def great_circle_distance_m(lat1_deg: float, lon1_deg: float, lat2_deg: float, lon2_deg: float) -> float:
    """Spherical haversine great-circle distance (m) for fast inner-loop evaluations."""
    p1 = lat1_deg * DEG_TO_RAD
    p2 = lat2_deg * DEG_TO_RAD
    dp = 0.5 * (p2 - p1)
    dl = 0.5 * (lon2_deg - lon1_deg) * DEG_TO_RAD
    s1 = math.sin(dp)
    s2 = math.sin(dl)
    a = s1 * s1 + math.cos(p1) * math.cos(p2) * s2 * s2
    if a > 1.0:
        a = 1.0
    return 2.0 * MEAN_EARTH_RADIUS_M * math.asin(math.sqrt(a))


@nb.njit(cache=True, fastmath=False)
def cross_track_distance_m(
    lat_deg: float,
    lon_deg: float,
    line_lat1_deg: float,
    line_lon1_deg: float,
    line_lat2_deg: float,
    line_lon2_deg: float,
) -> float:
    """Signed spherical cross-track distance (m) from great-circle segment (1 -> 2)."""
    p1 = line_lat1_deg * DEG_TO_RAD
    l1 = line_lon1_deg * DEG_TO_RAD
    p2 = line_lat2_deg * DEG_TO_RAD
    l2 = line_lon2_deg * DEG_TO_RAD
    p3 = lat_deg * DEG_TO_RAD
    l3 = lon_deg * DEG_TO_RAD

    d13 = great_circle_distance_m(line_lat1_deg, line_lon1_deg, lat_deg, lon_deg) / MEAN_EARTH_RADIUS_M
    th12 = math.atan2(
        math.sin(l2 - l1) * math.cos(p2),
        math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(l2 - l1),
    )
    th13 = math.atan2(
        math.sin(l3 - l1) * math.cos(p3),
        math.cos(p1) * math.sin(p3) - math.sin(p1) * math.cos(p3) * math.cos(l3 - l1),
    )
    xt = math.asin(max(-1.0, min(1.0, math.sin(d13) * math.sin(th13 - th12))))
    return xt * MEAN_EARTH_RADIUS_M


@nb.njit(cache=True, fastmath=False)
def step_wgs84_enu(
    lat_deg: float,
    lon_deg: float,
    v_east_mps: float,
    v_north_mps: float,
    alt_m: float,
    dt_s: float,
) -> tuple[float, float]:
    """Advance geodetic (lat, lon) over short step dt_s using WGS-84 meridional & prime-vertical radii."""
    lat = lat_deg * DEG_TO_RAD
    s_lat = math.sin(lat)
    c_lat = max(math.cos(lat), 1e-8)
    denom = 1.0 - WGS84_E2 * s_lat * s_lat
    sqrt_denom = math.sqrt(denom)
    r_meridional = WGS84_A_M * (1.0 - WGS84_E2) / (denom * sqrt_denom) + alt_m
    r_prime = WGS84_A_M / sqrt_denom + alt_m
    dlat_deg = (v_north_mps * dt_s / r_meridional) * RAD_TO_DEG
    dlon_deg = (v_east_mps * dt_s / (r_prime * c_lat)) * RAD_TO_DEG
    new_lat = lat_deg + dlat_deg
    new_lon = ((lon_deg + dlon_deg + 180.0) % 360.0) - 180.0
    return new_lat, new_lon


@nb.njit(cache=True, fastmath=False)
def coriolis_parameter(lat_deg: float) -> float:
    """Planetary Coriolis parameter f = 2 * Omega * sin(lat) in s^-1."""
    return 2.0 * EARTH_OMEGA_RAD_S * math.sin(lat_deg * DEG_TO_RAD)


class DeclinationField:
    """IGRF geomagnetic declination lookup backed by `ppigrf`, pre-tabulated on a regular grid for Numba."""

    def __init__(
        self,
        date: dt.datetime = dt.datetime(2014, 3, 7, 21, 0),
        lat_min: float = -75.0,
        lat_max: float = 75.0,
        lon_min: float = 20.0,
        lon_max: float = 160.0,
        step_deg: float = 1.0,
        alt_km: float = 10.5,
    ) -> None:
        self.lats = np.arange(lat_min, lat_max + 0.5 * step_deg, step_deg, dtype=np.float64)
        self.lons = np.arange(lon_min, lon_max + 0.5 * step_deg, step_deg, dtype=np.float64)
        lon2d, lat2d = np.meshgrid(self.lons, self.lats)
        be, bn, _bu = ppigrf.igrf(lon2d, lat2d, alt_km, date)
        # ppigrf returns shape (1, nlat, nlon)
        self.declination_deg = (np.arctan2(np.asarray(be)[0], np.asarray(bn)[0]) * RAD_TO_DEG).astype(np.float64)
        self.lat0 = float(self.lats[0])
        self.lon0 = float(self.lons[0])
        self.step = float(step_deg)

    def __call__(self, lat_deg: np.ndarray | float, lon_deg: np.ndarray | float) -> np.ndarray | float:
        lat_arr = np.asarray(lat_deg, dtype=np.float64)
        lon_arr = np.asarray(lon_deg, dtype=np.float64)
        out = _interp_declination_vec(
            lat_arr.ravel(),
            lon_arr.ravel(),
            self.declination_deg,
            self.lat0,
            self.lon0,
            self.step,
        )
        return float(out[0]) if np.ndim(lat_deg) == 0 and np.ndim(lon_deg) == 0 else out.reshape(lat_arr.shape)


@nb.njit(cache=True, fastmath=False)
def interp_declination_deg(
    lat_deg: float,
    lon_deg: float,
    grid: np.ndarray,
    lat0: float,
    lon0: float,
    step: float,
) -> float:
    """Bilinear lookup of magnetic declination (deg East of True North); returns NaN outside grid."""
    nlat, nlon = grid.shape
    fi = (lat_deg - lat0) / step
    fj = (lon_deg - lon0) / step
    if fi < 0.0 or fi > nlat - 1.0 or fj < 0.0 or fj > nlon - 1.0:
        return math.nan
    i0 = min(int(math.floor(fi)), nlat - 2)
    j0 = min(int(math.floor(fj)), nlon - 2)
    wi = fi - i0
    wj = fj - j0
    v00 = grid[i0, j0]
    v01 = grid[i0, j0 + 1]
    v10 = grid[i0 + 1, j0]
    v11 = grid[i0 + 1, j0 + 1]
    return (1.0 - wi) * ((1.0 - wj) * v00 + wj * v01) + wi * ((1.0 - wj) * v10 + wj * v11)


@nb.njit(cache=True, fastmath=False)
def _interp_declination_vec(
    lats: np.ndarray,
    lons: np.ndarray,
    grid: np.ndarray,
    lat0: float,
    lon0: float,
    step: float,
) -> np.ndarray:
    out = np.empty(lats.shape[0], dtype=np.float64)
    for k in range(lats.shape[0]):
        out[k] = interp_declination_deg(lats[k], lons[k], grid, lat0, lon0, step)
    return out
