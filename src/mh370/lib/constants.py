"""Physical, geodetic, atmospheric, aircraft, and satellite-link constants."""

from __future__ import annotations

import math

# Universal / SI constants
SPEED_OF_LIGHT_MPS: float = 299_792_458.0
SPEED_OF_LIGHT_KM_S: float = 299_792.458
G0_MPS2: float = 9.80665
EARTH_OMEGA_RAD_S: float = 7.2921150e-5

# WGS-84 reference ellipsoid
WGS84_A_M: float = 6_378_137.0
WGS84_F: float = 1.0 / 298.257223563
WGS84_B_M: float = WGS84_A_M * (1.0 - WGS84_F)
WGS84_E2: float = WGS84_F * (2.0 - WGS84_F)
MEAN_EARTH_RADIUS_M: float = 6_371_008.8

# Exact unit conversions
FT_TO_M: float = 0.3048
M_TO_FT: float = 1.0 / 0.3048
NM_TO_M: float = 1852.0
M_TO_NM: float = 1.0 / 1852.0
KT_TO_MPS: float = 1852.0 / 3600.0
MPS_TO_KT: float = 3600.0 / 1852.0
DEG_TO_RAD: float = math.pi / 180.0
RAD_TO_DEG: float = 180.0 / math.pi

# ICAO 1993 International Standard Atmosphere (ISA)
ISA_P0_PA: float = 101_325.0
ISA_T0_K: float = 288.15
ISA_RHO0_KG_M3: float = 1.225
DRY_AIR_R_J_KG_K: float = 287.05287
GAMMA_AIR: float = 1.4
ISA_A0_MPS: float = math.sqrt(GAMMA_AIR * DRY_AIR_R_J_KG_K * ISA_T0_K)

# Inmarsat-3F1 / Perth GES / Honeywell SDU physical link parameters (Ashton et al. 2015; Davey et al. 2016 ch. 5)
SATCOM_UPLINK_AC_TO_SAT_HZ: float = 1_646_652_500.0
SATCOM_DOWNLINK_SAT_TO_GES_HZ: float = 3_615_152_500.0
PERTH_GES_ECEF_KM: tuple[float, float, float] = (-2368.8, 4881.1, -3342.0)
SDU_NOMINAL_SAT_LON_DEG: float = 64.5
SDU_NOMINAL_SAT_ALT_KM: float = 36_210.12
BTO_CHANNEL_BIAS_US: float = 499_962.0 - 4_283.0  # 495,679.0 us

# Boeing 777-200ER (9M-MRO, Trent 892) reference parameters
B777_ZFW_KG: float = 174_196.0
B777_FUEL_1706Z_KG: float = 43_800.0
B777_WING_AREA_M2: float = 427.8
B777_ASPECT_RATIO: float = 8.68
