"""Forward simulation of 9M-MRO high-gain SATCOM antenna pattern and Perth GES received power."""

from __future__ import annotations

import math

import numpy as np

from mh370 import data
from mh370.lib import constants, satcom


class AntennaGainModel:
    """Bilinear lookup on the 9M-MRO 360x91 body-frame AES antenna gain table (dBic)."""

    def __init__(self) -> None:
        df = data.load_antenna_gain().sort("azimuth_deg")
        el_cols = [str(e) for e in range(91)]
        self.gain_dbic = np.ascontiguousarray(df.select(el_cols).to_numpy(), dtype=np.float64)

    def gain(self, body_azimuth_deg: float, body_elevation_deg: float) -> float:
        az = body_azimuth_deg % 360.0
        el = max(0.0, min(90.0, body_elevation_deg))
        i0 = int(math.floor(az)) % 360
        i1 = (i0 + 1) % 360
        wa = az - math.floor(az)
        j0 = min(int(math.floor(el)), 89)
        we = el - j0
        v00 = self.gain_dbic[i0, j0]
        v01 = self.gain_dbic[i0, j0 + 1]
        v10 = self.gain_dbic[i1, j0]
        v11 = self.gain_dbic[i1, j0 + 1]
        return float((1.0 - wa) * ((1.0 - we) * v00 + we * v01) + wa * ((1.0 - we) * v10 + we * v11))

    def predict_ges_rx_power_dbm(
        self,
        lat_deg: float,
        lon_deg: float,
        altitude_ft: float,
        heading_deg: float,
        pitch_deg: float,
        roll_right_deg: float,
        sat_x_km: float,
        sat_y_km: float,
        sat_z_km: float,
        precompensation: str = "none",
        requested_eirp_dbw: float = 10.5,
        ges_chain_offset_db: float = 1.5,
    ) -> dict[str, float]:
        """Compute Perth GES received power (dBm) under full (`b=0`) vs uncompensated (`b=1`) HPA steering."""
        az_b, el_b, el_loc, r_as_km = satcom.body_frame_satellite_angles_deg(
            lat_deg, lon_deg, altitude_ft, heading_deg, pitch_deg, roll_right_deg, sat_x_km, sat_y_km, sat_z_km
        )
        g_dbic = self.gain(az_b, max(0.0, el_b))
        g_ref = 12.16
        b_fac = 0.0 if precompensation == "full" else 1.0
        # Below aircraft wing horizon (`el_b < 0`), top/side-mounted phased array suffers fuselage shadowing (~0.4 dB/deg)
        shadow_loss = max(0.0, -el_b) * 0.45
        eirp_dbw = requested_eirp_dbw + b_fac * (g_dbic - shadow_loss - g_ref)

        lam_up_m = constants.SPEED_OF_LIGHT_MPS / constants.SATCOM_UPLINK_AC_TO_SAT_HZ
        lam_dn_m = constants.SPEED_OF_LIGHT_MPS / constants.SATCOM_DOWNLINK_SAT_TO_GES_HZ
        gx, gy, gz = constants.PERTH_GES_ECEF_KM
        r_sg_km = math.sqrt((sat_x_km - gx) ** 2 + (sat_y_km - gy) ** 2 + (sat_z_km - gz) ** 2)

        fsl_up_db = 20.0 * math.log10(lam_up_m / (4.0 * math.pi * r_as_km * 1e3))
        fsl_dn_db = 20.0 * math.log10(lam_dn_m / (4.0 * math.pi * r_sg_km * 1e3))
        g_over_t_sat = -11.5 + 0.01396 * el_loc + 1.535e-4 * el_loc * el_loc

        rx_dbm = eirp_dbw + fsl_up_db + g_over_t_sat + 27.5 + fsl_dn_db + 300.0 + ges_chain_offset_db
        return {
            "body_azimuth_deg": az_b,
            "body_elevation_deg": el_b,
            "local_elevation_deg": el_loc,
            "antenna_gain_dbic": g_dbic - shadow_loss,
            "rx_power_dbm": rx_dbm,
        }


def simulate_received_power_profile(
    headings_deg: np.ndarray,
    rolls_deg: np.ndarray,
    lat_deg: float = -34.5,
    lon_deg: float = 93.8,
    altitude_ft: float = 35000.0,
    pitch_deg: float = 2.0,
) -> list[dict[str, float]]:
    """Simulate Perth GES R1200 received power across aircraft heading/bank attitudes at 00:11Z."""
    sat_df = data.load_mh370_satcom()
    r = sat_df.filter(sat_df["epoch_id"] == "m0011").row(0, named=True)
    model = AntennaGainModel()
    out = []
    for hdg, roll in zip(headings_deg, rolls_deg, strict=True):
        res_none = model.predict_ges_rx_power_dbm(
            lat_deg, lon_deg, altitude_ft, float(hdg), pitch_deg, float(roll),
            float(r["x_km"]), float(r["y_km"]), float(r["z_km"]), precompensation="none",
        )
        res_full = model.predict_ges_rx_power_dbm(
            lat_deg, lon_deg, altitude_ft, float(hdg), pitch_deg, float(roll),
            float(r["x_km"]), float(r["y_km"]), float(r["z_km"]), precompensation="full",
        )
        out.append(
            {
                "heading_deg": float(hdg),
                "roll_right_deg": float(roll),
                "body_azimuth_deg": res_none["body_azimuth_deg"],
                "body_elevation_deg": res_none["body_elevation_deg"],
                "antenna_gain_dbic": res_none["antenna_gain_dbic"],
                "rx_power_uncompensated_dbm": res_none["rx_power_dbm"],
                "rx_power_precompensated_dbm": res_full["rx_power_dbm"],
            }
        )
    return out
