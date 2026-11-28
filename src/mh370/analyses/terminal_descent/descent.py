"""End-of-flight propagation from 00:10:59 UTC cruise posterior to surface impact with 00:19 UTC observations."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numba as nb
import numpy as np

from mh370 import data
from mh370.lib import aircraft, atmosphere, bayes, constants, earth, satcom


@dataclass(frozen=True)
class DescentConfig:
    n_impact_samples: int = 8192
    data_treatment_0019: str = "bto_bfo1"  # "none" | "bto_only" | "bto_bfo1" | "bto_both_bfo"
    electrical_config: str = "mixture"     # "normal" | "alternate" | "mixture"
    p_alternate_prior: float = 0.35
    # Neutral 50/50 split between unpiloted (0.50) and piloted (0.25 straight glide, 0.25 turned glide)
    family_weights: tuple[float, float, float] = (0.50, 0.25, 0.25)
    sdu_warmup_bfo1_offset_mean_hz: float = 0.0
    sdu_warmup_bfo1_offset_sd_hz: float = 25.0
    sdu_warmup_bfo2_offset_sd_hz: float = 35.0
    logon_lag_mean_s: float = 146.0
    logon_lag_sd_s: float = 22.0
    silent_power_loss_prob: float = 0.12
    atmosphere_source: str = "era5"
    seed: int = 2014030801


@nb.njit(cache=True, parallel=True, fastmath=False)
def _propagate_exhaustion_and_descent_batch(
    t0_s: float,
    lat0: np.ndarray,
    lon0: np.ndarray,
    alt0_ft: np.ndarray,
    mach0: np.ndarray,
    hdg0_deg: np.ndarray,
    fuel_l0: np.ndarray,
    fuel_r0: np.ndarray,
    kappa: np.ndarray,
    flow_ratio: np.ndarray,
    elec_is_alt: np.ndarray,
    family_code: np.ndarray,
    bank_target_rad: np.ndarray,
    bank_rate_rad_s: np.ndarray,
    target_eas_mps: np.ndarray,
    pitch_g_offset: np.ndarray,
    target_glide_hdg_deg: np.ndarray,
    gen_coast_s: np.ndarray,
    zfw_kg: float,
    weights_t: np.ndarray,
    fls: np.ndarray,
    lrc_mach: np.ndarray,
    lrc_ff: np.ndarray,
    m084_fls: np.ndarray,
    m084_ff: np.ndarray,
    mrc_weights_t: np.ndarray,
    mrc_fls: np.ndarray,
    mrc_mach: np.ndarray,
    mrc_ff: np.ndarray,
    hold_weights_t: np.ndarray,
    hold_fls: np.ndarray,
    hold_mach: np.ndarray,
    hold_ff: np.ndarray,
    inop_weights_t: np.ndarray,
    inop_fls: np.ndarray,
    inop_ff: np.ndarray,
    query_times_s: np.ndarray,
    t_axis: np.ndarray,
    alt_axis: np.ndarray,
    lat_axis: np.ndarray,
    lon_axis: np.ndarray,
    temp_k_grid: np.ndarray,
    u_mps_grid: np.ndarray,
    v_mps_grid: np.ndarray,
    periodic_lon: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Propagate each particle from 00:10:59Z through 1st/2nd engine flame-out into 3-DOF aerodynamic descent."""
    n = lat0.shape[0]
    nq = query_times_s.shape[0]
    t_power_loss = np.empty(n, dtype=np.float64)
    imp_t = np.empty(n, dtype=np.float64)
    imp_lat = np.empty(n, dtype=np.float64)
    imp_lon = np.empty(n, dtype=np.float64)
    imp_spd = np.empty(n, dtype=np.float64)
    imp_gam = np.empty(n, dtype=np.float64)
    imp_hdg = np.empty(n, dtype=np.float64)
    imp_mass = np.empty(n, dtype=np.float64)
    imp_ke = np.empty(n, dtype=np.float64)
    q_all = np.full((n, nq, 7), math.nan, dtype=np.float64)

    dt_burn = 5.0
    for i in nb.prange(n):
        t = t0_s
        lat = lat0[i]
        lon = lon0[i]
        alt = alt0_ft[i]
        m_val = mach0[i]
        hdg = hdg0_deg[i]
        fl_l = fuel_l0[i]
        fl_r = fuel_r0[i]
        kap = kappa[i]
        r_lr = flow_ratio[i]

        t_fo1 = math.nan
        t_fo2 = math.nan
        if fl_l <= 0.0 or fl_r <= 0.0:
            t_fo1 = t0_s

        # Powered cruise continuation until both engines exhaust fuel, max 3600 s past 00:10:59Z
        for _ in range(720):
            tot_f = max(0.0, fl_l) + max(0.0, fl_r)
            if tot_f <= 0.0:
                t_fo2 = t
                break
            temp_k, uw, vw = atmosphere.interp_4d_atmosphere(
                t, alt, lat, lon, t_axis, alt_axis, lat_axis, lon_axis, temp_k_grid, u_mps_grid, v_mps_grid, periodic_lon
            )
            if math.isnan(temp_k):
                temp_k, _p0, _r0, _a0 = atmosphere.isa_state(alt)
                uw, vw = 0.0, 0.0
            _p_pa, _rho, a_mps = atmosphere.ambient_density_and_sound_speed(alt, temp_k)
            tas = m_val * a_mps
            ve = tas * math.sin(hdg * constants.DEG_TO_RAD) + uw
            vn = tas * math.cos(hdg * constants.DEG_TO_RAD) + vw
            vu = 0.0

            gross_kg = zfw_kg + tot_f
            if fl_l > 0.0 and fl_r > 0.0:
                q_tw, _ = aircraft.twin_fuel_flow_kg_h(
                    gross_kg, alt, m_val, temp_k, weights_t, fls, lrc_mach, lrc_ff, m084_fls, m084_ff,
                    mrc_weights_t, mrc_fls, mrc_mach, mrc_ff,
                    hold_weights_t, hold_fls, hold_mach, hold_ff,
                )
                burn = kap * q_tw * (dt_burn / 3600.0)
                fl_l -= burn / (1.0 + r_lr)
                fl_r -= burn * r_lr / (1.0 + r_lr)
                if (fl_l <= 0.0 or fl_r <= 0.0) and math.isnan(t_fo1):
                    t_fo1 = t + dt_burn
            else:
                if alt > 28000.0:
                    alt = max(28000.0, alt - 450.0 * (dt_burn / 60.0))
                    vu = -450.0 * constants.FT_TO_M / 60.0
                m_val = min(m_val, 0.79)
                q_1 = aircraft.single_engine_fuel_flow_kg_h(gross_kg, alt, m_val, temp_k, inop_weights_t, inop_fls, inop_ff)
                burn1 = kap * q_1 * (dt_burn / 3600.0)
                if fl_l > 0.0:
                    fl_l -= burn1
                else:
                    fl_r -= burn1
                if fl_l <= 0.0 and fl_r <= 0.0:
                    t_fo2 = t + dt_burn

            lat_n, lon_n = earth.step_wgs84_enu(lat, lon, ve, vn, alt * constants.FT_TO_M, dt_burn)
            t_next = t + dt_burn
            for qi in range(nq):
                tq = query_times_s[qi]
                if t <= tq <= t_next:
                    al = (tq - t) / dt_burn
                    q_all[i, qi, 0] = (1.0 - al) * lat + al * lat_n
                    dlon_s = ((lon_n - lon + 180.0) % 360.0) - 180.0
                    q_all[i, qi, 1] = ((lon + al * dlon_s + 180.0) % 360.0) - 180.0
                    q_all[i, qi, 2] = alt * constants.FT_TO_M
                    q_all[i, qi, 3] = ve
                    q_all[i, qi, 4] = vn
                    q_all[i, qi, 5] = vu
                    q_all[i, qi, 6] = 0.0
            lat, lon, t = lat_n, lon_n, t_next
            if not math.isnan(t_fo2):
                break

        if math.isnan(t_fo1):
            t_fo1 = t
        if math.isnan(t_fo2):
            t_fo2 = t

        t_p = (t_fo1 if elec_is_alt[i] else t_fo2) + gen_coast_s[i]
        t_power_loss[i] = t_p

        temp_k0, _, _ = atmosphere.interp_4d_atmosphere(
            t, alt, lat, lon, t_axis, alt_axis, lat_axis, lon_axis, temp_k_grid, u_mps_grid, v_mps_grid, periodic_lon
        )
        if math.isnan(temp_k0):
            temp_k0, _, _, _ = atmosphere.isa_state(alt)
        _, _, a0 = atmosphere.ambient_density_and_sound_speed(alt, temp_k0)
        tas0 = m_val * a0
        mass_end = zfw_kg + max(0.0, fl_l) + max(0.0, fl_r)
        imp_mass[i] = mass_end

        dt_desc = 0.5 if family_code[i] == 1 else 1.0
        it, ilat, ilon, ispd, igam, ihdg, ike, qs = aircraft.integrate_3dof_descent_rk4(
            t, lat, lon, alt, tas0, hdg, mass_end,
            bank_target_rad[i], bank_rate_rad_s[i], target_eas_mps[i], pitch_g_offset[i],
            dt_desc, 3600.0, query_times_s,
            t_axis, alt_axis, lat_axis, lon_axis, temp_k_grid, u_mps_grid, v_mps_grid, periodic_lon,
            target_glide_hdg_deg[i],
        )
        imp_t[i] = it
        imp_lat[i] = ilat
        imp_lon[i] = ilon
        imp_spd[i] = ispd
        imp_gam[i] = igam
        imp_hdg[i] = ihdg
        imp_ke[i] = ike
        for qi in range(nq):
            if not math.isnan(qs[qi, 0]):
                for c in range(7):
                    q_all[i, qi, c] = qs[qi, c]

    return t_power_loss, imp_t, imp_lat, imp_lon, imp_spd, imp_gam, imp_hdg, imp_mass, imp_ke, q_all


def propagate_to_surface_impact(
    airborne: bayes.AirborneSamples,
    cfg: DescentConfig | None = None,
) -> bayes.ImpactSamples:
    """Sample from `airborne` at 00:10:59 UTC, integrate 3-DOF descent, and weight by `00:19` SATCOM evidence."""
    cfg = cfg or DescentConfig()
    atm = atmosphere.AtmosphereField(data.load_atmosphere_dataset(cfg.atmosphere_source))
    fuel_model = aircraft.B777FuelModel(data.load_b777_fuel_tables())
    sat_df = data.load_mh370_satcom()

    r_19a = sat_df.filter(sat_df["epoch_id"] == "m0019a").row(0, named=True)
    r_19b = sat_df.filter(sat_df["epoch_id"] == "m0019b").row(0, named=True)
    query_times = np.array([float(r_19a["unix_s"]), float(r_19b["unix_s"])], dtype=np.float64)
    t_logon = float(r_19a["unix_s"])

    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_impact_samples
    parent_idx = bayes.systematic_resample(airborne.weights, rng)
    if len(parent_idx) != n:
        parent_idx = rng.choice(len(airborne.lat_deg), size=n, p=airborne.weights)

    lat0 = airborne.lat_deg[parent_idx].copy()
    lon0 = airborne.lon_deg[parent_idx].copy()
    alt0 = airborne.altitude_ft[parent_idx].copy()
    mach0 = airborne.mach[parent_idx].copy()
    hdg0 = airborne.true_heading_deg[parent_idx].copy()
    fl_l0 = airborne.fuel_left_kg[parent_idx].copy()
    fl_r0 = airborne.fuel_right_kg[parent_idx].copy()
    kap0 = airborne.kappa_fuel[parent_idx].copy()
    flow_r0 = airborne.flow_ratio[parent_idx].copy()
    b_mean0 = airborne.bfo_bias_mean_hz[parent_idx].copy()
    b_var0 = airborne.bfo_bias_var_hz2[parent_idx].copy()
    stratum0 = airborne.stratum[parent_idx].copy()
    t0_s = float(airborne.unix_s[0])

    if cfg.electrical_config == "alternate":
        elec_alt = np.ones(n, dtype=np.bool_)
    elif cfg.electrical_config == "normal":
        elec_alt = np.zeros(n, dtype=np.bool_)
    else:
        elec_alt = rng.random(n) < cfg.p_alternate_prior

    fam_probs = np.asarray(cfg.family_weights, dtype=np.float64)
    fam_probs = fam_probs / np.sum(fam_probs)
    family_code = rng.choice(np.array([0, 1, 2], dtype=np.int64), size=n, p=fam_probs)
    fam_names = np.empty(n, dtype=object)

    bank_rad = np.zeros(n, dtype=np.float64)
    bank_rate = np.zeros(n, dtype=np.float64)
    target_eas = np.zeros(n, dtype=np.float64)
    pitch_g = np.zeros(n, dtype=np.float64)
    target_glide_hdg = np.full(n, np.nan, dtype=np.float64)
    gen_coast = rng.uniform(5.0, 20.0, size=n)
    integrator_subkind = np.zeros(n, dtype=np.int64)

    for i in range(n):
        fc = family_code[i]
        sign = -1.0 if rng.random() < 0.5 else 1.0
        if fc == 0:
            # Unpiloted trimmed aircraft: 50% shallow-bank phugoid glide, 50% growing-bank spiral divergence
            if rng.random() < 0.5:
                fam_names[i] = "unpiloted_glide"
                integrator_subkind[i] = 0
                bank_rad[i] = sign * rng.uniform(5.0, 15.0) * constants.DEG_TO_RAD
                bank_rate[i] = rng.uniform(0.001, 0.004)
                target_eas[i] = rng.uniform(220.0, 270.0) * constants.KT_TO_MPS
                pitch_g[i] = -1e-4  # triggers unpiloted no-bank-compensation trim
            else:
                fam_names[i] = "unpiloted_dive"
                integrator_subkind[i] = 1
                bank_rad[i] = sign * rng.uniform(35.0, 58.0) * constants.DEG_TO_RAD
                bank_rate[i] = rng.uniform(0.004, 0.012)
                target_eas[i] = rng.uniform(250.0, 310.0) * constants.KT_TO_MPS
                pitch_g[i] = -1e-4  # unpiloted spiral dive driven by bank divergence rather than forced pitch-down
        elif fc == 1:
            # Piloted straight glide: holds cruise heading (+/- 8 deg) via gentle bank after flame-out
            fam_names[i] = "piloted_glide"
            integrator_subkind[i] = 0
            target_glide_hdg[i] = (hdg0[i] + rng.uniform(-8.0, 8.0)) % 360.0
            bank_rad[i] = 12.0 * constants.DEG_TO_RAD
            bank_rate[i] = 0.08
            target_eas[i] = rng.uniform(208.0, 228.0) * constants.KT_TO_MPS
            pitch_g[i] = 0.0
        else:
            # Piloted turned glide: executes a physical 20-30 deg banked turn to a new heading after flame-out
            fam_names[i] = "piloted_turn"
            integrator_subkind[i] = 0
            target_glide_hdg[i] = rng.uniform(0.0, 360.0)
            bank_rad[i] = rng.uniform(20.0, 30.0) * constants.DEG_TO_RAD
            bank_rate[i] = 0.06
            target_eas[i] = rng.uniform(205.0, 230.0) * constants.KT_TO_MPS
            pitch_g[i] = 0.0

    t_p, imp_t, imp_lat, imp_lon, imp_spd, imp_gam, imp_hdg, imp_mass, imp_ke, q_all = _propagate_exhaustion_and_descent_batch(
        t0_s, lat0, lon0, alt0, mach0, hdg0, fl_l0, fl_r0, kap0, flow_r0,
        elec_alt, integrator_subkind, bank_rad, bank_rate, target_eas, pitch_g, target_glide_hdg, gen_coast,
        fuel_model.zfw_kg,
        fuel_model.weights_t, fuel_model.fls, fuel_model.lrc_mach, fuel_model.lrc_ff, fuel_model.m084_fls, fuel_model.m084_ff,
        fuel_model.mrc_weights_t, fuel_model.mrc_fls, fuel_model.mrc_mach, fuel_model.mrc_ff,
        fuel_model.hold_weights_t, fuel_model.hold_fls, fuel_model.holding_mach, fuel_model.holding_ff,
        fuel_model.inop_weights_t, fuel_model.inop_fls, fuel_model.lrc_inop_ff,
        query_times,
        atm.t_axis, atm.alt_axis, atm.lat_axis, atm.lon_axis, atm.temp_k, atm.u_mps, atm.v_mps, atm.periodic_lon,
    )

    # Evaluate 00:19 airborne indicator, SDU log-on lag likelihood, and selected BTO/BFO treatment
    log_lik = np.full(n, -np.inf, dtype=np.float64)
    bto_19a, bto_sd_19a = float(r_19a["bto_us"]), float(r_19a["bto_sd_us"])
    bto_19b, bto_sd_19b = float(r_19b["bto_us"]), float(r_19b["bto_sd_us"])
    bfo_19a, bfo_sd_19a = float(r_19a["bfo_hz"]), float(r_19a["bfo_sd_hz"])
    bfo_19b, bfo_sd_19b = float(r_19b["bfo_hz"]), float(r_19b["bfo_sd_hz"])

    sx_a, sy_a, sz_a = float(r_19a["x_km"]), float(r_19a["y_km"]), float(r_19a["z_km"])
    svx_a, svy_a, svz_a, afc_a = float(r_19a["vx_km_s"]), float(r_19a["vy_km_s"]), float(r_19a["vz_km_s"]), float(r_19a["satellite_afc_hz"])
    sx_b, sy_b, sz_b = float(r_19b["x_km"]), float(r_19b["y_km"]), float(r_19b["z_km"])
    svx_b, svy_b, svz_b, afc_b = float(r_19b["vx_km_s"]), float(r_19b["vy_km_s"]), float(r_19b["vz_km_s"]), float(r_19b["satellite_afc_hz"])

    w_window_s = 900.0
    for i in range(n):
        # Aircraft must still be airborne at 00:19:37.443Z (`q_all[i, 1, 0]` finite)
        if math.isnan(q_all[i, 0, 0]) or math.isnan(q_all[i, 1, 0]):
            continue
        lag = t_logon - t_p[i]
        f_lag = 0.0
        if lag > 30.0:
            f_lag = math.exp(-0.5 * ((lag - cfg.logon_lag_mean_s) / cfg.logon_lag_sd_s) ** 2) / (
                math.sqrt(2.0 * math.pi) * cfg.logon_lag_sd_s
            )
        p_timing = (1.0 - cfg.silent_power_loss_prob) * f_lag + (cfg.silent_power_loss_prob / w_window_s)
        if p_timing <= 0.0:
            continue
        ll = math.log(p_timing)

        if cfg.data_treatment_0019 != "none":
            la_a, lo_a, al_m_a, ve_a, vn_a, vu_a = q_all[i, 0, :6]
            la_b, lo_b, al_m_b, ve_b, vn_b, vu_b = q_all[i, 1, :6]
            pred_bto_a = satcom.predict_bto_us(la_a, lo_a, al_m_a * constants.M_TO_FT, sx_a, sy_a, sz_a)
            pred_bto_b = satcom.predict_bto_us(la_b, lo_b, al_m_b * constants.M_TO_FT, sx_b, sy_b, sz_b)
            ll += -0.5 * (math.log(2.0 * math.pi * bto_sd_19a**2) + ((bto_19a - pred_bto_a) / bto_sd_19a) ** 2)
            ll += -0.5 * (math.log(2.0 * math.pi * bto_sd_19b**2) + ((bto_19b - pred_bto_b) / bto_sd_19b) ** 2)

            if cfg.data_treatment_0019 in ("bto_bfo1", "bto_both_bfo"):
                pred_bfo_a = satcom.predict_bfo_no_bias_hz(
                    la_a, lo_a, al_m_a * constants.M_TO_FT, ve_a, vn_a, vu_a, sx_a, sy_a, sz_a, svx_a, svy_a, svz_a, afc_a
                )
                eff_sd1 = math.sqrt(bfo_sd_19a**2 + b_var0[i] + cfg.sdu_warmup_bfo1_offset_sd_hz**2)
                nu1 = bfo_19a - (pred_bfo_a + b_mean0[i] + cfg.sdu_warmup_bfo1_offset_mean_hz)
                ll += -0.5 * (math.log(2.0 * math.pi * eff_sd1**2) + (nu1 / eff_sd1) ** 2)

            if cfg.data_treatment_0019 == "bto_both_bfo":
                pred_bfo_b = satcom.predict_bfo_no_bias_hz(
                    la_b, lo_b, al_m_b * constants.M_TO_FT, ve_b, vn_b, vu_b, sx_b, sy_b, sz_b, svx_b, svy_b, svz_b, afc_b
                )
                eff_sd2 = math.sqrt(bfo_sd_19b**2 + b_var0[i] + cfg.sdu_warmup_bfo2_offset_sd_hz**2)
                nu2 = bfo_19b - (pred_bfo_b + b_mean0[i])
                ll += -0.5 * (math.log(2.0 * math.pi * eff_sd2**2) + (nu2 / eff_sd2) ** 2)

        log_lik[i] = ll

    inc_log_z = bayes.log_mean_exp(log_lik)
    total_log_z = airborne.log_evidence + inc_log_z
    prior_lw = log_lik - math.log(n)

    # Project each impact sample onto the 7th BTO arc (`m0019a` at sea level) for cross-arc decomposition
    arc_lat = imp_lat.copy()
    arc_lon = np.array(
        [satcom.solve_arc_longitude_deg(float(la), 0.0, bto_19a, sx_a, sy_a, sz_a) for la in arc_lat],
        dtype=np.float64,
    )

    return bayes.ImpactSamples(
        impact_unix_s=imp_t,
        lat_deg=imp_lat,
        lon_deg=imp_lon,
        speed_mps=imp_spd,
        flight_path_angle_deg=imp_gam,
        heading_deg=imp_hdg,
        mass_kg=imp_mass,
        kinetic_energy_gj=imp_ke,
        descent_family=fam_names,
        route_stratum=stratum0,
        prior_log_weights=prior_lw,
        base_log_evidence=total_log_z,
        arc_lat_deg=arc_lat,
        arc_lon_deg=arc_lon,
    )
