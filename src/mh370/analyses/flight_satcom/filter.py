"""Sequential Monte Carlo filter for airborne radar, SATCOM BTO/BFO, airway LNAV, and 777 fuel endurance."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numba as nb
import numpy as np

from mh370 import data
from mh370.lib import aircraft, atmosphere, bayes, constants, earth, satcom


@dataclass(frozen=True)
class CruiseFilterConfig:
    n_particles_per_mode: int = 4096
    use_bfo: bool = True
    use_radar: bool = True
    use_fuel: bool = True
    bfo_sd_override_hz: float | None = 4.32  # Davey Table 5.1 empirical R-channel noise; None uses CSV (7.0 Hz)
    bfo_bias_prior_mean_hz: float = 150.0
    bfo_bias_prior_sd_hz: float = 25.0
    bfo_drift_psd_hz2_per_s: float = 0.0
    include_vertical_rate_noise: bool = False
    vertical_rate_sd_fpm: float = 150.0
    dt_step_s: float = 10.0
    ess_resample_fraction: float = 0.50
    atmosphere_source: str = "era5"
    seed: int = 20140308


@nb.njit(cache=True, parallel=True, fastmath=False)
def _propagate_cruise_step(
    t0_s: float,
    t1_s: float,
    dt_max_s: float,
    mode_code: int,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    alt_ft: np.ndarray,
    mach: np.ndarray,
    ctrl_deg: np.ndarray,
    hdg_out_deg: np.ndarray,
    trk_out_deg: np.ndarray,
    ve_out_mps: np.ndarray,
    vn_out_mps: np.ndarray,
    vu_out_mps: np.ndarray,
    fuel_l_kg: np.ndarray,
    fuel_r_kg: np.ndarray,
    kappa: np.ndarray,
    flow_ratio: np.ndarray,
    tau_manoeuvre_s: np.ndarray,
    wp_seq_lats: np.ndarray,
    wp_seq_lons: np.ndarray,
    wp_idx: np.ndarray,
    use_fuel: bool,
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
    t_axis: np.ndarray,
    alt_axis: np.ndarray,
    lat_axis: np.ndarray,
    lon_axis: np.ndarray,
    temp_k_grid: np.ndarray,
    u_mps_grid: np.ndarray,
    v_mps_grid: np.ndarray,
    periodic_lon: bool,
    decl_grid: np.ndarray,
    decl_lat0: float,
    decl_lon0: float,
    decl_step: float,
    alive: np.ndarray,
    rng_seeds: np.ndarray,
    allow_turns: bool,
    include_vr: bool,
    vr_sd_mps: float,
) -> None:
    """Propagate all particles in one lateral autopilot stratum from `t0_s` to `t1_s`."""
    n_p = lat_deg.shape[0]
    span = t1_s - t0_s
    if span <= 0.0:
        return
    n_sub = max(1, int(math.ceil(span / dt_max_s)))
    h = span / n_sub
    sqrt_h = math.sqrt(h)

    for p in nb.prange(n_p):
        if not alive[p]:
            continue
        st = rng_seeds[p]
        lat = lat_deg[p]
        lon = lon_deg[p]
        alt = alt_ft[p]
        m_val = mach[p]
        ctrl = ctrl_deg[p]
        fl_l = fuel_l_kg[p]
        fl_r = fuel_r_kg[p]
        kap = kappa[p]
        r_lr = flow_ratio[p]
        tau_m = tau_manoeuvre_s[p]
        w_i = wp_idx[p]

        ve_last = 0.0
        vn_last = 0.0
        vu_last = 0.0
        hdg_last = ctrl
        trk_last = ctrl

        for s_i in range(n_sub):
            t_cur = t0_s + s_i * h

            # Uniform / Gaussian PRNG updates
            st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u_turn = float(st >> np.uint64(11)) * (1.0 / 9007199254740992.0)

            # Poisson lateral turn process in free-cruise modes (Davey ch. 6)
            if allow_turns and mode_code < 4:
                p_turn = 1.0 - math.exp(-h / max(tau_m, 300.0))
                if u_turn < p_turn:
                    st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                    u_ang = float(st >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                    ctrl = u_ang * 360.0
                    # Small probability of flight-level or Mach adjustment at a lateral turn
                    st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                    u_fl = float(st >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                    if u_fl < 0.15:
                        st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                        u_lvl = float(st >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                        alt = 29000.0 + math.floor(u_lvl * 12.0) * 1000.0
                        m_val = min(0.85, max(0.76, m_val + (u_lvl - 0.5) * 0.03))
            elif mode_code == 4:
                # LNAV great-circle waypoint sequence with 8 NM fly-by anticipation; holds open-ocean track after final fix
                n_wp = wp_seq_lats.shape[1]
                if w_i < n_wp:
                    wlat = wp_seq_lats[p, w_i]
                    wlon = wp_seq_lons[p, w_i]
                    if not math.isnan(wlat):
                        dist_wp = earth.great_circle_distance_m(lat, lon, wlat, wlon)
                        if dist_wp < 8.0 * constants.NM_TO_M:
                            if w_i + 1 < n_wp and not math.isnan(wp_seq_lats[p, w_i + 1]):
                                w_i += 1
                                wlat = wp_seq_lats[p, w_i]
                                wlon = wp_seq_lons[p, w_i]
                            else:
                                # Exited final named fix into open ocean: draw free continuation turn +/- 45 deg
                                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                                u_exit = float(st >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                                ctrl = (ctrl + (u_exit - 0.5) * 90.0) % 360.0
                                w_i = n_wp
                        if w_i < n_wp:
                            p1 = lat * constants.DEG_TO_RAD
                            p2 = wlat * constants.DEG_TO_RAD
                            dl = (wlon - lon) * constants.DEG_TO_RAD
                            brg = math.atan2(
                                math.sin(dl) * math.cos(p2),
                                math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl),
                            )
                            ctrl = (brg * constants.RAD_TO_DEG) % 360.0
                    else:
                        w_i = n_wp

            # Ornstein-Uhlenbeck small cruise Mach / angle jitter
            st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u_n1 = max(1e-12, float(st >> np.uint64(11)) * (1.0 / 9007199254740992.0))
            st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u_n2 = float(st >> np.uint64(11)) * (1.0 / 9007199254740992.0)
            z0 = math.sqrt(-2.0 * math.log(u_n1)) * math.cos(2.0 * math.pi * u_n2)
            z1 = math.sqrt(-2.0 * math.log(u_n1)) * math.sin(2.0 * math.pi * u_n2)

            m_val = min(0.86, max(0.72, m_val + 3.0e-4 * sqrt_h * z0))
            ctrl_diff = 0.025 if mode_code == 4 else 0.045
            ctrl = (ctrl + ctrl_diff * sqrt_h * z1) % 360.0

            temp_k, uw, vw = atmosphere.interp_4d_atmosphere(
                t_cur, alt, lat, lon, t_axis, alt_axis, lat_axis, lon_axis, temp_k_grid, u_mps_grid, v_mps_grid, periodic_lon
            )
            if math.isnan(temp_k):
                alive[p] = False
                break

            _p_pa, _rho, a_mps = atmosphere.ambient_density_and_sound_speed(alt, temp_k)
            tas_mps = m_val * a_mps

            decl = 0.0
            if mode_code == 1 or mode_code == 3:
                decl = earth.interp_declination_deg(lat, lon, decl_grid, decl_lat0, decl_lon0, decl_step)
                if math.isnan(decl):
                    alive[p] = False
                    break

            eff_mode = 2 if mode_code == 4 else mode_code
            ve, vn, hdg_last, trk_last = aircraft.resolve_wind_triangle(tas_mps, ctrl, eff_mode, decl, uw, vw)
            if math.isnan(ve):
                alive[p] = False
                break

            vu = 0.0
            if include_vr:
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                uv1 = max(1e-12, float(st >> np.uint64(11)) * (1.0 / 9007199254740992.0))
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                uv2 = float(st >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                vu = vr_sd_mps * math.sqrt(-2.0 * math.log(uv1)) * math.cos(2.0 * math.pi * uv2)
                alt = min(43000.0, max(15000.0, alt + vu * h * constants.M_TO_FT))

            if use_fuel:
                tot_fuel = max(0.0, fl_l) + max(0.0, fl_r)
                if tot_fuel <= 0.0:
                    alive[p] = False
                    break
                gross_kg = zfw_kg + tot_fuel
                if fl_l > 0.0 and fl_r > 0.0:
                    q_twin, _ex = aircraft.twin_fuel_flow_kg_h(
                        gross_kg, alt, m_val, temp_k, weights_t, fls, lrc_mach, lrc_ff, m084_fls, m084_ff,
                        mrc_weights_t, mrc_fls, mrc_mach, mrc_ff,
                        hold_weights_t, hold_fls, hold_mach, hold_ff,
                    )
                    if math.isnan(q_twin):
                        alive[p] = False
                        break
                    burn_tot = kap * q_twin * (h / 3600.0)
                    fl_l -= burn_tot / (1.0 + r_lr)
                    fl_r -= burn_tot * r_lr / (1.0 + r_lr)
                else:
                    # Single-engine drift-down toward ~FL280 at M0.78
                    if alt > 28000.0:
                        alt = max(28000.0, alt - 450.0 * (h / 60.0))
                        vu = -450.0 * constants.FT_TO_M / 60.0
                    m_val = min(m_val, 0.79)
                    q_one = aircraft.single_engine_fuel_flow_kg_h(
                        gross_kg, alt, m_val, temp_k, inop_weights_t, inop_fls, inop_ff
                    )
                    if math.isnan(q_one):
                        alive[p] = False
                        break
                    burn_1 = kap * q_one * (h / 3600.0)
                    if fl_l > 0.0:
                        fl_l -= burn_1
                    else:
                        fl_r -= burn_1
                if fl_l <= 0.0 and fl_r <= 0.0:
                    alive[p] = False
                    break

            lat, lon = earth.step_wgs84_enu(lat, lon, ve, vn, alt * constants.FT_TO_M, h)
            if abs(lat) > 85.0:
                alive[p] = False
                break
            ve_last = ve
            vn_last = vn
            vu_last = vu

        lat_deg[p] = lat
        lon_deg[p] = lon
        alt_ft[p] = alt
        mach[p] = m_val
        ctrl_deg[p] = ctrl
        hdg_out_deg[p] = hdg_last
        trk_out_deg[p] = trk_last
        ve_out_mps[p] = ve_last
        vn_out_mps[p] = vn_last
        vu_out_mps[p] = vu_last
        fuel_l_kg[p] = fl_l
        fuel_r_kg[p] = fl_r
        wp_idx[p] = w_i
        rng_seeds[p] = st


def _build_waypoint_routes(n_particles: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Construct a direction-balanced regional airway prior from `waypoints.csv` without southbound cherry-picking."""
    wp_df = data.load_waypoints()
    coords = {r["name"]: (float(r["lat_deg"]), float(r["lon_deg"])) for r in wp_df.iter_rows(named=True)}

    # Four equally weighted exit corridors leaving VAMPI -> MEKAR -> NILAM:
    # north (Bay of Bengal N877), northwest (Andaman FIR), southwest (Cocos), and south (Jakarta/Perth FIR)
    corridor_groups: list[list[list[str]]] = [
        [
            ["VAMPI", "MEKAR", "NILAM", "LAGOG", "DOTEN", "SADAP", "ORARA", "SUPLU", "NODAX", "VVZ"],
            ["VAMPI", "MEKAR", "NILAM", "SAMAK", "LAGOG", "DOTEN", "SADAP", "ORARA"],
        ],
        [
            ["VAMPI", "MEKAR", "NILAM", "IGOGU", "LAGOG", "DOTEN"],
            ["VAMPI", "MEKAR", "NILAM", "SAMAK", "LAGOG"],
        ],
        [
            ["VAMPI", "MEKAR", "NILAM", "IGOGU", "NOPEK", "BEDAX", "YPCC"],
            ["VAMPI", "MEKAR", "NILAM", "ANOKO", "BEDAX", "YPCC"],
        ],
        [
            ["VAMPI", "MEKAR", "NILAM", "IGOGU", "NOPEK", "BEDAX", "ISBIX", "MUTMI", "RUNUT"],
            ["VAMPI", "MEKAR", "NILAM", "ANOKO", "BEDAX", "ISBIX", "POSOD", "BEBIM"],
            ["VAMPI", "MEKAR", "NILAM", "IGOGU", "BULVA", "ISBIX", "PIPOV", "RUNUT"],
        ],
    ]
    resolved_groups: list[list[list[tuple[float, float]]]] = []
    for grp in corridor_groups:
        r_grp = []
        for ch in grp:
            pts = [coords[w] for w in ch if w in coords]
            if len(pts) >= 3:
                r_grp.append(pts)
        if r_grp:
            resolved_groups.append(r_grp)

    max_len = max(len(c) for grp in resolved_groups for c in grp)
    seq_lats = np.full((n_particles, max_len), np.nan, dtype=np.float64)
    seq_lons = np.full((n_particles, max_len), np.nan, dtype=np.float64)
    group_choices = rng.integers(0, len(resolved_groups), size=n_particles)
    for i in range(n_particles):
        grp = resolved_groups[int(group_choices[i])]
        pts = grp[int(rng.integers(0, len(grp)))]
        for k, (la, lo) in enumerate(pts):
            seq_lats[i, k] = la
            seq_lons[i, k] = lo
    return seq_lats, seq_lons


def _run_single_mode_smc(
    mode_code: int,
    mode_name: str,
    events: list[dict],
    t_init: float,
    init_lat: float,
    init_lon: float,
    init_pos_sd_nm: float,
    init_trk_deg: float,
    init_trk_sd_deg: float,
    cfg: CruiseFilterConfig,
    atm: atmosphere.AtmosphereField,
    decl: earth.DeclinationField,
    fuel_model: aircraft.B777FuelModel,
    rng: np.random.Generator,
    is_mh370: bool = True,
) -> dict:
    n = cfg.n_particles_per_mode
    dlat_sd = (init_pos_sd_nm * constants.NM_TO_M / constants.MEAN_EARTH_RADIUS_M) * constants.RAD_TO_DEG
    dlon_sd = dlat_sd / max(math.cos(init_lat * constants.DEG_TO_RAD), 0.1)

    lat = rng.normal(init_lat, dlat_sd, size=n)
    lon = rng.normal(init_lon, dlon_sd, size=n)
    alt = rng.choice(np.array([29000.0, 31000.0, 33000.0, 35000.0, 37000.0, 39000.0, 41000.0]), size=n)
    # Uniform subsonic cruise Mach prior [0.72, 0.85] (210-330 KCAS envelope) rather than tight M0.82 Gaussian
    mach = rng.uniform(0.72, 0.85, size=n)

    decl0 = float(decl(init_lat, init_lon))
    base_angle = init_trk_deg - (decl0 if mode_code in (1, 3) else 0.0)
    ctrl = (rng.normal(base_angle, init_trk_sd_deg, size=n)) % 360.0
    hdg = ctrl.copy()
    trk = np.full(n, init_trk_deg, dtype=np.float64)
    ve = np.zeros(n, dtype=np.float64)
    vn = np.zeros(n, dtype=np.float64)
    vu = np.zeros(n, dtype=np.float64)

    kappa = np.clip(rng.normal(1.0004, 0.0196, size=n), 0.92, 1.08)
    tot_fuel_init = fuel_model.initial_fuel_1706z_kg - 7228.0 * kappa
    delta_lr = rng.normal(221.0, 120.0, size=n)
    fuel_l = 0.5 * (tot_fuel_init + delta_lr)
    fuel_r = 0.5 * (tot_fuel_init - delta_lr)
    flow_ratio = np.clip(rng.normal(1.021, 0.008, size=n), 0.98, 1.06)
    # Davey et al. (2016) ch. 6: Jeffreys prior on manoeuvre waiting time tau over [0.1 h, 10.0 h]
    tau_m = np.exp(rng.uniform(math.log(360.0), math.log(36_000.0), size=n))

    if mode_code == 4 and is_mh370:
        wp_lats, wp_lons = _build_waypoint_routes(n, rng)
    else:
        wp_lats = np.full((n, 1), np.nan, dtype=np.float64)
        wp_lons = np.full((n, 1), np.nan, dtype=np.float64)
    wp_idx = np.zeros(n, dtype=np.int64)

    bias_mean = np.full(n, cfg.bfo_bias_prior_mean_hz, dtype=np.float64)
    bias_var = np.full(n, cfg.bfo_bias_prior_sd_hz**2, dtype=np.float64)
    last_bfo_t = t_init

    alive = np.ones(n, dtype=np.bool_)
    log_w = np.full(n, -math.log(n), dtype=np.float64)
    log_evidence = 0.0
    rng_seeds = rng.integers(1, 2**62, size=n, dtype=np.uint64)

    t_curr = t_init
    vr_sd_mps = cfg.vertical_rate_sd_fpm * constants.FT_TO_M / 60.0

    for ev in events:
        t_ev = float(ev["unix_s"])
        allow_turns = True
        _propagate_cruise_step(
            t_curr, t_ev, cfg.dt_step_s, mode_code,
            lat, lon, alt, mach, ctrl, hdg, trk, ve, vn, vu,
            fuel_l, fuel_r, kappa, flow_ratio, tau_m,
            wp_lats, wp_lons, wp_idx,
            cfg.use_fuel, fuel_model.zfw_kg,
            fuel_model.weights_t, fuel_model.fls, fuel_model.lrc_mach, fuel_model.lrc_ff, fuel_model.m084_fls, fuel_model.m084_ff,
            fuel_model.mrc_weights_t, fuel_model.mrc_fls, fuel_model.mrc_mach, fuel_model.mrc_ff,
            fuel_model.hold_weights_t, fuel_model.hold_fls, fuel_model.holding_mach, fuel_model.holding_ff,
            fuel_model.inop_weights_t, fuel_model.inop_fls, fuel_model.lrc_inop_ff,
            atm.t_axis, atm.alt_axis, atm.lat_axis, atm.lon_axis, atm.temp_k, atm.u_mps, atm.v_mps, atm.periodic_lon,
            decl.declination_deg, decl.lat0, decl.lon0, decl.step,
            alive, rng_seeds, allow_turns, cfg.include_vertical_rate_noise, vr_sd_mps,
        )
        t_curr = t_ev

        inc_lw = np.where(alive, 0.0, -np.inf)
        if not np.any(alive):
            return {"log_evidence": -math.inf, "alive": 0}

        kind = ev["type"]
        if kind == "radar_point":
            rlat, rlon, rsd = ev["lat_deg"], ev["lon_deg"], ev["sd_nm"]
            eps_out, sd_out = 0.10, 50.0
            for i in range(n):
                if not alive[i]:
                    continue
                d_nm = earth.great_circle_distance_m(lat[i], lon[i], rlat, rlon) * constants.M_TO_NM
                l_in = math.exp(-0.5 * (d_nm / rsd) ** 2) / (2.0 * math.pi * rsd * rsd)
                l_out = math.exp(-0.5 * (d_nm / sd_out) ** 2) / (2.0 * math.pi * sd_out * sd_out)
                inc_lw[i] += math.log((1.0 - eps_out) * l_in + eps_out * l_out)
        elif kind == "radar_corridor":
            la1, lo1, la2, lo2, rsd = ev["lat_deg"], ev["lon_deg"], ev["end_lat_deg"], ev["end_lon_deg"], ev["sd_nm"]
            for i in range(n):
                if not alive[i]:
                    continue
                xt_nm = earth.cross_track_distance_m(lat[i], lon[i], la1, lo1, la2, lo2) * constants.M_TO_NM
                inc_lw[i] += -0.5 * (math.log(2.0 * math.pi * rsd * rsd) + (xt_nm / rsd) ** 2)
        elif kind == "satcom":
            sx, sy, sz = ev["x_km"], ev["y_km"], ev["z_km"]
            svx, svy, svz = ev["vx_km_s"], ev["vy_km_s"], ev["vz_km_s"]
            afc = ev["satellite_afc_hz"]
            has_bto = ev["bto_us"] is not None and not math.isnan(ev["bto_us"])
            has_bfo = cfg.use_bfo and ev["bfo_hz"] is not None and not math.isnan(ev["bfo_hz"])
            bto_obs = float(ev["bto_us"]) if has_bto else 0.0
            bto_sd = float(ev["bto_sd_us"]) if has_bto else 1.0
            bfo_obs = float(ev["bfo_hz"]) if has_bfo else 0.0
            bfo_sd = float(cfg.bfo_sd_override_hz if cfg.bfo_sd_override_hz is not None else ev["bfo_sd_hz"]) if has_bfo else 1.0
            dt_bfo = t_ev - last_bfo_t

            for i in range(n):
                if not alive[i]:
                    continue
                if has_bto:
                    bto_p = satcom.predict_bto_us(lat[i], lon[i], alt[i], sx, sy, sz)
                    inc_lw[i] += -0.5 * (math.log(2.0 * math.pi * bto_sd * bto_sd) + ((bto_obs - bto_p) / bto_sd) ** 2)
                if has_bfo:
                    bfo_p = satcom.predict_bfo_no_bias_hz(
                        lat[i], lon[i], alt[i], ve[i], vn[i], vu[i], sx, sy, sz, svx, svy, svz, afc
                    )
                    ll_b, bm_new, bv_new = satcom.kalman_bfo_update(
                        bfo_obs, bfo_p, bfo_sd, bias_mean[i], bias_var[i], dt_bfo, cfg.bfo_drift_psd_hz2_per_s
                    )
                    inc_lw[i] += ll_b
                    bias_mean[i] = bm_new
                    bias_var[i] = bv_new
            if has_bfo:
                last_bfo_t = t_ev

        # Accumulate exact SMC marginal likelihood increment: Z_t / Z_{t-1} = sum_i w_{t-1,i} * L_t(x_{t,i})
        w_prev = bayes.normalize_log_weights(log_w)
        step_log_z = bayes.log_mean_exp(inc_lw, w_prev)
        if not math.isfinite(step_log_z):
            return {"log_evidence": -math.inf, "alive": 0}
        log_evidence += step_log_z
        log_w = log_w + inc_lw
        log_w = np.log(np.maximum(bayes.normalize_log_weights(log_w), 1e-300))

        ess_now = bayes.effective_sample_size(log_w)
        if ess_now < cfg.ess_resample_fraction * n:
            w_norm = bayes.normalize_log_weights(log_w)
            idx = bayes.systematic_resample(w_norm, rng)
            lat = lat[idx].copy()
            lon = lon[idx].copy()
            alt = alt[idx].copy()
            # Liu & West (2001) variance-preserving kernel shrinkage on latent flight parameters (never teleport lat/lon)
            h_lw = 0.15
            a_lw = math.sqrt(1.0 - h_lw * h_lw)
            m_mean = float(np.sum(w_norm * mach))
            m_sd = float(math.sqrt(max(np.sum(w_norm * (mach - m_mean) ** 2), 1e-8)))
            mach = np.clip(a_lw * mach[idx] + (1.0 - a_lw) * m_mean + h_lw * m_sd * rng.normal(size=n), 0.72, 0.86)

            # Circular Liu-West rejuvenation for control angle
            c_rad = ctrl * constants.DEG_TO_RAD
            c_mean = math.atan2(float(np.sum(w_norm * np.sin(c_rad))), float(np.sum(w_norm * np.cos(c_rad))))
            c_diff = np.arctan2(np.sin(c_rad - c_mean), np.cos(c_rad - c_mean))
            c_sd = float(math.sqrt(max(np.sum(w_norm * c_diff**2), 1e-6)))
            c_res = c_mean + a_lw * c_diff[idx] + h_lw * min(c_sd, 0.15) * rng.normal(size=n)
            ctrl = (c_res * constants.RAD_TO_DEG) % 360.0

            hdg = hdg[idx].copy()
            trk = trk[idx].copy()
            ve = ve[idx].copy()
            vn = vn[idx].copy()
            vu = vu[idx].copy()
            fuel_l = fuel_l[idx].copy()
            fuel_r = fuel_r[idx].copy()
            k_mean = float(np.sum(w_norm * kappa))
            k_sd = float(math.sqrt(max(np.sum(w_norm * (kappa - k_mean) ** 2), 1e-8)))
            kappa = np.clip(a_lw * kappa[idx] + (1.0 - a_lw) * k_mean + h_lw * k_sd * rng.normal(size=n), 0.92, 1.08)
            flow_ratio = flow_ratio[idx].copy()
            lt_arr = np.log(tau_m)
            lt_mean = float(np.sum(w_norm * lt_arr))
            lt_sd = float(math.sqrt(max(np.sum(w_norm * (lt_arr - lt_mean) ** 2), 1e-6)))
            tau_m = np.clip(np.exp(a_lw * lt_arr[idx] + (1.0 - a_lw) * lt_mean + h_lw * lt_sd * rng.normal(size=n)), 360.0, 36_000.0)
            wp_lats = wp_lats[idx].copy()
            wp_lons = wp_lons[idx].copy()
            wp_idx = wp_idx[idx].copy()
            bias_mean = bias_mean[idx].copy()
            bias_var = bias_var[idx].copy()
            alive = np.ones(n, dtype=np.bool_)
            rng_seeds = rng.integers(1, 2**62, size=n, dtype=np.uint64)
            log_w = np.full(n, -math.log(n), dtype=np.float64)

    return {
        "mode_name": mode_name,
        "unix_s": np.full(n, t_curr, dtype=np.float64),
        "lat_deg": lat,
        "lon_deg": lon,
        "altitude_ft": alt,
        "mach": mach,
        "control_angle_deg": ctrl,
        "true_heading_deg": hdg,
        "true_track_deg": trk,
        "fuel_left_kg": fuel_l,
        "fuel_right_kg": fuel_r,
        "kappa_fuel": kappa,
        "flow_ratio": flow_ratio,
        "bfo_bias_mean_hz": bias_mean,
        "bfo_bias_var_hz2": bias_var,
        "log_weights": log_w,
        "log_evidence": log_evidence,
        "alive": int(np.sum(alive)),
    }


def run_mh370_cruise_filter(cfg: CruiseFilterConfig | None = None) -> bayes.AirborneSamples:
    """Run the 5-stratum airborne SMC filter from 18:01:49 UTC radar anchor through 00:10:59 UTC."""
    cfg = cfg or CruiseFilterConfig()
    atm = atmosphere.AtmosphereField(data.load_atmosphere_dataset(cfg.atmosphere_source))
    decl = earth.DeclinationField()
    fuel_model = aircraft.B777FuelModel(data.load_b777_fuel_tables())

    radar_df = data.load_mh370_radar()
    r0 = radar_df.filter(radar_df["epoch_id"] == "r1801").row(0, named=True)
    t_init = float(r0["unix_s"])
    init_lat = float(r0["lat_deg"])
    init_lon = float(r0["lon_deg"])
    init_pos_sd_nm = float(r0["sd_nm"])
    init_trk_deg = 289.7

    events: list[dict] = []
    if cfg.use_radar:
        for row in radar_df.iter_rows(named=True):
            if row["epoch_id"] == "r1801":
                continue
            events.append(
                {
                    "unix_s": float(row["unix_s"]),
                    "type": "radar_point" if row["kind"] == "point" else "radar_corridor",
                    "lat_deg": float(row["lat_deg"]),
                    "lon_deg": float(row["lon_deg"]),
                    "end_lat_deg": float(row["end_lat_deg"]) if row["end_lat_deg"] is not None else np.nan,
                    "end_lon_deg": float(row["end_lon_deg"]) if row["end_lon_deg"] is not None else np.nan,
                    "sd_nm": float(row["sd_nm"]),
                }
            )

    sat_df = data.load_mh370_satcom()
    for row in sat_df.iter_rows(named=True):
        cruise_flags = str(row["cruise"] or "").split()
        if not cruise_flags or row["epoch_id"].startswith("m0019"):
            continue
        events.append(
            {
                "unix_s": float(row["unix_s"]),
                "type": "satcom",
                "epoch_id": row["epoch_id"],
                "bto_us": float(row["bto_us"]) if ("bto" in cruise_flags and row["bto_us"] is not None) else None,
                "bto_sd_us": float(row["bto_sd_us"]) if row["bto_sd_us"] is not None else 29.0,
                "bfo_hz": float(row["bfo_hz"]) if ("bfo" in cruise_flags and row["bfo_hz"] is not None) else None,
                "bfo_sd_hz": float(row["bfo_sd_hz"]) if row["bfo_sd_hz"] is not None else 7.0,
                "satellite_afc_hz": float(row["satellite_afc_hz"]),
                "x_km": float(row["x_km"]),
                "y_km": float(row["y_km"]),
                "z_km": float(row["z_km"]),
                "vx_km_s": float(row["vx_km_s"]),
                "vy_km_s": float(row["vy_km_s"]),
                "vz_km_s": float(row["vz_km_s"]),
            }
        )
    events.sort(key=lambda e: e["unix_s"])

    modes = [
        (0, "true_heading"),
        (1, "magnetic_heading"),
        (2, "true_track"),
        (3, "magnetic_track"),
        (4, "waypoint_lnav"),
    ]
    rng = np.random.default_rng(cfg.seed)
    results = []
    for code, name in modes:
        sub_rng = np.random.default_rng(int(rng.integers(1, 2**31 - 1)))
        res = _run_single_mode_smc(
            code, name, events, t_init, init_lat, init_lon, init_pos_sd_nm, init_trk_deg, 1.5,
            cfg, atm, decl, fuel_model, sub_rng, is_mh370=True,
        )
        if math.isfinite(res["log_evidence"]):
            results.append(res)

    if not results:
        raise RuntimeError("All cruise filter strata collapsed; check prior and observation settings.")

    # Combine modes with equal prior P(a | H) = 1 / M
    mode_log_z = np.array([r["log_evidence"] for r in results], dtype=np.float64)
    total_log_z = bayes.log_mean_exp(mode_log_z)
    mode_post = bayes.normalize_log_weights(mode_log_z)

    combined_lw = np.concatenate([r["log_weights"] + r["log_evidence"] - math.log(len(results)) for r in results])
    stratum = np.concatenate([np.full(len(r["lat_deg"]), r["mode_name"], dtype=object) for r in results])
    meta: dict[str, float | str] = {f"P_{r['mode_name']}": float(p) for r, p in zip(results, mode_post, strict=True)}
    for r in results:
        meta[f"lnZ_{r['mode_name']}"] = float(r["log_evidence"])

    return bayes.AirborneSamples(
        unix_s=np.concatenate([r["unix_s"] for r in results]),
        lat_deg=np.concatenate([r["lat_deg"] for r in results]),
        lon_deg=np.concatenate([r["lon_deg"] for r in results]),
        altitude_ft=np.concatenate([r["altitude_ft"] for r in results]),
        mach=np.concatenate([r["mach"] for r in results]),
        control_angle_deg=np.concatenate([r["control_angle_deg"] for r in results]),
        true_heading_deg=np.concatenate([r["true_heading_deg"] for r in results]),
        true_track_deg=np.concatenate([r["true_track_deg"] for r in results]),
        fuel_left_kg=np.concatenate([r["fuel_left_kg"] for r in results]),
        fuel_right_kg=np.concatenate([r["fuel_right_kg"] for r in results]),
        kappa_fuel=np.concatenate([r["kappa_fuel"] for r in results]),
        flow_ratio=np.concatenate([r["flow_ratio"] for r in results]),
        bfo_bias_mean_hz=np.concatenate([r["bfo_bias_mean_hz"] for r in results]),
        bfo_bias_var_hz2=np.concatenate([r["bfo_bias_var_hz2"] for r in results]),
        log_weights=combined_lw,
        log_evidence=total_log_z,
        stratum=stratum,
        metadata=meta,
    )


def validate_mh371_blind(n_particles_per_mode: int = 2048, seed: int = 371) -> dict[str, float]:
    """Run the cruise SMC filter blind on MH371 BTOs and score posterior recovery against held-out ACARS positions."""
    cfg = CruiseFilterConfig(
        n_particles_per_mode=n_particles_per_mode,
        use_bfo=False,
        use_radar=False,
        use_fuel=False,
        atmosphere_source="era5",
        seed=seed,
    )
    atm = atmosphere.AtmosphereField(data.load_atmosphere_dataset("era5"))
    decl = earth.DeclinationField()
    fuel_model = aircraft.B777FuelModel(data.load_b777_fuel_tables())

    sat_df = data.load_mh371_satcom()
    acars_df = data.load_mh371_acars()
    # Prior at 2014-03-07T01:58:59Z: 39.034N, 114.594E, initial track 182.9 deg
    t_init = 1394157539.0
    events = []
    for row in sat_df.iter_rows(named=True):
        if float(row["unix_s"]) <= t_init or row["bto_us"] is None:
            continue
        events.append(
            {
                "unix_s": float(row["unix_s"]),
                "type": "satcom",
                "epoch_id": row["epoch_id"],
                "bto_us": float(row["bto_us"]),
                "bto_sd_us": float(row["bto_sd_us"]),
                "bfo_hz": None,
                "bfo_sd_hz": 7.0,
                "satellite_afc_hz": 0.0,
                "x_km": float(row["x_km"]),
                "y_km": float(row["y_km"]),
                "z_km": float(row["z_km"]),
                "vx_km_s": float(row["vx_km_s"]),
                "vy_km_s": float(row["vy_km_s"]),
                "vz_km_s": float(row["vz_km_s"]),
            }
        )
    events.sort(key=lambda e: e["unix_s"])

    rng = np.random.default_rng(seed)
    res_list = []
    for code, name in [(0, "true_heading"), (2, "true_track")]:
        res = _run_single_mode_smc(
            code, name, events, t_init, 39.034, 114.594, 1.0, 182.9, 3.0,
            cfg, atm, decl, fuel_model, np.random.default_rng(int(rng.integers(1, 2**31 - 1))), is_mh370=False,
        )
        res_list.append(res)

    t_final = events[-1]["unix_s"]
    ac_t = acars_df["unix_s"].to_numpy()
    truth_lat = float(np.interp(t_final, ac_t, acars_df["latitude_deg"].to_numpy()))
    truth_lon = float(np.interp(t_final, ac_t, acars_df["longitude_deg"].to_numpy()))

    all_lat = np.concatenate([r["lat_deg"] for r in res_list])
    all_lon = np.concatenate([r["lon_deg"] for r in res_list])
    all_lw = np.concatenate([r["log_weights"] + r["log_evidence"] for r in res_list])
    w = bayes.normalize_log_weights(all_lw)

    # BTO alone is symmetric across the aircraft-to-subsatellite axis (0N, 64.5E), producing a bimodal
    # ring (SSW toward Kuala Lumpur vs WNW over western China). Score both exact BTO range accuracy
    # and the southern-branch (<20N) localization against held-out ACARS truth.
    ev_last = events[-1]
    bto_truth = satcom.predict_bto_us(truth_lat, truth_lon, 36000.0, ev_last["x_km"], ev_last["y_km"], ev_last["z_km"])
    bto_post = np.array([satcom.predict_bto_us(la, lo, 36000.0, ev_last["x_km"], ev_last["y_km"], ev_last["z_km"]) for la, lo in zip(all_lat, all_lon, strict=True)])
    range_rmse_km = float(np.sqrt(np.sum(w * ((bto_post - bto_truth) * 1e-6 * constants.SPEED_OF_LIGHT_KM_S / 2.0) ** 2)))

    south_mask = all_lat < 20.0
    if np.any(south_mask) and np.sum(w[south_mask]) > 0.0:
        ws = w[south_mask] / np.sum(w[south_mask])
        s_lats = all_lat[south_mask]
        s_lons = all_lon[south_mask]
        order = np.argsort(s_lats)
        cw = np.cumsum(ws[order])
        q05 = float(s_lats[order[min(len(order) - 1, int(np.searchsorted(cw, 0.05)))]])
        q50 = float(s_lats[order[min(len(order) - 1, int(np.searchsorted(cw, 0.50)))]])
        q95 = float(s_lats[order[min(len(order) - 1, int(np.searchsorted(cw, 0.95)))]])
        s_lon_med = float(np.sum(ws * s_lons))
    else:
        q05, q50, q95 = [float(x) for x in np.quantile(all_lat, [0.05, 0.50, 0.95])]
        s_lon_med = float(np.sum(w * all_lon))

    return {
        "final_unix_s": t_final,
        "truth_lat_deg": truth_lat,
        "truth_lon_deg": truth_lon,
        "southern_branch_mass": float(np.sum(w[south_mask])),
        "southern_branch_median_lat_deg": q50,
        "southern_branch_mean_lon_deg": s_lon_med,
        "southern_lat_90pct_interval_deg": [q05, q95],
        "truth_in_southern_90pct_interval": float(q05 <= truth_lat <= q95),
        "bto_range_rmse_km": range_rmse_km,
        "ess": bayes.effective_sample_size(all_lw),
    }
