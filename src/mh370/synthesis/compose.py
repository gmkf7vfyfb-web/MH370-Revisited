"""Compose selectable evidential modules over shared `ImpactSamples` and compute search recommendations."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.special import logsumexp

from mh370 import data
from mh370.analyses.debris_drift import DebrisDriftConfig, evaluate_debris_drift_log_likelihood
from mh370.analyses.satellite_imagery import ImageryConfig, evaluate_satellite_imagery_log_likelihood
from mh370.analyses.sonar_search import SonarSearchConfig, SonarCoverageSet, evaluate_sonar_search_log_likelihood
from mh370.lib import bayes


@dataclass(frozen=True)
class SynthesisConfig:
    include_sonar_search: bool = True
    include_debris_drift: bool = True
    include_satellite_imagery: bool = False  # Conditional hypothesis (reported separately, off in unconditional base)
    imagery_arm: str = "rating5"
    sonar_cfg: SonarSearchConfig = field(default_factory=SonarSearchConfig)
    drift_cfg: DebrisDriftConfig = field(default_factory=DebrisDriftConfig)


@dataclass
class SynthesisReport:
    impacts: bayes.ImpactSamples
    posterior_log_weights: np.ndarray
    posterior_weights: np.ndarray
    total_log_evidence: float
    incremental_log_evidence: dict[str, float]
    leave_one_out_kl_nats: dict[str, float]
    shapley_bits: dict[str, float]
    ess_progression: dict[str, float]
    split_half_overlap: float
    tension_drift_vs_sonar: dict[str, float]
    unfound_explanations: dict[str, float]
    dive_odds: dict[str, float]
    median_lat_deg: float
    lat_90pct_interval_deg: tuple[float, float]
    hpd_areas_km2: dict[float, float]
    ranked_search_cells: list[dict[str, float]]
    factor_log_likelihoods: dict[str, np.ndarray]


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, qs: list[float]) -> list[float]:
    order = np.argsort(values)
    v_s = values[order]
    c_w = np.cumsum(weights[order])
    c_w = c_w / c_w[-1]
    return [float(v_s[min(len(v_s) - 1, int(np.searchsorted(c_w, q)))]) for q in qs]


def compose_posterior(
    impacts: bayes.ImpactSamples,
    cfg: SynthesisConfig | None = None,
) -> SynthesisReport:
    """Combine selected evidential analyses over `impacts`, jointly marginalizing shared ocean-forcing regimes."""
    cfg = cfg or SynthesisConfig()
    prior_lw = impacts.prior_log_weights.copy()
    prior_w = bayes.normalize_log_weights(prior_lw)

    factors: dict[str, np.ndarray] = {}
    ocean_factors: dict[str, dict[str, np.ndarray]] = {}

    if cfg.include_sonar_search:
        ll_sonar, _in_searched = evaluate_sonar_search_log_likelihood(impacts, cfg.sonar_cfg)
        factors["sonar_search"] = ll_sonar

    if cfg.include_debris_drift:
        drift_models = evaluate_debris_drift_log_likelihood(impacts, cfg.drift_cfg)
        ocean_factors["debris_drift"] = drift_models
        stacked_d = np.vstack(list(drift_models.values()))
        factors["debris_drift"] = logsumexp(stacked_d, axis=0) - math.log(len(drift_models))

    if cfg.include_satellite_imagery:
        img_key = f"satellite_imagery_{cfg.imagery_arm}"
        img_models = evaluate_satellite_imagery_log_likelihood(impacts, ImageryConfig(arm=cfg.imagery_arm))
        ocean_factors[img_key] = img_models
        stacked_i = np.vstack(list(img_models.values()))
        factors[img_key] = logsumexp(stacked_i, axis=0) - math.log(len(img_models))

    def _compose_subset(exclude: str | None = None) -> np.ndarray:
        lw = prior_lw.copy()
        active_ocean = [m_dict for k, m_dict in ocean_factors.items() if k != exclude]
        if active_ocean:
            model_names = list(active_ocean[0].keys())
            joint_per_m = [
                np.sum([m_dict[m_name] for m_dict in active_ocean], axis=0)
                for m_name in model_names
            ]
            lw = lw + (logsumexp(np.vstack(joint_per_m), axis=0) - math.log(len(joint_per_m)))
        for k_name, ll_arr in factors.items():
            if k_name == exclude or k_name in ocean_factors:
                continue
            lw = lw + ll_arr
        return lw

    post_lw = _compose_subset(exclude=None)

    diff_lw = np.full_like(prior_lw, -np.inf)
    finite_p = np.isfinite(prior_lw)
    diff_lw[finite_p] = post_lw[finite_p] - prior_lw[finite_p]
    total_inc_log_z = bayes.log_mean_exp(diff_lw, prior_w)
    total_log_z = impacts.base_log_evidence + total_inc_log_z
    post_w = bayes.normalize_log_weights(post_lw)

    # Incremental evidence & ESS ladder across sequential composition
    ess_prog = {"flight_and_descent": bayes.effective_sample_size(prior_lw)}
    inc_log_z: dict[str, float] = {}
    running_lw = prior_lw.copy()
    for k_name, ll_arr in factors.items():
        w_curr = bayes.normalize_log_weights(running_lw)
        inc_log_z[k_name] = bayes.log_mean_exp(ll_arr, w_curr)
        running_lw = running_lw + ll_arr
        ess_prog[f"after_{k_name}"] = bayes.effective_sample_size(running_lw)
    ess_prog["composed_posterior"] = bayes.effective_sample_size(post_lw)

    # Exact leave-one-out KL divergence `D_KL(p_full || p_-k)` accounting for shared ocean marginalization
    loo_kl: dict[str, float] = {}
    for k_name in factors:
        loo_kl[k_name] = bayes.kl_divergence_nats(post_lw, _compose_subset(exclude=k_name))

    lat_bins = np.arange(-44.0, -7.0, 1.0)
    shapley = bayes.shapley_information_bits(prior_lw, factors, impacts.lat_deg, lat_bins) if factors else {}

    tension = (
        bayes.handley_lemos_suspiciousness(prior_lw, factors["debris_drift"], factors["sonar_search"])
        if ("debris_drift" in factors and "sonar_search" in factors)
        else {}
    )

    # Three exclusive explanations for why previous confirmed sonar searches did not find the wreck
    cov_all = SonarCoverageSet(list(cfg.sonar_cfg.campaign_efficiencies.keys()))
    s_x = cov_all.is_searched(impacts.lat_deg, impacts.lon_deg)
    if impacts.arc_lat_deg is not None and impacts.arc_lon_deg is not None:
        valid_arc = np.isfinite(impacts.arc_lon_deg)
        s_arc = np.zeros(len(impacts), dtype=np.bool_)
        s_arc[valid_arc] = cov_all.is_searched(impacts.arc_lat_deg[valid_arc], impacts.arc_lon_deg[valid_arc])
    else:
        s_arc = s_x.copy()

    unfound = {
        "P_missed_inside_searched_area": float(np.sum(post_w[s_x])),
        "P_unsearched_arc_length": float(np.sum(post_w[(~s_x) & (~s_arc)])),
        "P_unsearched_arc_width": float(np.sum(post_w[(~s_x) & s_arc])),
    }

    # Outcome-defined Dive vs Non-dive posterior probability & odds (within 10 min of 00:19:29Z and KE >= 4 GJ)
    sat_df = data.load_mh370_satcom()
    t_logon = float(sat_df.filter(sat_df["epoch_id"] == "m0019a").row(0, named=True)["unix_s"])
    is_dive = ((impacts.impact_unix_s - t_logon) <= 600.0) & (impacts.kinetic_energy_gj >= 4.0)
    p_dive = float(np.sum(post_w[is_dive]))
    p_nondive = max(1e-12, 1.0 - p_dive)
    dive_odds = {"P_dive": p_dive, "P_non_dive": p_nondive, "odds_dive_to_non_dive": p_dive / p_nondive}

    q05, q50, q95 = _weighted_quantile(impacts.lat_deg, post_w, [0.05, 0.50, 0.95])
    hpd_areas, ranked_cells = bayes.highest_posterior_density_cells(impacts.lat_deg, impacts.lon_deg, post_w)

    return SynthesisReport(
        impacts=impacts,
        posterior_log_weights=post_lw,
        posterior_weights=post_w,
        total_log_evidence=total_log_z,
        incremental_log_evidence=inc_log_z,
        leave_one_out_kl_nats=loo_kl,
        shapley_bits=shapley,
        ess_progression=ess_prog,
        split_half_overlap=bayes.split_half_overlap(impacts.lat_deg, impacts.lon_deg, post_lw),
        tension_drift_vs_sonar=tension,
        unfound_explanations=unfound,
        dive_odds=dive_odds,
        median_lat_deg=q50,
        lat_90pct_interval_deg=(q05, q95),
        hpd_areas_km2=hpd_areas,
        ranked_search_cells=ranked_cells,
        factor_log_likelihoods=factors,
    )
