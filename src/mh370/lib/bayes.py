"""Bayesian inference primitives: shared state containers, SMC resampling, evidence, Shapley, tension, and HPD boxes."""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import math

import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2

from mh370.lib.constants import DEG_TO_RAD, MEAN_EARTH_RADIUS_M


@dataclass
class AirborneSamples:
    """Weighted particle ensemble representing aircraft state at a cruise hand-off epoch (e.g. 00:10:59 UTC)."""

    unix_s: np.ndarray
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    altitude_ft: np.ndarray
    mach: np.ndarray
    control_angle_deg: np.ndarray
    true_heading_deg: np.ndarray
    true_track_deg: np.ndarray
    fuel_left_kg: np.ndarray
    fuel_right_kg: np.ndarray
    kappa_fuel: np.ndarray
    flow_ratio: np.ndarray
    bfo_bias_mean_hz: np.ndarray
    bfo_bias_var_hz2: np.ndarray
    log_weights: np.ndarray
    log_evidence: float
    stratum: np.ndarray
    metadata: dict[str, float | str] = field(default_factory=dict)

    @property
    def weights(self) -> np.ndarray:
        return normalize_log_weights(self.log_weights)

    @property
    def ess(self) -> float:
        return effective_sample_size(self.log_weights)


@dataclass
class ImpactSamples:
    """Weighted surface-impact sample ensemble shared across all post-impact analyses and simulations."""

    impact_unix_s: np.ndarray
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    speed_mps: np.ndarray
    flight_path_angle_deg: np.ndarray
    heading_deg: np.ndarray
    mass_kg: np.ndarray
    kinetic_energy_gj: np.ndarray
    descent_family: np.ndarray
    route_stratum: np.ndarray
    prior_log_weights: np.ndarray
    base_log_evidence: float
    arc_lat_deg: np.ndarray | None = None
    arc_lon_deg: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.lat_deg.shape[0])


def normalize_log_weights(log_w: np.ndarray) -> np.ndarray:
    lw = np.asarray(log_w, dtype=np.float64)
    finite = np.isfinite(lw)
    if not np.any(finite):
        raise ValueError("All particle log-weights are -inf or NaN.")
    lse = float(logsumexp(lw[finite]))
    out = np.zeros_like(lw)
    out[finite] = np.exp(lw[finite] - lse)
    return out


def log_mean_exp(log_values: np.ndarray, prior_weights: np.ndarray | None = None) -> float:
    lv = np.asarray(log_values, dtype=np.float64)
    if prior_weights is None:
        finite = np.isfinite(lv)
        if not np.any(finite):
            return -math.inf
        return float(logsumexp(lv[finite]) - math.log(lv.size))
    w = np.asarray(prior_weights, dtype=np.float64)
    mask = np.isfinite(lv) & (w > 0.0)
    if not np.any(mask):
        return -math.inf
    return float(logsumexp(lv[mask] + np.log(w[mask])) - math.log(np.sum(w)))


def effective_sample_size(log_w: np.ndarray) -> float:
    """Kish effective sample size `1 / sum(w_i^2)` from unnormalized log-weights."""
    w = normalize_log_weights(log_w)
    denom = float(np.sum(w * w))
    return 1.0 / denom if denom > 0.0 else 0.0


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Low-variance O(N) systematic resampling indices."""
    n = weights.shape[0]
    positions = (rng.random() + np.arange(n, dtype=np.float64)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def kl_divergence_nats(log_w_posterior: np.ndarray, log_w_prior: np.ndarray) -> float:
    """Exact discrete KL divergence `D_KL(p || pi) = sum_i p_i ln(p_i / pi_i)` in nats."""
    p = normalize_log_weights(log_w_posterior)
    pi = normalize_log_weights(log_w_prior)
    mask = (p > 0.0) & (pi > 0.0)
    return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(pi[mask]))))


def handley_lemos_suspiciousness(
    prior_log_weights: np.ndarray,
    log_lik_a: np.ndarray,
    log_lik_b: np.ndarray,
    effective_dim: float = 2.0,
) -> dict[str, float]:
    """Handley & Lemos (2019) Bayesian tension statistics (`ln R`, KL terms, `ln S`, and chi-squared `p`-value)."""
    pi = normalize_log_weights(prior_log_weights)
    ln_za = log_mean_exp(log_lik_a, pi)
    ln_zb = log_mean_exp(log_lik_b, pi)
    ln_zab = log_mean_exp(log_lik_a + log_lik_b, pi)
    ln_r = ln_zab - ln_za - ln_zb

    d_a = kl_divergence_nats(prior_log_weights + log_lik_a, prior_log_weights)
    d_b = kl_divergence_nats(prior_log_weights + log_lik_b, prior_log_weights)
    d_ab = kl_divergence_nats(prior_log_weights + log_lik_a + log_lik_b, prior_log_weights)
    ln_s = ln_r - (d_a + d_b - d_ab)
    stat = max(0.0, effective_dim - 2.0 * ln_s)
    p_val = float(chi2.sf(stat, df=effective_dim))
    return {"ln_R": ln_r, "D_A": d_a, "D_B": d_b, "D_AB": d_ab, "ln_S": ln_s, "p_value": p_val}


def shapley_information_bits(
    prior_log_weights: np.ndarray,
    factor_log_likelihoods: dict[str, np.ndarray],
    lat_deg: np.ndarray,
    lat_bins: np.ndarray,
) -> dict[str, float]:
    """Exact Shapley share of arc-latitude information (in bits) across evidence modules."""
    names = list(factor_log_likelihoods.keys())
    k_tot = len(names)
    n_bins = len(lat_bins) - 1
    bin_idx = np.clip(np.digitize(lat_deg, lat_bins) - 1, 0, n_bins - 1)

    info_cache: dict[frozenset[str], float] = {}
    for r in range(k_tot + 1):
        for subset in itertools.combinations(names, r):
            fs = frozenset(subset)
            lw = prior_log_weights.copy()
            for nm in subset:
                lw = lw + factor_log_likelihoods[nm]
            w = normalize_log_weights(lw)
            hist = np.bincount(bin_idx, weights=w, minlength=n_bins).astype(np.float64)
            pos = hist > 0.0
            h_bits = -float(np.sum(hist[pos] * np.log2(hist[pos])))
            info_cache[fs] = math.log2(n_bins) - h_bits

    shares: dict[str, float] = {}
    fact_k = math.factorial(k_tot)
    for name in names:
        others = [n for n in names if n != name]
        acc = 0.0
        for r in range(len(others) + 1):
            weight = (math.factorial(r) * math.factorial(k_tot - r - 1)) / fact_k
            for subset in itertools.combinations(others, r):
                fs = frozenset(subset)
                acc += weight * (info_cache[fs | {name}] - info_cache[fs])
        shares[name] = acc
    return shares


def split_half_overlap(lat_deg: np.ndarray, lon_deg: np.ndarray, log_weights: np.ndarray, step_deg: float = 0.5) -> float:
    """Bhattacharyya / histogram overlap `sum_c min(p1_c, p2_c)` between even and odd sample halves."""
    idx_a = np.arange(0, len(lat_deg), 2)
    idx_b = np.arange(1, len(lat_deg), 2)
    if len(idx_a) == 0 or len(idx_b) == 0:
        return 0.0
    lat_edges = np.arange(math.floor(float(np.min(lat_deg))), math.ceil(float(np.max(lat_deg))) + step_deg, step_deg)
    lon_edges = np.arange(math.floor(float(np.min(lon_deg))), math.ceil(float(np.max(lon_deg))) + step_deg, step_deg)
    wa = normalize_log_weights(log_weights[idx_a])
    wb = normalize_log_weights(log_weights[idx_b])
    ha, _, _ = np.histogram2d(lat_deg[idx_a], lon_deg[idx_a], bins=[lat_edges, lon_edges], weights=wa)
    hb, _, _ = np.histogram2d(lat_deg[idx_b], lon_deg[idx_b], bins=[lat_edges, lon_edges], weights=wb)
    return float(np.sum(np.minimum(ha, hb)))


def highest_posterior_density_cells(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    weights: np.ndarray,
    levels: tuple[float, ...] = (0.50, 0.90, 0.95),
    cell_deg: float = 0.1,
) -> tuple[dict[float, float], list[dict[str, float]]]:
    """Compute geodesic-area-weighted HPD region areas (km^2) and ranked contiguous search cells."""
    w = weights / np.sum(weights)
    lat_min = math.floor(float(np.min(lat_deg)) / cell_deg) * cell_deg
    lat_max = math.ceil(float(np.max(lat_deg)) / cell_deg) * cell_deg
    lon_min = math.floor(float(np.min(lon_deg)) / cell_deg) * cell_deg
    lon_max = math.ceil(float(np.max(lon_deg)) / cell_deg) * cell_deg

    lat_edges = np.arange(lat_min, lat_max + 0.5 * cell_deg, cell_deg)
    lon_edges = np.arange(lon_min, lon_max + 0.5 * cell_deg, cell_deg)
    mass, _, _ = np.histogram2d(lat_deg, lon_deg, bins=[lat_edges, lon_edges], weights=w)

    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    # Exact spherical zone area per cell: R^2 * dlon_rad * (sin(lat_hi) - sin(lat_lo))
    dlon_rad = cell_deg * DEG_TO_RAD
    row_area_km2 = (MEAN_EARTH_RADIUS_M * 1e-3) ** 2 * dlon_rad * (
        np.sin(lat_edges[1:] * DEG_TO_RAD) - np.sin(lat_edges[:-1] * DEG_TO_RAD)
    )
    cell_area_km2 = np.broadcast_to(row_area_km2[:, None], mass.shape)
    density = np.where(cell_area_km2 > 0.0, mass / cell_area_km2, 0.0)

    nz = np.flatnonzero(mass.ravel() > 0.0)
    order = nz[np.argsort(density.ravel()[nz])[::-1]]
    cum_mass = np.cumsum(mass.ravel()[order])
    cum_area = np.cumsum(cell_area_km2.ravel()[order])

    hpd_areas: dict[float, float] = {}
    for lvl in levels:
        pos = int(np.searchsorted(cum_mass, lvl))
        pos = min(pos, len(cum_area) - 1)
        hpd_areas[lvl] = float(cum_area[pos])

    ranked_cells: list[dict[str, float]] = []
    ncols = mass.shape[1]
    for rank_i, flat_idx in enumerate(order[:100]):
        ri, ci = divmod(int(flat_idx), ncols)
        ranked_cells.append(
            {
                "rank": float(rank_i + 1),
                "lat_deg": float(lat_centers[ri]),
                "lon_deg": float(lon_centers[ci]),
                "probability": float(mass[ri, ci]),
                "area_km2": float(cell_area_km2[ri, ci]),
                "density_per_1000km2": float(density[ri, ci] * 1000.0),
                "cumulative_probability": float(cum_mass[rank_i]),
                "cumulative_area_km2": float(cum_area[rank_i]),
            }
        )
    return hpd_areas, ranked_cells
