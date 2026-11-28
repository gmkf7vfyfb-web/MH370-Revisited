"""Probabilistic seabed search non-detection likelihood across confirmed 2014-2018 sonar campaigns."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numba as nb
import numpy as np

from mh370 import data
from mh370.lib import bayes


@dataclass(frozen=True)
class SonarSearchConfig:
    """Detection efficiency `q_k` per confirmed sonar campaign and unfindable terrain/shadow prior `rho`.

    Unverified 2025 AIS vessel-track proxies (`ocean-infinity-2025`) are excluded by default and
    must be opted into explicitly for sensitivity runs.
    """

    campaign_efficiencies: dict[str, float] = field(
        default_factory=lambda: {
            "bluefin-2014": 0.85,
            "phase2-go-phoenix": 0.90,
            "phase2-deep-tow": 0.90,
            "phase2-dhj": 0.88,
            "phase2-auv": 0.96,
            "ocean-infinity-2018": 0.95,
        }
    )
    unfindable_fraction_rho: float = 0.04


@nb.njit(cache=True, fastmath=False)
def _lookup_raster_coverage(
    lat_deg: float,
    lon_deg: float,
    south_edge: float,
    west_edge: float,
    step_deg: float,
    cov_u8: np.ndarray,
) -> float:
    nrows, ncols = cov_u8.shape
    r = int(math.floor((lat_deg - south_edge) / step_deg))
    c = int(math.floor((lon_deg - west_edge) / step_deg))
    if r < 0 or r >= nrows or c < 0 or c >= ncols:
        return 0.0
    return float(cov_u8[r, c]) * (1.0 / 255.0)


@nb.njit(cache=True, parallel=True, fastmath=False)
def _eval_campaigns_batch(
    lats: np.ndarray,
    lons: np.ndarray,
    souths: np.ndarray,
    wests: np.ndarray,
    steps: np.ndarray,
    q_vals: np.ndarray,
    grids: tuple,
    rho: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = lats.shape[0]
    log_lik = np.empty(n, dtype=np.float64)
    any_searched = np.zeros(n, dtype=np.bool_)
    n_k = q_vals.shape[0]
    for i in nb.prange(n):
        la = lats[i]
        lo = lons[i]
        surv = 1.0
        hit = False
        for k in range(n_k):
            cov = _lookup_raster_coverage(la, lo, souths[k], wests[k], steps[k], grids[k])
            if cov > 0.0:
                hit = True
                surv *= 1.0 - q_vals[k] * cov
        any_searched[i] = hit
        p_no_find = rho + (1.0 - rho) * surv if hit else 1.0
        log_lik[i] = math.log(max(p_no_find, 1e-12))
    return log_lik, any_searched


class SonarCoverageSet:
    """Loaded collection of standardized NetCDF seabed sonar coverage rasters."""

    def __init__(self, campaign_names: list[str]) -> None:
        self.names = list(campaign_names)
        souths, wests, steps, grids = [], [], [], []
        for name in self.names:
            ds = data.load_seabed_raster(name)
            souths.append(float(ds.attrs["south_edge_deg"]))
            wests.append(float(ds.attrs["west_edge_deg"]))
            steps.append(float(ds.attrs["step_deg"]))
            # Read raw uint8 without CF scaling if xarray scaled it, or convert [0,1] float back to uint8
            vals = ds["coverage_u8"].values
            if vals.dtype == np.uint8:
                grids.append(np.ascontiguousarray(vals))
            else:
                grids.append(np.ascontiguousarray(np.rint(np.clip(vals, 0.0, 1.0) * 255.0).astype(np.uint8)))
            ds.close()
        self.souths = np.asarray(souths, dtype=np.float64)
        self.wests = np.asarray(wests, dtype=np.float64)
        self.steps = np.asarray(steps, dtype=np.float64)
        self.grids = tuple(grids)

    def is_searched(self, lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
        q_ones = np.ones(len(self.names), dtype=np.float64)
        _ll, searched = _eval_campaigns_batch(
            np.asarray(lat_deg, dtype=np.float64),
            np.asarray(lon_deg, dtype=np.float64),
            self.souths,
            self.wests,
            self.steps,
            q_ones,
            self.grids,
            0.05,
        )
        return searched


def evaluate_sonar_search_log_likelihood(
    impacts: bayes.ImpactSamples,
    cfg: SonarSearchConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(log_likelihood_no_find, in_searched_footprint)` for each sample in `impacts`."""
    cfg = cfg or SonarSearchConfig()
    names = list(cfg.campaign_efficiencies.keys())
    q_vals = np.array([cfg.campaign_efficiencies[k] for k in names], dtype=np.float64)
    cov_set = SonarCoverageSet(names)
    return _eval_campaigns_batch(
        impacts.lat_deg,
        impacts.lon_deg,
        cov_set.souths,
        cov_set.wests,
        cov_set.steps,
        q_vals,
        cov_set.grids,
        cfg.unfindable_fraction_rho,
    )
