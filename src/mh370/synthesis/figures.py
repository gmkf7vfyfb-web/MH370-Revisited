"""Publication-grade posterior diagnostic and candidate search-area figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

from mh370 import data
from mh370.lib import bayes
from mh370.synthesis.compose import SynthesisReport


def render_synthesis_figures(report: SynthesisReport, out_dir: Path) -> list[Path]:
    """Render posterior arc-latitude PDF comparison and 2D seafloor posterior / candidate search map."""
    out_dir.mkdir(parents=True, exist_ok=True)
    impacts = report.impacts
    prior_w = bayes.normalize_log_weights(impacts.prior_log_weights)
    post_w = report.posterior_weights
    written: list[Path] = []

    # 1. Arc-latitude density progression vs Davey et al. (2016) Fig 10.3 reference curve
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=180)
    bins = np.linspace(-42.0, -18.0, 97)
    centers = 0.5 * (bins[:-1] + bins[1:])
    bw = bins[1] - bins[0]

    h_prior, _ = np.histogram(impacts.lat_deg, bins=bins, weights=prior_w, density=False)
    h_post, _ = np.histogram(impacts.lat_deg, bins=bins, weights=post_w, density=False)
    ax.plot(centers, h_prior / bw, label="Flight + Descent + 00:19 SATCOM", color="#4c72b0", lw=1.6, alpha=0.85)
    ax.plot(centers, h_post / bw, label="Composed Posterior (+ Positive Drift + Confirmed Sonar)", color="#c44e52", lw=2.1)

    davey_ref = data.load_davey2016_reference("bto_bfo")
    dens_col = "density_per_deg" if "density_per_deg" in davey_ref.columns else davey_ref.columns[1]
    ax.plot(
        davey_ref["latitude_deg"].to_numpy(),
        davey_ref[dens_col].to_numpy(),
        "--",
        color="#444444",
        lw=1.3,
        label="Davey et al. (2016) Fig. 10.3",
    )

    ax.set_xlabel("Latitude (°N)")
    ax.set_ylabel("Probability density (deg⁻¹)")
    ax.set_title("MH370 Seafloor Latitude Posterior Progression")
    ax.set_xlim(-42.0, -18.0)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    p1 = out_dir / "posterior_latitude_pdf.png"
    fig.savefig(p1)
    plt.close(fig)
    written.append(p1)

    # 2. 2D Seafloor Posterior Density & Actual Sonar Coverage Contours + Top Candidate Search Cells
    fig, ax = plt.subplots(figsize=(7.6, 6.8), dpi=180)
    lat_e = np.linspace(-41.0, -25.0, 129)
    lon_e = np.linspace(85.0, 102.0, 137)
    h2d, _, _ = np.histogram2d(impacts.lat_deg, impacts.lon_deg, bins=[lat_e, lon_e], weights=post_w)
    pcm = ax.pcolormesh(lon_e, lat_e, np.ma.masked_less_equal(h2d, 1e-6), cmap="YlOrRd", shading="auto")
    fig.colorbar(pcm, ax=ax, label="Posterior cell probability")

    for cname in ("phase2", "ocean-infinity-2018"):
        ds_cov = data.load_seabed_raster(cname)
        # Coarsen 0.01-deg raster 4x for crisp boundary contour rendering
        cov = (ds_cov["coverage_u8"].values > 0).astype(np.float32)[::4, ::4]
        la_c = ds_cov["lat"].values[::4]
        lo_c = ds_cov["lon"].values[::4]
        ds_cov.close()
        if np.any(cov > 0):
            ax.contour(lo_c, la_c, cov, levels=[0.5], colors="#1f78b4", linewidths=0.85, alpha=0.8)

    sonar_proxy = mlines.Line2D([], [], color="#1f78b4", lw=1.0, label="Confirmed 2014-2018 sonar coverage")
    handles = [sonar_proxy]

    top_cells = report.ranked_search_cells[:25]
    if top_cells:
        sc = ax.scatter(
            [c["lon_deg"] for c in top_cells],
            [c["lat_deg"] for c in top_cells],
            s=22,
            facecolors="none",
            edgecolors="#111111",
            linewidths=0.95,
            label="Top 25 HPD candidate cells",
        )
        handles.append(sc)

    ax.set_xlim(85.0, 102.0)
    ax.set_ylim(-41.0, -25.0)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("Composed Seafloor Posterior and Recommended Search Priority")
    ax.grid(True, alpha=0.25)
    ax.legend(handles=handles, loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    p2 = out_dir / "seafloor_search_posterior.png"
    fig.savefig(p2)
    plt.close(fig)
    written.append(p2)

    return written
