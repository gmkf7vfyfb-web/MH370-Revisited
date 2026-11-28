"""Command-line interface for MH370 Bayesian localization analyses, synthesis, and forward simulations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from mh370.analyses.debris_drift import validate_gdp_drifters
from mh370.analyses.flight_satcom import CruiseFilterConfig, run_mh370_cruise_filter, validate_mh371_blind
from mh370.analyses.terminal_descent import DescentConfig, propagate_to_surface_impact
from mh370.simulations.antenna_gain import simulate_received_power_profile
from mh370.simulations.gnss_occultation import simulate_gnss_ray_proximity
from mh370.simulations.hydroacoustics import simulate_seafloor_impact_radiation, simulate_station_arrivals_and_snr
from mh370.simulations.seafloor_settling import simulate_wreckage_settling
from mh370.simulations.surface_search import simulate_surface_search_exposure
from mh370.synthesis import SynthesisConfig, compose_posterior, render_synthesis_figures


def cmd_validate(args: argparse.Namespace) -> None:
    mh371 = validate_mh371_blind(n_particles_per_mode=args.particles)
    gdp = validate_gdp_drifters(horizon_days=10.0)
    print(json.dumps({"mh371_blind_control": mh371, "gdp_drifter_control": gdp}, indent=2))


def cmd_synthesize(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    airborne = run_mh370_cruise_filter(CruiseFilterConfig(n_particles_per_mode=args.particles))
    impacts = propagate_to_surface_impact(
        airborne,
        DescentConfig(n_impact_samples=args.impact_samples, data_treatment_0019=args.treatment_0019),
    )
    report = compose_posterior(
        impacts,
        SynthesisConfig(
            include_sonar_search=not args.no_sonar,
            include_debris_drift=not args.no_drift,
            include_satellite_imagery=args.include_imagery,
            imagery_arm=args.imagery_arm,
        ),
    )
    figs = render_synthesis_figures(report, out_dir)

    summary = {
        "airborne_0011_ess": airborne.ess,
        "airborne_0011_log_evidence": airborne.log_evidence,
        "airborne_mode_posteriors": airborne.metadata,
        "treatment_0019": args.treatment_0019,
        "total_log_evidence": report.total_log_evidence,
        "incremental_log_evidence": report.incremental_log_evidence,
        "leave_one_out_kl_nats": report.leave_one_out_kl_nats,
        "shapley_arc_bits": report.shapley_bits,
        "ess_progression": report.ess_progression,
        "split_half_overlap": report.split_half_overlap,
        "tension_drift_vs_sonar": report.tension_drift_vs_sonar,
        "unfound_explanations": report.unfound_explanations,
        "dive_odds": report.dive_odds,
        "median_lat_deg": report.median_lat_deg,
        "lat_90pct_interval_deg": list(report.lat_90pct_interval_deg),
        "hpd_areas_km2": {str(k): v for k, v in report.hpd_areas_km2.items()},
        "top_10_candidate_search_cells": report.ranked_search_cells[:10],
        "figures": [str(p) for p in figs],
    }
    summary_path = out_dir / "synthesis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def cmd_simulate(args: argparse.Namespace) -> None:
    if args.study == "hydroacoustics":
        substrates = simulate_seafloor_impact_radiation(
            kinetic_energy_gj=args.energy_gj, lat_deg=args.lat, lon_deg=args.lon
        )
        stations = simulate_station_arrivals_and_snr(
            lat_deg=args.lat, lon_deg=args.lon, kinetic_energy_gj=args.energy_gj
        )
        print(json.dumps({"seafloor_substrates": substrates, "station_predictions": stations}, indent=2))
    elif args.study == "settling":
        res = simulate_wreckage_settling(lat_deg=args.lat, lon_deg=args.lon, speed_mps=args.speed_mps)
        print(
            json.dumps(
                {
                    "impact_lat_deg": res.impact_lat_deg,
                    "impact_lon_deg": res.impact_lon_deg,
                    "seafloor_depth_m": res.seafloor_depth_m,
                    "breakup_probs": res.breakup_probs,
                    "rms_radius_m": res.rms_radius_m,
                    "p95_radius_m": res.p95_radius_m,
                },
                indent=2,
            )
        )
    elif args.study == "antenna-gain":
        hdgs = np.linspace(0.0, 330.0, 12)
        rolls = np.zeros_like(hdgs)
        print(json.dumps(simulate_received_power_profile(hdgs, rolls, lat_deg=args.lat, lon_deg=args.lon), indent=2))
    elif args.study == "gnss":
        ts = np.linspace(1394216400.0, 1394237459.0, 60)
        lats = np.linspace(6.5, -34.5, 60)
        lons = np.linspace(96.3, 93.8, 60)
        alts = np.full(60, 35000.0)
        print(json.dumps(simulate_gnss_ray_proximity(lats, lons, alts, ts), indent=2))
    elif args.study == "surface-search":
        print(json.dumps(simulate_surface_search_exposure(lat_deg=args.lat, lon_deg=args.lon), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="mh370", description="MH370 localization, synthesis, and physical simulations.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Run blind ground-truth controls (MH371 ACARS & NOAA GDP drifters)")
    p_val.add_argument("--particles", type=int, default=2048)
    p_val.set_defaults(func=cmd_validate)

    p_syn = sub.add_parser("synthesize", help="Run airborne filter, terminal descent, and Bayesian multi-evidence synthesis")
    p_syn.add_argument("--particles", type=int, default=3072)
    p_syn.add_argument("--impact-samples", type=int, default=6144)
    p_syn.add_argument("--treatment-0019", choices=["none", "bto_only", "bto_bfo1", "bto_both_bfo"], default="bto_bfo1")
    p_syn.add_argument("--no-sonar", action="store_true")
    p_syn.add_argument("--no-drift", action="store_true")
    p_syn.add_argument("--include-imagery", action="store_true")
    p_syn.add_argument("--imagery-arm", choices=["rating5", "rating45", "cosmo_f1_f3"], default="rating5")
    p_syn.add_argument("--out-dir", default="outputs/default")
    p_syn.set_defaults(func=cmd_synthesize)

    p_sim = sub.add_parser("simulate", help="Run forward/counterfactual physical simulations")
    p_sim.add_argument("study", choices=["hydroacoustics", "settling", "antenna-gain", "gnss", "surface-search"])
    p_sim.add_argument("--lat", type=float, default=-34.5)
    p_sim.add_argument("--lon", type=float, default=93.5)
    p_sim.add_argument("--energy-gj", type=float, default=10.0)
    p_sim.add_argument("--speed-mps", type=float, default=140.0)
    p_sim.set_defaults(func=cmd_simulate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
