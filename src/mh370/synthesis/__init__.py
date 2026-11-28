"""Bayesian multi-evidence synthesis, diagnostics, and candidate search-area ranking."""

from mh370.synthesis.compose import SynthesisConfig, SynthesisReport, compose_posterior
from mh370.synthesis.figures import render_synthesis_figures

__all__ = ["SynthesisConfig", "SynthesisReport", "compose_posterior", "render_synthesis_figures"]
