"""Position bias permutation testing for Inspect AI evaluations."""

from .bias_scorer import position_bias_score
from .diagnose_band import classify_band, diagnose_band
from .permute_solver import permute_choices
from .report import generate_bias_report
from .shape_diagnostics import classify, diagnose_cell, diagnose_matrix

__all__ = [
    "permute_choices",
    "position_bias_score",
    "generate_bias_report",
    "classify",
    "diagnose_cell",
    "diagnose_matrix",
    "diagnose_band",
    "classify_band",
]
