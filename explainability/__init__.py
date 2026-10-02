"""SHAP wrappers, computation, and aggregation for MO-SGE."""

from .aggregate_shap import aggregate_periods, compare_stage_importance, normalize_within_groups
from .compute_shap import GradientShapExplainer, ShapResult, stage_mask
from .shap_wrapper import TFTShapWrapper

__all__ = [
    "GradientShapExplainer",
    "ShapResult",
    "TFTShapWrapper",
    "aggregate_periods",
    "compare_stage_importance",
    "normalize_within_groups",
    "stage_mask",
]
