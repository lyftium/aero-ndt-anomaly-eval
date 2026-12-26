"""Synthetic aerospace NDT anomaly evaluation with split-conformal risk control."""

from .conformal import (
    DECISION_ABSTAIN,
    DECISION_PASS,
    DECISION_REJECT,
    ConformalThresholds,
    SplitMetrics,
    calibrate_split_conformal,
    decide_triage,
    evaluate_split,
    wilson_ci,
)
from .detector import NominalBaselineDetector
from .synthetic_ndt import (
    DEFECT_CLASSES,
    SamplePatch,
    build_disjoint_dataset,
    verify_disjoint_panels,
)

__all__ = [
    "DECISION_ABSTAIN",
    "DECISION_PASS",
    "DECISION_REJECT",
    "DEFECT_CLASSES",
    "ConformalThresholds",
    "NominalBaselineDetector",
    "SamplePatch",
    "SplitMetrics",
    "build_disjoint_dataset",
    "calibrate_split_conformal",
    "decide_triage",
    "evaluate_split",
    "verify_disjoint_panels",
    "wilson_ci",
]
