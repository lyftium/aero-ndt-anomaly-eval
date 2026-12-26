"""Tests for split-conformal finite-sample FN control and fail-closed abstention."""

from __future__ import annotations

import pytest

from aero_ndt_eval.conformal import (
    DECISION_ABSTAIN,
    DECISION_PASS,
    DECISION_REJECT,
    calibrate_split_conformal,
    decide_triage,
    wilson_ci,
)


def test_fail_closed_when_calibration_defects_too_small() -> None:
    scores = [0.1] * 25 + [2.0] * 10
    labels = [False] * 25 + [True] * 10
    th = calibrate_split_conformal(scores, labels, alpha_fn=0.05, min_cal_defects=20)
    assert th.auto_pass_enabled is False
    assert decide_triage(0.0, th) == DECISION_ABSTAIN
    assert decide_triage(5.0, th) == DECISION_REJECT


def test_fail_closed_when_distributions_are_inverted() -> None:
    # Defects score below the lowest nominal sample -> fail-closed (no auto-pass)
    scores = [1.0 + 0.05 * i for i in range(30)] + [0.5 + 0.05 * i for i in range(30)]
    labels = [False] * 30 + [True] * 30
    th = calibrate_split_conformal(scores, labels, alpha_fn=0.10, alpha_fp=0.10, min_cal_defects=20)
    assert th.auto_pass_enabled is False
    assert decide_triage(0.2, th) == DECISION_ABSTAIN


def test_well_separated_enables_auto_pass_and_non_finite_abstains() -> None:
    scores = [0.1 + 0.01 * i for i in range(40)] + [3.0 + 0.05 * i for i in range(40)]
    labels = [False] * 40 + [True] * 40
    th = calibrate_split_conformal(scores, labels, alpha_fn=0.05, alpha_fp=0.05)
    assert th.auto_pass_enabled is True
    assert decide_triage(0.05, th) == DECISION_PASS
    assert decide_triage(1.5, th) == DECISION_ABSTAIN
    assert decide_triage(4.0, th) == DECISION_REJECT
    assert decide_triage(float("nan"), th) == DECISION_ABSTAIN
    assert decide_triage(float("inf"), th) == DECISION_ABSTAIN


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci(0, 90)
    assert 0.0 <= lo <= hi <= 0.05
    with pytest.raises(ValueError):
        calibrate_split_conformal([], [])
