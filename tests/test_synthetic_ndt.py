"""Tests for synthetic NDT dataset determinism and panel-disjoint anti-leakage gate."""

from __future__ import annotations

import pytest

from aero_ndt_eval.synthetic_ndt import (
    SamplePatch,
    build_disjoint_dataset,
    dataset_fingerprint,
    verify_disjoint_panels,
)


def test_dataset_is_deterministic_and_disjoint() -> None:
    d1 = build_disjoint_dataset(seed=42, n_train_nominal=24, n_cal_nominal=20, n_cal_per_defect=8, n_test_nominal=20, n_test_per_defect=8)
    d2 = build_disjoint_dataset(seed=42, n_train_nominal=24, n_cal_nominal=20, n_cal_per_defect=8, n_test_nominal=20, n_test_per_defect=8)
    assert dataset_fingerprint(d1) == dataset_fingerprint(d2)
    assert len(d1["train"]) == 24
    assert all(not s.is_defect for s in d1["train"])


def test_panel_leakage_is_rejected() -> None:
    p = SamplePatch(
        sample_id="s1",
        panel_id="SHARED-P001",
        split="train",
        label="nominal",
        is_defect=False,
        perturbation="none",
        severity=0.0,
        pixels=((0.5, 0.5), (0.5, 0.5)),
    )
    with pytest.raises(ValueError, match="Panel leakage"):
        verify_disjoint_panels({"train": [p], "cal": [p]})
