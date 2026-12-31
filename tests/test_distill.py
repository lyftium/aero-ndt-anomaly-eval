"""Reduced-budget tests for edge distillation, int8 quantization and fail-closed triage."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import pytest

from aero_ndt_eval import distill
from aero_ndt_eval.conformal import (
    DECISION_ABSTAIN,
    DECISION_PASS,
    DECISION_REJECT,
    calibrate_split_conformal,
)
from aero_ndt_eval.distill import (
    MODEL_ORDER,
    DistillConfig,
    QTensor,
    calibration_scale,
    dequantize_int8,
    fake_quantize,
    quantize_int8,
    recalibrate,
    train_and_evaluate,
    triage_score,
)


@pytest.fixture(scope="module")
def tiny_config() -> DistillConfig:
    return DistillConfig(
        teacher_epochs=1,
        student_epochs=1,
        qat_epochs=1,
        teacher_hidden=3,
        student_hidden=2,
        train_per_defect=1,
        train_nominal=3,
        n_train_nominal=6,
        n_cal_nominal=10,
        n_cal_per_defect=7,
        n_test_nominal=2,
        n_test_per_defect=1,
        latency_samples=1,
        latency_repeats=1,
    )


@pytest.fixture(scope="module")
def tiny_run(tiny_config: DistillConfig) -> distill.DistillationRun:
    return train_and_evaluate(tiny_config)


def _without_timings(payload):
    data = json.loads(json.dumps(payload, allow_nan=False))
    data.pop("runtime_ms", None)
    for model in data["models"].values():
        model.pop("latency", None)
        model.pop("training_time_s", None)
    return data


def test_deterministic_except_for_timings(tiny_config, tiny_run) -> None:
    again = train_and_evaluate(tiny_config)
    assert _without_timings(again.payload) == _without_timings(tiny_run.payload)


def test_quantization_round_trip_is_bounded() -> None:
    values = [-2.0, -0.7, -0.01, 0.0, 0.03, 0.5, 1.4, 3.0]
    q = quantize_int8(values)
    restored = dequantize_int8(q)
    assert all(isinstance(v, int) and -127 <= v <= 127 for v in q.values)
    for original, decoded in zip(values, restored):
        limit = 127 * q.scale
        clipped_excess = max(0.0, abs(original) - limit)
        assert abs(original - decoded) <= q.scale / 2.0 + clipped_excess + 1e-12

    zero = quantize_int8([0.0, 0.0])
    assert dequantize_int8(zero) == [0.0, 0.0]

    saturated = quantize_int8([-1000.0, 1000.0], scale=1.0)
    assert saturated.values == (-127, 127)
    fake, mask = fake_quantize([-1000.0, 0.4, 1000.0], scale=1.0)
    assert fake == [-127.0, 0.0, 127.0]
    assert mask == [0.0, 1.0, 0.0]

    with pytest.raises(ValueError):
        quantize_int8([float("nan")])
    with pytest.raises(ValueError):
        QTensor((128,), 1.0)


def test_percentile_calibration() -> None:
    values = [float(i) for i in range(1, 100)] + [1000.0]
    full = calibration_scale(values, method="minmax")
    clipped = calibration_scale(values, method="percentile", percentile=99.0)
    assert 0.0 < clipped < full
    assert full == pytest.approx(1000.0 / 127.0, rel=1e-6)


@pytest.mark.parametrize("index", [0, 1])
def test_ptq_and_qat_produce_int8_weights(tiny_run, index: int) -> None:
    name = ("student_ptq", "student_qat")[index]
    model = (tiny_run.ptq, tiny_run.qat)[index]
    weights = [q for row in model.w1 for q in row] + list(model.w2)
    assert weights
    assert all(type(q) is int and -127 <= q <= 127 for q in weights)
    assert len(model.w1) == 2 and all(len(row) == 64 for row in model.w1)
    report = tiny_run.payload["models"]
    assert report[name]["size_bytes"] < report["student_fp32"]["size_bytes"]
    assert report["student_qat"]["loss_history"]


def test_each_model_is_recalibrated(tiny_run) -> None:
    payload = tiny_run.payload
    labels = [s["defect"] for s in payload["samples"]["cal"]]
    for name in MODEL_ORDER:
        expected = calibrate_split_conformal(
            payload["models"][name]["scores"]["cal"], labels,
            alpha_fn=payload["config"]["alpha_fn"],
            alpha_fp=payload["config"]["alpha_fp"],
        )
        assert tiny_run.thresholds[name] == expected
        assert payload["models"][name]["conformal"] == expected.to_dict()


@pytest.mark.parametrize("name", MODEL_ORDER)
def test_fail_closed_for_non_finite_scores_and_patches(tiny_run, name: str) -> None:
    enabled = calibrate_split_conformal(
        [0.1 + 0.01 * i for i in range(40)] + [3.0 + 0.05 * i for i in range(40)],
        [False] * 40 + [True] * 40,
    )
    assert enabled.auto_pass_enabled
    assert triage_score(0.0, enabled) == DECISION_PASS
    assert triage_score(5.0, enabled) == DECISION_REJECT

    for bad in (float("nan"), float("inf"), float("-inf"), None, "0", True):
        assert triage_score(bad, enabled) != DECISION_PASS
        assert triage_score(bad, enabled) == DECISION_ABSTAIN
        assert triage_score(bad, tiny_run.thresholds[name]) == DECISION_ABSTAIN

    model = tiny_run.models[name]
    patch = [[0.65] * 32 for _ in range(32)]
    for bad_pixel in (float("nan"), float("inf"), float("-inf")):
        corrupted = [list(row) for row in patch]
        corrupted[5][7] = bad_pixel
        score = model.score_pixels(corrupted)
        assert math.isnan(score)
        assert triage_score(score, enabled) == DECISION_ABSTAIN

    malformed = model.score_pixels([[0.65] * 3])
    assert triage_score(malformed, enabled) == DECISION_ABSTAIN


def test_fail_closed_calibration_and_evaluation() -> None:
    labels = [False] * 40 + [True] * 40
    scores = [0.1] * 40 + [3.0] * 40
    scores[0] = float("nan")
    thresholds, status = recalibrate(scores, labels)
    assert status == "non_finite_calibration_scores"
    assert not thresholds.auto_pass_enabled
    for value in (-100.0, 0.0, 100.0, float("nan")):
        assert triage_score(value, thresholds) == DECISION_ABSTAIN

    small, _ = recalibrate([0.1, 0.2] * 5 + [3.0], [False, False] * 5 + [True])
    assert not small.auto_pass_enabled
    assert triage_score(-1.0, small) == DECISION_ABSTAIN

    enabled, _ = recalibrate(
        [0.1 + 0.01 * i for i in range(40)] + [3.0 + 0.05 * i for i in range(40)],
        labels,
    )
    metrics = distill._evaluate(
        "test_id", [float("nan"), None, float("inf"), 0.0],
        [True, True, False, False], enabled,
    )
    assert metrics["n_abstain"] == 3
    assert metrics["false_negatives"] == 0
    assert metrics["non_finite_scores"] == 3


def test_export_schema_and_panel_separation(tiny_run) -> None:
    payload = json.loads(json.dumps(tiny_run.payload, allow_nan=False))
    assert payload["schema_version"] == "aero-ndt-distill.v1"
    assert payload["data_status"] == "measured"
    assert payload["synthetic_only"] is True
    splits = [
        "test_id", "test_ood_blur", "test_ood_illumination",
        "test_ood_rotation", "test_ood_combined",
    ]
    assert payload["model_order"] == list(MODEL_ORDER)
    assert set(payload["models"]) == set(MODEL_ORDER)
    assert payload["eval_splits"] == splits
    assert set(payload["samples"]) == {"cal", *splits}
    assert "pure Python" in payload["notes"]["latency"]

    panels = set()
    for split, samples in payload["samples"].items():
        assert samples
        current = {s["panel_id"] for s in samples}
        assert not panels.intersection(current)
        panels.update(current)
        for s in samples:
            assert set(s) == {"sample_id", "panel_id", "label", "defect"}
            assert isinstance(s["defect"], bool)

    for name in MODEL_ORDER:
        m = payload["models"][name]
        assert isinstance(m["parameters"], int) and m["parameters"] > 0
        assert isinstance(m["size_bytes"], int) and m["size_bytes"] > 0
        assert m["latency"]["runtime"] == "pure-python-cpu"
        for field in ("mean_ms", "median_ms", "p95_ms"):
            assert math.isfinite(m["latency"][field]) and m["latency"][field] >= 0.0
        assert set(m["scores"]) == {"cal", *splits}
        assert set(m["metrics"]) == set(splits)
        for split in ("cal", *splits):
            assert len(m["scores"][split]) == len(payload["samples"][split])
            assert all(v is None or (isinstance(v, float) and math.isfinite(v)) for v in m["scores"][split])
        for split in splits:
            metrics = m["metrics"][split]
            for count, rate, ci in (
                ("false_negatives", "fn_rate", "fn_rate_ci95"),
                ("false_positives", "fp_rate", "fp_rate_ci95"),
            ):
                assert metrics[count] >= 0
                lo, hi = metrics[ci]
                assert 0.0 <= lo <= metrics[rate] <= hi <= 1.0
            assert 0.0 <= metrics["abstention_rate"] <= 1.0
            assert (
                metrics["n_pass"] + metrics["n_reject"] + metrics["n_abstain"]
                == metrics["n_total"]
            )


def test_additional_training_panels_are_disjoint(tiny_config) -> None:
    from aero_ndt_eval.synthetic_ndt import build_disjoint_dataset

    splits = build_disjoint_dataset(
        seed=tiny_config.seed,
        n_train_nominal=tiny_config.n_train_nominal,
        n_cal_nominal=tiny_config.n_cal_nominal,
        n_cal_per_defect=tiny_config.n_cal_per_defect,
        n_test_nominal=tiny_config.n_test_nominal,
        n_test_per_defect=tiny_config.n_test_per_defect,
    )
    train, extra = distill.build_training_data(splits, tiny_config)
    held_out = {
        s.panel_id for name, samples in splits.items() if name != "train" for s in samples
    }
    assert extra and any(s.is_defect for s in train)
    assert all(not s.is_defect for s in splits["train"])
    assert not held_out.intersection(s.panel_id for s in train)


def test_distillation_loss_gradient() -> None:
    z, t, y = 0.3, 1.2, 1.0
    _, grad = distill.distillation_loss(z, t, y, distill_alpha=0.7, temperature=2.0)
    eps = 1e-5
    plus, _ = distill.distillation_loss(z + eps, t, y, 0.7, 2.0)
    minus, _ = distill.distillation_loss(z - eps, t, y, 0.7, 2.0)
    assert grad == pytest.approx((plus - minus) / (2.0 * eps), abs=1e-7)


def test_qat_forward_matches_exported_int8() -> None:
    model = distill.MLP(
        w1=[[0.2, -0.4], [0.1, 0.3]],
        b1=[0.0, 0.1],
        w2=[0.8, -0.5],
        b2=-0.2,
    )
    x = [0.3, -0.6]
    scales = distill.fit_quant_scales(model, [x, [-0.2, 0.8]])
    view = distill._QuantView(model, scales)
    qx, _ = fake_quantize(x, scales.input)
    hidden = [
        math.tanh(model.b1[j] + sum(w * v for w, v in zip(row, qx)))
        for j, row in enumerate(view.w1)
    ]
    qh, _ = fake_quantize(hidden, scales.hidden)
    fake = model.b2 + sum(w * v for w, v in zip(view.w2, qh))
    assert distill.quantize_mlp(model, scales).forward(x) == pytest.approx(fake, abs=1e-6)


def test_cli_writes_json_and_markdown(tiny_run, tiny_config, tmp_path: Path, monkeypatch) -> None:
    # Reuse the reduced run so the CLI test does not train another model.
    seen = {}

    def fake_run(config):
        seen["config"] = config
        return tiny_run.payload

    monkeypatch.setattr(distill, "run_distillation", fake_run)
    out_json = tmp_path / "reports" / "edge.json"
    out_md = tmp_path / "reports" / "edge.md"
    rc = distill.main([
        "--distill-alpha", "0.4", "--temperature", "3",
        "--quant-method", "percentile",
        "--out-json", str(out_json), "--out-md", str(out_md),
    ])
    assert rc == 0
    assert seen["config"].distill_alpha == 0.4
    assert seen["config"].temperature == 3.0
    assert seen["config"].quant_method == "percentile"
    assert json.loads(out_json.read_text(encoding="utf-8"))["schema_version"] == distill.SCHEMA_VERSION
    md = out_md.read_text(encoding="utf-8")
    assert md.startswith("# Edge Distillation & INT8 Report")
    for name in MODEL_ORDER:
        assert tiny_run.payload["models"][name]["label"] in md

    with pytest.raises(SystemExit):
        distill.main(["--out-json", str(out_json), "--out-md", str(out_json)])


@pytest.mark.parametrize(
    "changes",
    [
        {"distill_alpha": 1.1},
        {"temperature": 0.0},
        {"temperature": float("nan")},
        {"qat_epochs": 0},
        {"alpha_fn": 0.5},
        {"quant_method": "unknown"},
    ],
)
def test_invalid_configuration_is_rejected(tiny_config, changes) -> None:
    with pytest.raises(ValueError):
        replace(tiny_config, **changes).validate()
