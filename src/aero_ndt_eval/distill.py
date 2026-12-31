"""Deterministic, pure-Python knowledge distillation and int8 quantization for an edge student.

The existing benchmark training split contains nominal patches only. This module
adds separately generated synthetic defective training patches on disjoint panels.
Both training and quantization-range calibration use training data only; the
held-out cal split is reserved for split-conformal recalibration of each model.
All latency figures are pure-Python CPU timings, not representative of an NPU or Jetson.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import platform
import random
import struct
import sys
import time
from typing import Any, Callable, Dict, List, Sequence, Tuple

from .conformal import (
    DECISION_ABSTAIN,
    ConformalThresholds,
    calibrate_split_conformal,
    decide_triage,
    evaluate_split,
)
from .detector import NominalBaselineDetector, extract_patch_features
from .synthetic_ndt import (
    DEFECT_CLASSES,
    SamplePatch,
    _generate_nominal_grid,
    _inject_crack,
    _inject_delamination,
    _inject_porosity,
    build_disjoint_dataset,
    dataset_fingerprint,
    verify_disjoint_panels,
)

SCHEMA_VERSION = "aero-ndt-distill.v1"
MODEL_ORDER: Tuple[str, ...] = ("teacher", "student_fp32", "student_ptq", "student_qat")
EVAL_SPLITS: Tuple[str, ...] = (
    "test_id",
    "test_ood_blur",
    "test_ood_illumination",
    "test_ood_rotation",
    "test_ood_combined",
)
LATENCY_NOTE = (
    "End-to-end latency measured with time.perf_counter in pure Python on CPU, "
    "including preprocessing; not representative of an NPU, Jetson, or optimized int8 runtime."
)
INT8_MIN = -127
INT8_MAX = 127

Vector = List[float]
Matrix = List[List[float]]


@dataclass(frozen=True)
class DistillConfig:
    seed: int = 20261226
    teacher: str = "mlp"  # "mlp" or "baseline"
    distill_alpha: float = 0.7  # weight of soft-label loss; hard-label weight = 1 - distill_alpha
    temperature: float = 2.0
    teacher_epochs: int = 4
    student_epochs: int = 8
    qat_epochs: int = 3
    teacher_hidden: int = 12
    student_hidden: int = 4
    learning_rate: float = 0.01
    qat_learning_rate: float = 0.003
    batch_size: int = 8
    quant_method: str = "minmax"  # "minmax" or "percentile"
    percentile: float = 99.5
    alpha_fn: float = 0.05
    alpha_fp: float = 0.05
    train_per_defect: int = 20
    train_nominal: int = 60
    n_train_nominal: int = 120
    n_cal_nominal: int = 80
    n_cal_per_defect: int = 30
    n_test_nominal: int = 80
    n_test_per_defect: int = 30
    latency_samples: int = 12
    latency_repeats: int = 2

    def validate(self) -> None:
        if self.teacher not in ("mlp", "baseline"):
            raise ValueError("teacher must be 'mlp' or 'baseline'")
        if self.quant_method not in ("minmax", "percentile"):
            raise ValueError("quant_method must be 'minmax' or 'percentile'")
        floats = (
            self.distill_alpha, self.temperature, self.learning_rate,
            self.qat_learning_rate, self.percentile, self.alpha_fn, self.alpha_fp,
        )
        if any(not math.isfinite(v) for v in floats):
            raise ValueError("configuration values must be finite")
        if not 0.0 <= self.distill_alpha <= 1.0:
            raise ValueError("distill_alpha must be in [0, 1]")
        if not 0.1 <= self.temperature <= 20.0:
            raise ValueError("temperature must be in [0.1, 20]")
        if self.learning_rate <= 0.0 or self.qat_learning_rate <= 0.0:
            raise ValueError("learning rates must be positive")
        if not 0.0 < self.percentile <= 100.0:
            raise ValueError("percentile must be in (0, 100]")
        if not (0.0 < self.alpha_fn < 0.5 and 0.0 < self.alpha_fp < 0.5):
            raise ValueError("alpha_fn and alpha_fp must be in (0, 0.5)")
        positive = (
            "teacher_epochs", "student_epochs", "qat_epochs", "teacher_hidden",
            "student_hidden", "batch_size", "train_per_defect", "train_nominal",
            "n_train_nominal", "n_cal_nominal", "n_cal_per_defect",
            "latency_samples", "latency_repeats",
        )
        for name in positive:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("n_test_nominal", "n_test_per_defect"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.n_test_nominal + self.n_test_per_defect == 0:
            raise ValueError("test splits must not be empty")
        if self.train_nominal > self.n_train_nominal:
            raise ValueError("train_nominal cannot exceed n_train_nominal")


def _f32(value: float) -> float:
    """Round a Python float to IEEE-754 binary32."""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError as exc:
        raise ValueError("value exceeds float32 range") from exc


@dataclass(frozen=True)
class QTensor:
    """Symmetric per-tensor int8 values; zero is represented exactly."""

    values: Tuple[int, ...]
    scale: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("quantization scale must be finite and positive")
        if any(type(q) is not int or q < INT8_MIN or q > INT8_MAX for q in self.values):
            raise ValueError("quantized values must be integers in [-127, 127]")


def calibration_scale(
    values: Sequence[float], method: str = "minmax", percentile: float = 99.5
) -> float:
    """Symmetric int8 scale from the maximum or a percentile of absolute values."""
    if not values:
        raise ValueError("cannot calibrate quantization on an empty tensor")
    mags = [abs(float(v)) for v in values]
    if any(not math.isfinite(v) for v in mags):
        raise ValueError("cannot calibrate quantization on non-finite values")
    if method == "minmax":
        limit = max(mags)
    elif method == "percentile":
        if not math.isfinite(percentile) or not 0.0 < percentile <= 100.0:
            raise ValueError("percentile must be in (0, 100]")
        mags.sort()
        idx = math.ceil(percentile / 100.0 * len(mags)) - 1
        limit = mags[min(len(mags) - 1, max(0, idx))]
    else:
        raise ValueError("quant_method must be 'minmax' or 'percentile'")
    if limit == 0.0:
        return 1.0
    scale = _f32(limit / INT8_MAX)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("quantization scale is outside float32 range")
    return scale


def quantize_int8(
    values: Sequence[float],
    scale: float | None = None,
    method: str = "minmax",
    percentile: float = 99.5,
) -> QTensor:
    """Quantize a vector to [-127, 127], with saturation and ties-to-even rounding."""
    s = calibration_scale(values, method, percentile) if scale is None else scale
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError("quantization scale must be finite and positive")
    out: List[int] = []
    for v in values:
        x = float(v)
        if not math.isfinite(x):
            raise ValueError("cannot quantize non-finite values")
        ratio = x / s
        if ratio >= INT8_MAX:
            out.append(INT8_MAX)
        elif ratio <= INT8_MIN:
            out.append(INT8_MIN)
        else:
            out.append(int(round(ratio)))
    return QTensor(tuple(out), float(s))


def dequantize_int8(tensor: QTensor) -> Vector:
    return [q * tensor.scale for q in tensor.values]


def fake_quantize(values: Sequence[float], scale: float) -> Tuple[Vector, Vector]:
    """Fake quantization and the straight-through mask (zero outside the clipping range)."""
    q = dequantize_int8(quantize_int8(values, scale=scale))
    mask = [1.0 if abs(v / scale) <= INT8_MAX else 0.0 for v in values]
    return q, mask


def sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _softplus(z: float) -> float:
    return max(z, 0.0) + math.log1p(math.exp(-abs(z)))


def _bernoulli_kl(p: float, logit_over_t: float) -> float:
    cross = p * _softplus(-logit_over_t) + (1.0 - p) * _softplus(logit_over_t)
    entropy = 0.0
    if 0.0 < p < 1.0:
        entropy = -p * math.log(p) - (1.0 - p) * math.log1p(-p)
    return max(0.0, cross - entropy)


def distillation_loss(
    student_logit: float,
    teacher_logit: float,
    label: float,
    distill_alpha: float = 0.7,
    temperature: float = 2.0,
) -> Tuple[float, float]:
    """Return (loss, d loss / d student_logit).

    loss = a * T^2 * KL(teacher_T || student_T) + (1 - a) * BCE(label, student).
    The binary distribution is sigmoid(z), equivalent to softmax(z/2, -z/2).
    """
    if not 0.0 <= distill_alpha <= 1.0:
        raise ValueError("distill_alpha must be in [0, 1]")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    t_prob = sigmoid(teacher_logit / temperature)
    s_prob = sigmoid(student_logit / temperature)
    hard = label * _softplus(-student_logit) + (1.0 - label) * _softplus(student_logit)
    soft = _bernoulli_kl(t_prob, student_logit / temperature)
    a = distill_alpha
    loss = a * temperature * temperature * soft + (1.0 - a) * hard
    grad = a * temperature * (s_prob - t_prob) + (1.0 - a) * (sigmoid(student_logit) - label)
    return loss, grad


@dataclass
class MLP:
    """Single-hidden-layer binary MLP with tanh activation."""

    w1: Matrix
    b1: Vector
    w2: Vector
    b2: float

    def clone(self) -> "MLP":
        return MLP([list(row) for row in self.w1], list(self.b1), list(self.w2), self.b2)

    def parameter_count(self) -> int:
        return sum(len(row) for row in self.w1) + len(self.b1) + len(self.w2) + 1

    def flatten(self) -> Vector:
        return [v for row in self.w1 for v in row] + list(self.b1) + list(self.w2) + [self.b2]

    def assign(self, values: Sequence[float]) -> None:
        if len(values) != self.parameter_count():
            raise ValueError("parameter vector length mismatch")
        k = 0
        for row in self.w1:
            for i in range(len(row)):
                row[i] = values[k]
                k += 1
        for i in range(len(self.b1)):
            self.b1[i] = values[k]
            k += 1
        for i in range(len(self.w2)):
            self.w2[i] = values[k]
            k += 1
        self.b2 = values[k]

    def to_float32(self) -> "MLP":
        out = self.clone()
        out.assign([_f32(v) for v in self.flatten()])
        return out

    def hidden(self, x: Sequence[float]) -> Vector:
        return [
            math.tanh(b + sum(w * v for w, v in zip(row, x)))
            for row, b in zip(self.w1, self.b1)
        ]

    def forward(self, x: Sequence[float]) -> float:
        h = self.hidden(x)
        return self.b2 + sum(w * v for w, v in zip(self.w2, h))


def init_mlp(n_in: int, n_hidden: int, rng: random.Random) -> MLP:
    l1 = math.sqrt(6.0 / (n_in + n_hidden))
    l2 = math.sqrt(6.0 / (n_hidden + 1))
    return MLP(
        w1=[[rng.uniform(-l1, l1) for _ in range(n_in)] for _ in range(n_hidden)],
        b1=[0.0] * n_hidden,
        w2=[rng.uniform(-l2, l2) for _ in range(n_hidden)],
        b2=0.0,
    )


@dataclass(frozen=True)
class QuantScales:
    input: float
    w1: float
    hidden: float
    w2: float


@dataclass(frozen=True)
class Int8MLP:
    """Integer-weight MLP: int8 x int8 dot products with float32 biases and scales."""

    w1: Tuple[Tuple[int, ...], ...]
    b1: Tuple[float, ...]
    w2: Tuple[int, ...]
    b2: float
    scales: QuantScales

    def parameter_count(self) -> int:
        return sum(len(row) for row in self.w1) + len(self.b1) + len(self.w2) + 1

    def forward(self, x: Sequence[float]) -> float:
        s = self.scales
        qx = quantize_int8(x, scale=s.input).values
        first = s.input * s.w1
        h = [
            math.tanh(b + sum(w * v for w, v in zip(row, qx)) * first)
            for row, b in zip(self.w1, self.b1)
        ]
        qh = quantize_int8(h, scale=s.hidden).values
        return self.b2 + sum(w * v for w, v in zip(self.w2, qh)) * s.hidden * s.w2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weight_dtype": "int8",
            "activation_dtype": "int8",
            "bias_dtype": "float32",
            "w1": [list(row) for row in self.w1],
            "b1": list(self.b1),
            "w2": list(self.w2),
            "b2": self.b2,
            "scales": asdict(self.scales),
        }


def fit_quant_scales(
    model: MLP,
    calibration_inputs: Sequence[Sequence[float]],
    method: str = "minmax",
    percentile: float = 99.5,
) -> QuantScales:
    """Fit per-tensor scales on training inputs.

    Weights use symmetric min/max. Activations use min/max or percentile,
    according to the requested method.
    """
    if not calibration_inputs:
        raise ValueError("quantization calibration inputs must not be empty")
    inputs = [v for x in calibration_inputs for v in x]
    hidden = [v for x in calibration_inputs for v in model.hidden(x)]
    return QuantScales(
        input=calibration_scale(inputs, method, percentile),
        w1=calibration_scale([v for row in model.w1 for v in row]),
        hidden=calibration_scale(hidden, method, percentile),
        w2=calibration_scale(model.w2),
    )


def quantize_mlp(model: MLP, scales: QuantScales) -> Int8MLP:
    return Int8MLP(
        w1=tuple(quantize_int8(row, scale=scales.w1).values for row in model.w1),
        b1=tuple(_f32(b) for b in model.b1),
        w2=quantize_int8(model.w2, scale=scales.w2).values,
        b2=_f32(model.b2),
        scales=scales,
    )


def _zero_grad(model: MLP) -> MLP:
    return MLP(
        w1=[[0.0] * len(row) for row in model.w1],
        b1=[0.0] * len(model.b1),
        w2=[0.0] * len(model.w2),
        b2=0.0,
    )


class _QuantView:
    """Effective forward weights and straight-through masks for one optimizer step."""

    def __init__(self, model: MLP, scales: QuantScales | None) -> None:
        self.scales = scales
        if scales is None:
            self.w1: Any = model.w1
            self.w2: Any = model.w2
            self.m1: Any = None
            self.m2: Any = None
        else:
            rows = [fake_quantize(row, scales.w1) for row in model.w1]
            self.w1 = [r[0] for r in rows]
            self.m1 = [r[1] for r in rows]
            self.w2, self.m2 = fake_quantize(model.w2, scales.w2)


def _accumulate(
    model: MLP,
    view: _QuantView,
    grad: MLP,
    x: Sequence[float],
    teacher_logit: float | None,
    label: float,
    distill_alpha: float,
    temperature: float,
) -> float:
    s = view.scales
    if s is None:
        inp: Sequence[float] = x
        raw_h = [
            math.tanh(model.b1[j] + sum(w * v for w, v in zip(row, x)))
            for j, row in enumerate(view.w1)
        ]
        h = raw_h
        mh: Sequence[float] | None = None
    else:
        inp, _ = fake_quantize(x, s.input)
        raw_h = [
            math.tanh(model.b1[j] + sum(w * v for w, v in zip(row, inp)))
            for j, row in enumerate(view.w1)
        ]
        h, mh = fake_quantize(raw_h, s.hidden)

    z = model.b2 + sum(w * v for w, v in zip(view.w2, h))
    if teacher_logit is None:
        loss = label * _softplus(-z) + (1.0 - label) * _softplus(z)
        dz = sigmoid(z) - label
    else:
        loss, dz = distillation_loss(z, teacher_logit, label, distill_alpha, temperature)

    grad.b2 += dz
    for j in range(len(h)):
        if s is None:
            grad.w2[j] += dz * h[j]
            delta = dz * view.w2[j] * (1.0 - raw_h[j] * raw_h[j])
        else:
            assert mh is not None
            grad.w2[j] += dz * h[j] * view.m2[j]
            delta = dz * view.w2[j] * mh[j] * (1.0 - raw_h[j] * raw_h[j])
        grad.b1[j] += delta
        grow = grad.w1[j]
        if s is None:
            for i, v in enumerate(inp):
                if v != 0.0:
                    grow[i] += delta * v
        else:
            mask = view.m1[j]
            for i, v in enumerate(inp):
                if v != 0.0:
                    grow[i] += delta * v * mask[i]
    return loss


def train_mlp(
    model: MLP,
    inputs: Sequence[Sequence[float]],
    labels: Sequence[float],
    *,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    teacher_logits: Sequence[float] | None = None,
    distill_alpha: float = 0.7,
    temperature: float = 2.0,
    quant_scales: QuantScales | None = None,
) -> Tuple[MLP, List[float]]:
    """Train a copy with mini-batch Adam; return the trained model and epoch losses.

    With quant_scales, every forward pass uses fake quantization and backward
    passes use the straight-through estimator (quantization-aware training).
    """
    if not inputs or len(inputs) != len(labels):
        raise ValueError("training inputs and labels must be non-empty and equal length")
    if teacher_logits is not None and len(teacher_logits) != len(labels):
        raise ValueError("teacher_logits length mismatch")
    net = model.clone()
    rng = random.Random(seed)
    count = net.parameter_count()
    m = [0.0] * count
    v = [0.0] * count
    beta1, beta2 = 0.9, 0.999
    step = 0
    history: List[float] = []
    order = list(range(len(inputs)))

    for _ in range(epochs):
        rng.shuffle(order)
        total = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            view = _QuantView(net, quant_scales)
            grad = _zero_grad(net)
            for idx in batch:
                total += _accumulate(
                    net, view, grad, inputs[idx],
                    None if teacher_logits is None else teacher_logits[idx],
                    labels[idx], distill_alpha, temperature,
                )
            step += 1
            params = net.flatten()
            gs = grad.flatten()
            inv = 1.0 / len(batch)
            c1 = 1.0 - beta1 ** step
            c2 = 1.0 - beta2 ** step
            for k in range(count):
                g = gs[k] * inv
                m[k] = beta1 * m[k] + (1.0 - beta1) * g
                v[k] = beta2 * v[k] + (1.0 - beta2) * g * g
                params[k] -= learning_rate * (m[k] / c1) / (math.sqrt(v[k] / c2) + 1e-8)
            if any(not math.isfinite(p) for p in params):
                raise ValueError("training produced non-finite parameters")
            net.assign(params)
        history.append(total / len(inputs))
    return net, history


class InvalidPatch(ValueError):
    """A patch that cannot be scored and must be sent to human inspection."""


def _checked_mean(pixels: Sequence[Sequence[float]]) -> float:
    if len(pixels) != 32:
        raise InvalidPatch("expected a 32x32 patch")
    total = 0.0
    for row in pixels:
        if len(row) != 32:
            raise InvalidPatch("expected a 32x32 patch")
        for value in row:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise InvalidPatch("pixel values must be numeric")
            try:
                finite = math.isfinite(value)
            except OverflowError as exc:
                raise InvalidPatch("pixel values must be finite") from exc
            if not finite:
                raise InvalidPatch("pixel values must be finite")
            total += value
    mean = total / 1024.0
    if not math.isfinite(mean):
        raise InvalidPatch("patch mean is non-finite")
    return mean


def pooled_darkness(pixels: Sequence[Sequence[float]], grid: int, mean: float) -> Vector:
    """For each block, encode how far its darkest pixel lies below the patch mean."""
    block = 32 // grid
    out: Vector = []
    for r0 in range(0, 32, block):
        for c0 in range(0, 32, block):
            darkest = min(min(pixels[r][c0:c0 + block]) for r in range(r0, r0 + block))
            out.append(math.tanh(4.0 * max(0.0, mean - darkest)))
    return out


def student_input(pixels: Sequence[Sequence[float]]) -> Vector:
    """Student representation: 8x8 pooled patch, no hand-crafted detector features."""
    return pooled_darkness(pixels, 8, _checked_mean(pixels))


def build_training_data(
    splits: Dict[str, List[SamplePatch]], config: DistillConfig
) -> Tuple[List[SamplePatch], List[SamplePatch]]:
    """Return (supervised training samples, newly generated defective training samples)."""
    rng = random.Random(f"aero-ndt-distill:{config.seed}:data")
    injectors = {
        "crack": _inject_crack,
        "porosity": _inject_porosity,
        "delamination": _inject_delamination,
    }
    defects: List[SamplePatch] = []
    for label in DEFECT_CLASSES:
        for i in range(config.train_per_defect):
            grid = _generate_nominal_grid(rng, 32)
            severity = round(rng.uniform(0.35, 1.0), 4)
            injectors[label](grid, rng, severity)
            defects.append(
                SamplePatch(
                    sample_id=f"train_distill-{label}-{i:04d}",
                    panel_id=f"DT-{label}-{i // 4:03d}",
                    split="train_distill",
                    label=label,
                    is_defect=True,
                    perturbation="none",
                    severity=severity,
                    pixels=tuple(tuple(round(v, 5) for v in row) for row in grid),
                )
            )
    check: Dict[str, Sequence[SamplePatch]] = dict(splits)
    check["train_distill"] = defects
    verify_disjoint_panels(check)  # type: ignore[arg-type]
    nominal = list(splits["train"][: config.train_nominal])
    return nominal + defects, defects


@dataclass
class EdgeModel:
    """Preprocessing plus inference, with fail-closed scoring."""

    transform: Callable[[Sequence[Sequence[float]]], Vector]
    forward: Callable[[Sequence[float]], float]

    def score_pixels(self, pixels: Sequence[Sequence[float]]) -> float:
        try:
            x = self.transform(pixels)
            score = float(self.forward(x))
        except InvalidPatch:
            return float("nan")
        except (OverflowError, TypeError):
            return float("nan")
        except ValueError:
            # Non-finite intermediate values or malformed inputs must not pass inspection.
            return float("nan")
        return score if math.isfinite(score) else float("nan")


def _normalized(score: object) -> float:
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return float("nan")
    try:
        value = float(score)
    except OverflowError:
        return float("nan")
    return value if math.isfinite(value) else float("nan")


def triage_score(score: object, thresholds: ConformalThresholds) -> str:
    """Delegate to the existing conformal gate; invalid or non-finite scores abstain."""
    value = _normalized(score)
    if not math.isfinite(value):
        return DECISION_ABSTAIN
    if math.isnan(thresholds.tau_high) or math.isnan(thresholds.tau_low):
        return DECISION_ABSTAIN
    return decide_triage(value, thresholds)


def recalibrate(
    scores: Sequence[object],
    labels: Sequence[bool],
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.05,
    min_cal_defects: int = 20,
) -> Tuple[ConformalThresholds, str]:
    """Recalibrate one model through conformal.py; invalid calibration disables all auto decisions."""
    if len(scores) != len(labels) or not scores:
        raise ValueError("calibration scores and labels must be non-empty and equal length")
    if not (0.0 < alpha_fn < 0.5 and 0.0 < alpha_fp < 0.5):
        raise ValueError("alpha_fn and alpha_fp must be in (0, 0.5)")
    values = [_normalized(s) for s in scores]
    if any(not math.isfinite(v) for v in values):
        n_def = sum(1 for d in labels if d)
        return (
            ConformalThresholds(
                alpha_fn=alpha_fn,
                alpha_fp=alpha_fp,
                tau_low=float("-inf"),
                tau_high=float("inf"),
                n_cal_defects=n_def,
                n_cal_nominal=len(labels) - n_def,
                auto_pass_enabled=False,
                finite_sample_fn_bound=0.0,
            ),
            "non_finite_calibration_scores",
        )
    thresholds = calibrate_split_conformal(
        values, labels, alpha_fn=alpha_fn, alpha_fp=alpha_fp, min_cal_defects=min_cal_defects
    )
    return thresholds, ("ok" if thresholds.auto_pass_enabled else "auto_pass_disabled")


def _evaluate(
    name: str,
    scores: Sequence[object],
    labels: Sequence[bool],
    thresholds: ConformalThresholds,
) -> Dict[str, Any]:
    values = [_normalized(s) for s in scores]
    if math.isnan(thresholds.tau_high) or math.isnan(thresholds.tau_low):
        thresholds = ConformalThresholds(
            alpha_fn=thresholds.alpha_fn,
            alpha_fp=thresholds.alpha_fp,
            tau_low=float("-inf"),
            tau_high=float("inf"),
            n_cal_defects=thresholds.n_cal_defects,
            n_cal_nominal=thresholds.n_cal_nominal,
            auto_pass_enabled=False,
            finite_sample_fn_bound=0.0,
        )
    metrics = evaluate_split(name, values, labels, thresholds).to_dict()
    metrics["non_finite_scores"] = sum(1 for v in values if not math.isfinite(v))
    return metrics


def _pack_floats(values: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def packed_size(core: MLP | Int8MLP, preprocessing: Sequence[float] = ()) -> int:
    """Size of a headerless deployment payload (not the larger JSON report)."""
    extra = _pack_floats(preprocessing)
    if isinstance(core, Int8MLP):
        weights = [q for row in core.w1 for q in row] + list(core.w2)
        payload = struct.pack(f"<{len(weights)}b", *weights)
        payload += _pack_floats([*core.b1, core.b2])
        s = core.scales
        payload += _pack_floats([s.input, s.w1, s.hidden, s.w2])
    else:
        payload = _pack_floats(core.flatten())
    return len(payload) + len(extra)


def measure_latency(
    model: EdgeModel, samples: Sequence[SamplePatch], count: int, repeats: int
) -> Dict[str, Any]:
    if not samples or count < 1 or repeats < 1:
        raise ValueError("latency measurement requires samples and positive counts")
    n = min(count, len(samples))
    if n == 1:
        chosen = [samples[0]]
    else:
        chosen = [samples[round(i * (len(samples) - 1) / (n - 1))] for i in range(n)]
    model.score_pixels(chosen[0].pixels)  # warm-up
    timings: List[float] = []
    for _ in range(repeats):
        for sample in chosen:
            start = time.perf_counter()
            model.score_pixels(sample.pixels)
            timings.append((time.perf_counter() - start) * 1000.0)
    ordered = sorted(timings)
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    return {
        "mean_ms": sum(timings) / len(timings),
        "median_ms": median,
        "p95_ms": p95,
        "measurements": len(timings),
        "runtime": "pure-python-cpu",
    }


def _fit_baseline_mapping(scores: Sequence[float], labels: Sequence[float]) -> Tuple[float, float]:
    """Fit a monotone logistic mapping from baseline anomaly scores to logits on training data."""
    if not scores or any(not math.isfinite(s) for s in scores):
        raise ValueError("baseline teacher requires finite training scores")
    scale = max(1.0, max(abs(s) for s in scores))
    xs = [s / scale for s in scores]
    a, b = 1.0, -1.0
    for _ in range(400):
        ga = gb = 0.0
        for x, y in zip(xs, labels):
            err = sigmoid(a * x + b) - y
            ga += err * x
            gb += err
        a = max(0.0, a - 0.5 * (ga / len(xs) + 0.001 * a))
        b -= 0.5 * gb / len(xs)
    return _f32(a / scale), _f32(b)


def _json_score(score: float) -> float | None:
    return score if math.isfinite(score) else None


def _sample_meta(sample: SamplePatch) -> Dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "panel_id": sample.panel_id,
        "label": sample.label,
        "defect": bool(sample.is_defect),
    }


@dataclass
class DistillationRun:
    payload: Dict[str, Any]
    models: Dict[str, EdgeModel]
    thresholds: Dict[str, ConformalThresholds]
    ptq: Int8MLP
    qat: Int8MLP


def run_distillation(config: DistillConfig | None = None) -> Dict[str, Any]:
    """Run the full pipeline and return a JSON-serializable report."""
    return train_and_evaluate(config).payload


def train_and_evaluate(config: DistillConfig | None = None) -> DistillationRun:
    cfg = config if config is not None else DistillConfig()
    cfg.validate()
    started = time.perf_counter()

    splits = build_disjoint_dataset(
        seed=cfg.seed,
        n_train_nominal=cfg.n_train_nominal,
        n_cal_nominal=cfg.n_cal_nominal,
        n_cal_per_defect=cfg.n_cal_per_defect,
        n_test_nominal=cfg.n_test_nominal,
        n_test_per_defect=cfg.n_test_per_defect,
    )
    base_fingerprint = dataset_fingerprint(splits)
    train, extra = build_training_data(splits, cfg)
    fingerprint_input: Dict[str, Sequence[SamplePatch]] = dict(splits)
    fingerprint_input["train_distill"] = extra
    fingerprint = dataset_fingerprint(fingerprint_input)

    baseline = NominalBaselineDetector().fit(splits["train"])
    labels = [1.0 if s.is_defect else 0.0 for s in train]
    history: Dict[str, List[float]] = {}
    t0 = time.perf_counter()

    if cfg.teacher == "mlp":
        stats = baseline.summary()
        teacher_stats = [_f32(stats[name]["mean"]) for name in stats]
        teacher_stats += [_f32(stats[name]["std"]) for name in stats]
        means = teacher_stats[:4]
        stds = teacher_stats[4:]

        def teacher_input(pixels: Sequence[Sequence[float]]) -> Vector:
            pooled = pooled_darkness(pixels, 16, _checked_mean(pixels))
            feats = extract_patch_features(pixels)
            normalized = [
                math.tanh((f - mu) / sd / 5.0)
                for f, mu, sd in zip(feats, means, stds)
            ]
            return pooled + normalized

        teacher_x = [teacher_input(s.pixels) for s in train]
        teacher_net = init_mlp(
            len(teacher_x[0]), cfg.teacher_hidden,
            random.Random(f"aero-ndt-distill:{cfg.seed}:teacher"),
        )
        teacher_net, history["teacher"] = train_mlp(
            teacher_net, teacher_x, labels,
            epochs=cfg.teacher_epochs, learning_rate=cfg.learning_rate,
            batch_size=cfg.batch_size, seed=cfg.seed + 1,
        )
        teacher_net = teacher_net.to_float32()
        teacher = EdgeModel(teacher_input, teacher_net.forward)
        teacher_logits = [teacher_net.forward(x) for x in teacher_x]
        teacher_meta: Dict[str, Any] = {
            "label": "Teacher MLP",
            "architecture": f"16x16 pooled pixels + 4 physical features -> {cfg.teacher_hidden} tanh -> 1",
            "precision": "float32",
            "parameters": teacher_net.parameter_count() + len(teacher_stats),
            "size_bytes": packed_size(teacher_net, teacher_stats),
        }
    else:
        stats = baseline.summary()
        base_stats = [_f32(stats[name][kind]) for kind in ("mean", "std") for name in stats]
        base_train = baseline.score_many(train)
        slope, intercept = _fit_baseline_mapping(base_train, labels)

        # The baseline detector operates on a SamplePatch; reuse one template patch
        # so that its original implementation is preserved.
        template = train[0]

        def baseline_input(pixels: Sequence[Sequence[float]]) -> Vector:
            _checked_mean(pixels)
            frozen = tuple(tuple(float(v) for v in row) for row in pixels)
            return [baseline.score_patch(replace(template, pixels=frozen))]

        teacher = EdgeModel(baseline_input, lambda x: slope * x[0] + intercept)
        teacher_logits = [slope * s + intercept for s in base_train]
        history["teacher"] = []
        teacher_meta = {
            "label": "Teacher (nominal baseline)",
            "architecture": "4 physical features -> nominal baseline -> logistic mapping",
            "precision": "float32",
            "parameters": len(base_stats) + 2,
            "size_bytes": len(_pack_floats([*base_stats, slope, intercept])),
        }

    if any(not math.isfinite(z) for z in teacher_logits):
        raise ValueError("teacher produced non-finite training logits")
    train_times: Dict[str, float] = {"teacher": time.perf_counter() - t0}

    t0 = time.perf_counter()
    student_x = [student_input(s.pixels) for s in train]
    student = init_mlp(
        len(student_x[0]), cfg.student_hidden,
        random.Random(f"aero-ndt-distill:{cfg.seed}:student"),
    )
    student, history["student_fp32"] = train_mlp(
        student, student_x, labels,
        epochs=cfg.student_epochs, learning_rate=cfg.learning_rate,
        batch_size=cfg.batch_size, seed=cfg.seed + 2,
        teacher_logits=teacher_logits,
        distill_alpha=cfg.distill_alpha, temperature=cfg.temperature,
    )
    student = student.to_float32()
    train_times["student_fp32"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    scales = fit_quant_scales(student, student_x, cfg.quant_method, cfg.percentile)
    ptq = quantize_mlp(student, scales)
    train_times["student_ptq"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    qat_float, history["student_qat"] = train_mlp(
        student, student_x, labels,
        epochs=cfg.qat_epochs, learning_rate=cfg.qat_learning_rate,
        batch_size=cfg.batch_size, seed=cfg.seed + 3,
        teacher_logits=teacher_logits,
        distill_alpha=cfg.distill_alpha, temperature=cfg.temperature,
        quant_scales=scales,
    )
    qat = quantize_mlp(qat_float, scales)
    train_times["student_qat"] = time.perf_counter() - t0
    history["student_ptq"] = []

    architecture = f"8x8 pooled pixels -> {cfg.student_hidden} tanh -> 1"
    models: Dict[str, EdgeModel] = {
        "teacher": teacher,
        "student_fp32": EdgeModel(student_input, student.forward),
        "student_ptq": EdgeModel(student_input, ptq.forward),
        "student_qat": EdgeModel(student_input, qat.forward),
    }
    meta: Dict[str, Dict[str, Any]] = {
        "teacher": teacher_meta,
        "student_fp32": {
            "label": "Student FP32",
            "architecture": architecture,
            "precision": "float32",
            "parameters": student.parameter_count(),
            "size_bytes": packed_size(student),
        },
    }
    for name, label, core in (
        ("student_ptq", "Student INT8 PTQ", ptq),
        ("student_qat", "Student INT8 QAT", qat),
    ):
        meta[name] = {
            "label": label,
            "architecture": architecture,
            "precision": "int8",
            "parameters": core.parameter_count(),
            "size_bytes": packed_size(core),
            "quantized_model": core.to_dict(),
        }

    cal_labels = [bool(s.is_defect) for s in splits["cal"]]
    thresholds_by_model: Dict[str, ConformalThresholds] = {}
    report_models: Dict[str, Dict[str, Any]] = {}
    for name in MODEL_ORDER:
        model = models[name]
        scores: Dict[str, List[float]] = {
            split: [model.score_pixels(s.pixels) for s in splits[split]]
            for split in ("cal",) + EVAL_SPLITS
        }
        thresholds, status = recalibrate(
            scores["cal"], cal_labels, cfg.alpha_fn, cfg.alpha_fp
        )
        thresholds_by_model[name] = thresholds
        metrics = {
            split: _evaluate(
                split, scores[split], [bool(s.is_defect) for s in splits[split]], thresholds
            )
            for split in EVAL_SPLITS
        }
        item = dict(meta[name])
        item.update({
            "compression_vs_teacher": teacher_meta["size_bytes"] / item["size_bytes"],
            "training_time_s": train_times[name],
            "loss_history": history[name],
            "latency": measure_latency(
                model, splits["test_id"], cfg.latency_samples, cfg.latency_repeats
            ),
            "conformal": thresholds.to_dict(),
            "conformal_status": status,
            "metrics": metrics,
            "scores": {
                split: [_json_score(v) for v in values]
                for split, values in scores.items()
            },
        })
        report_models[name] = item

    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "data_status": "measured",
        "synthetic_only": True,
        "seed": cfg.seed,
        "config": asdict(cfg),
        "dataset": {
            "benchmark_fingerprint_sha256": base_fingerprint,
            "distillation_fingerprint_sha256": fingerprint,
            "training_samples": len(train),
            "training_nominal": sum(1 for s in train if not s.is_defect),
            "additional_training_defects": len(extra),
            "quantization_calibration_split": "distillation training data",
            "conformal_calibration_split": "cal",
            "panel_disjoint": True,
        },
        "hardware": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "device": "cpu",
        },
        "notes": {
            "latency": LATENCY_NOTE,
            "size": "Headerless packed deployment payload; excludes the JSON report and Python object overhead.",
            "scores": "Higher scores indicate more anomalous patches. null denotes a non-finite score (ABSTAIN_HUMAN_NDT).",
            "loss": "distill_alpha * T^2 * KL(teacher || student) + (1 - distill_alpha) * hard-label BCE",
            "limitations": "100% synthetic data; the teacher is a small local model, not a foundation model; no embedded hardware was tested.",
        },
        "model_order": list(MODEL_ORDER),
        "eval_splits": list(EVAL_SPLITS),
        "min_cal_defects": 20,
        "samples": {
            split: [_sample_meta(s) for s in splits[split]]
            for split in ("cal",) + EVAL_SPLITS
        },
        "models": report_models,
        "runtime_ms": round((time.perf_counter() - started) * 1000.0, 2),
    }
    return DistillationRun(payload, models, thresholds_by_model, ptq, qat)


def render_markdown(payload: Dict[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# Edge Distillation & INT8 Report (PTQ vs QAT)",
        "",
        f"- **Data:** 100% synthetic (seed={payload['seed']}, "
        f"sha256={payload['dataset']['distillation_fingerprint_sha256'][:12]}...)",
        f"- **Distillation:** distill_alpha={cfg['distill_alpha']}, temperature={cfg['temperature']}, "
        f"quant_method={cfg['quant_method']}",
        f"- **Conformal risk levels:** alpha_fn={cfg['alpha_fn']}, alpha_fp={cfg['alpha_fp']}; "
        "each model is recalibrated independently on the held-out cal split.",
        f"- **Latency:** {payload['notes']['latency']}",
        f"- **Limitations:** {payload['notes']['limitations']}",
        "",
        "| Model | Precision | Parameters | Size (bytes) | Mean latency (ms) | Median (ms) | p95 (ms) | Auto-pass |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for name in payload["model_order"]:
        m = payload["models"][name]
        lat = m["latency"]
        lines.append(
            f"| {m['label']} | {m['precision']} | {m['parameters']} | {m['size_bytes']} | "
            f"{lat['mean_ms']:.4f} | {lat['median_ms']:.4f} | {lat['p95_ms']:.4f} | "
            f"{'enabled' if m['conformal']['auto_pass_enabled'] else 'disabled'} |"
        )
    lines += [
        "",
        "| Model | Split | n | FN | FN rate (95% Wilson CI) | FP | FP rate (95% Wilson CI) | Abstention |",
        "|---|---|---:|---:|---|---:|---|---:|",
    ]
    for split in payload["eval_splits"]:
        for name in payload["model_order"]:
            m = payload["models"][name]
            r = m["metrics"][split]
            fn_lo, fn_hi = r["fn_rate_ci95"]
            fp_lo, fp_hi = r["fp_rate_ci95"]
            lines.append(
                f"| {m['label']} | {split} | {r['n_total']} | {r['false_negatives']} | "
                f"{r['fn_rate']:.4f} [{fn_lo:.4f}, {fn_hi:.4f}] | {r['false_positives']} | "
                f"{r['fp_rate']:.4f} [{fp_lo:.4f}, {fp_hi:.4f}] | {r['abstention_rate']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    d = DistillConfig()
    p = argparse.ArgumentParser(
        prog="aero-ndt-distill",
        description="Synthetic NDT knowledge distillation and int8 PTQ vs QAT evaluation",
    )
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--teacher", choices=("mlp", "baseline"), default=d.teacher)
    p.add_argument("--distill-alpha", type=float, default=d.distill_alpha,
                   help="weight of the soft teacher loss; 1 - value weights hard labels")
    p.add_argument("--temperature", type=float, default=d.temperature)
    p.add_argument("--teacher-epochs", type=int, default=d.teacher_epochs)
    p.add_argument("--student-epochs", type=int, default=d.student_epochs)
    p.add_argument("--qat-epochs", type=int, default=d.qat_epochs)
    p.add_argument("--quant-method", choices=("minmax", "percentile"), default=d.quant_method)
    p.add_argument("--percentile", type=float, default=d.percentile)
    p.add_argument("--alpha-fn", type=float, default=d.alpha_fn)
    p.add_argument("--alpha-fp", type=float, default=d.alpha_fp)
    p.add_argument("--latency-samples", type=int, default=d.latency_samples)
    p.add_argument("--latency-repeats", type=int, default=d.latency_repeats)
    p.add_argument("--quick", action="store_true",
                   help="reduced training budget for a smaller CPU run")
    p.add_argument("--out-json", type=Path, default=Path("edge_distill.json"))
    p.add_argument("--out-md", type=Path, default=Path("edge_distill.md"))
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.out_json.resolve() == args.out_md.resolve():
        parser.error("--out-json and --out-md must be different paths")
    values = vars(args).copy()
    out_json: Path = values.pop("out_json")
    out_md: Path = values.pop("out_md")
    quick = values.pop("quick")
    if quick:
        values.update(
            teacher_epochs=min(values["teacher_epochs"], 1),
            student_epochs=min(values["student_epochs"], 2),
            qat_epochs=min(values["qat_epochs"], 1),
            train_per_defect=5,
            train_nominal=15,
            n_test_nominal=20,
            n_test_per_defect=7,
            latency_samples=min(values["latency_samples"], 4),
            latency_repeats=1,
        )
    cfg = DistillConfig(**values)
    try:
        cfg.validate()
    except ValueError as exc:
        parser.error(str(exc))
    payload = run_distillation(cfg)
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    md = render_markdown(payload)
    for path, content in ((out_json, encoded), (out_md, md)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    print(f"wrote {out_json} and {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
