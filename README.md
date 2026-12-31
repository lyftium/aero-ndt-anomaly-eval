# aero-ndt-anomaly-eval

Deterministic, zero-dependency benchmark for **safety-critical aerospace Non-Destructive Testing (NDT)** surface-defect inspection with **split-conformal False Negative (FN) risk control** and **fail-closed selective abstention**.

> **Clean-room disclosure:** All surface patches (`nominal`, `crack`, `porosity`, `delamination`) are 100% procedurally generated in Python from a fixed seed (`20261226`). Zero proprietary inspection images, zero customer assets, and zero external model weights are used.

## Why this exists

In safety-critical aerospace visual/NDT inspection, error costs are asymmetric:
- **False Negative (`PASS_NOMINAL` on a defective part)** is safety-critical and must be bounded with finite-sample guarantees.
- **Selective Abstention (`ABSTAIN_HUMAN_NDT`)** escalates uncertain or out-of-distribution (OOD) patches to a certified NDT inspector instead of silently passing them.

## Architecture

1. **Panel-disjoint synthetic NDT generator (`synthetic_ndt.py`):**
   - Generates `32x32` grayscale surface patches across `nominal`, `crack`, `porosity`, and `delamination`.
   - Enforces a strict **anti-leakage DQ gate (`verify_disjoint_panels`)** guaranteeing zero `panel_id` overlap across `train`, `cal`, `test_id`, and 4 OOD stress-test splits (`blur`, `illumination`, `rotation`, `combined_ood`).
2. **One-class nominal baseline scorer (`detector.py`):**
   - Fits strictly on nominal `train` patches (no calibration/test leakage) using 4 inspectable physical features (`dark_tail`, `max_grad`, `block_contrast`, `global_std`).
3. **Split-conformal triage & fail-closed abstention (`conformal.py`):**
   - Calibrates `tau_low` (lower finite-sample quantile on `cal` defects at `alpha_fn`) and `tau_high` (upper quantile on `cal` nominal patches at `alpha_fp`).
   - Fails closed (`ABSTAIN_HUMAN_NDT`, never `PASS_NOMINAL`) when calibration defect count is below `min_cal_defects`, when distributions overlap (`tau_low >= tau_high`), or on any non-finite score.
   - Reports exact **95% Wilson score confidence intervals** on FN and FP rates.

## Edge distillation & int8 (PTQ vs QAT)

**Résultats en attente d'un créneau de test.** No distillation, quantization or latency results are reported here yet.

`src/aero_ndt_eval/distill.py` implements a seeded, standard-library-only pipeline:

- **Teacher:** a small, locally trained MLP on pooled 16x16 pixels and the four physical features. The teacher is **not a foundation model**. The existing nominal baseline can optionally be used as the teacher with `--teacher baseline`.
- **Student:** a smaller MLP on pooled 8x8 pixels, trained with a weighted combination of temperature-scaled KL divergence from the teacher's soft labels and hard-label binary cross-entropy (`--distill-alpha`, `--temperature`).
- **INT8:** symmetric per-tensor quantization of weights and activations; biases remain float32. PTQ uses min/max or percentile activation calibration on training data. QAT starts from the same student and performs a short fine-tuning with fake quantization and a straight-through estimator.
- **Conformal triage:** each model is recalibrated independently on the held-out `cal` split using `conformal.py`. The fail-closed gate remains active, including abstention for non-finite scores.

All data are **100% synthetic**. The original training split contains nominal patches only, so this pipeline generates additional synthetic defective training patches on panels disjoint from calibration and test panels. No embedded hardware has been tested. Latency is measured with `time.perf_counter` in pure Python on CPU and is not representative of an NPU, Jetson, or an optimized inference runtime. Int8 storage is smaller, but pure-Python int8 execution is not necessarily faster.

```bash
aero-ndt-distill --seed 20261226 --distill-alpha 0.7 --temperature 2.0 \
  --quant-method minmax --out-json /tmp/edge-distill.json --out-md /tmp/edge-distill.md
# Alternative activation calibration: --quant-method percentile --percentile 99.5
# Reduced budget: --quick
# Without installing: PYTHONPATH=src python -m aero_ndt_eval.distill ...
```

Open `demo/edge-distill-explorer.html` directly in a browser and load the exported JSON.
The page works offline and lets you change the conformal risk levels using the exported scores.
Before any measured results are loaded, it displays an **exemple illustratif, non mesuré**, whose values are invented.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
aero-ndt-eval --seed 20261226 --enforce-gate --out-json /tmp/ndt-audit.json --out-md /tmp/ndt-audit.md
```
