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

## Teacher–student compression & int8 (PTQ vs QAT) — not yet measured

**No results yet.** No compression, quantization or latency results are reported here, and no gain from the teacher–student setup is claimed until a measured run is published.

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
Before any measured results are loaded, it displays an **illustrative example, not measured**, whose values are invented.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
aero-ndt-eval --seed 20261226 --enforce-gate --out-json /tmp/ndt-audit.json --out-md /tmp/ndt-audit.md
```

## Interactive inspection station (offline demo)

`demo/ndt-inspection-station.html` is a single self-contained page that turns the benchmark into an
inspection workflow a reviewer can click through in a browser. Open it directly (no server, no
network, no install). It is generated from the same synthetic dataset, nominal-baseline scorer and
split-conformal calibration as the benchmark:

```bash
aero-ndt-station --seed 20261226 --out demo/ndt-inspection-station.html
# or: PYTHONPATH=src python -m aero_ndt_eval.inspection_station
```

What the station does:

- **Synthetic parts.** Each acquisition condition (nominal, blur, illumination shift, rotation,
  combined OOD) is shown as synthetic parts: 4x4 mosaics of independently generated 32x32
  inspection zones from the panel-disjoint test splits (850 zones in total).
- **Map comparison.** Each part is drawn twice, with a selectable view per side: raw surface,
  per-zone dark-contrast anomaly map (a visualization of pixels darker than the zone median, not a
  segmentation model), zone anomaly score, or triage overlay.
- **Thresholds.** Sliders change the conformal risk levels alpha_FN and alpha_FP. The browser
  recomputes tau_low / tau_high from the exported calibration scores with the same split-conformal
  rule as `conformal.py`, including the fail-closed cases. A comparison alpha shows both triage
  overlays side by side, and the outcome table (counts, FN with 95% Wilson interval, FP) is
  recomputed live on the selected synthetic condition.
- **Zone inspector.** Click a zone to see its surface and anomaly map, score, triage decision and
  the four inspection features with their positive z-scores against the nominal baseline.
- **Human review workflow.** Every zone the model does not auto-pass (reject or abstain) enters a
  review queue, highest score first. In blind mode the synthetic truth stays hidden until the
  reviewer decides: confirm defect, clear as nominal, or request re-inspection, with an optional
  note. Decisions are kept in an audit log (undo supported) that can be exported as JSON or CSV.
- **English / French** interface.

Limits: all patches are procedurally generated, the scorer is a four-feature nominal baseline
(not a trained neural network), and the live counts are demo outputs on synthetic data, not new
benchmark claims. The reference receipt remains `results/ndt_eval_report.md`.
