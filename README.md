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

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
aero-ndt-eval --seed 20261226 --enforce-gate --out-json /tmp/ndt-audit.json --out-md /tmp/ndt-audit.md
```
