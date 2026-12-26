# Aerospace NDT Conformal Anomaly Evaluation Report

- **Data provenance:** 100% synthetic (`seed=20261226`, `dataset_sha256=561fec347216...`)
- **Hardware:** CPU (`x86_64`, Python `3.13.5`)
- **Conformal config:** `alpha_fn=0.05`, `alpha_fp=0.05`, `n_cal_defects=90`, `auto_pass_enabled=True`
- **CI safety gate:** `PASS`

| Split | n | Defects | FN | FN rate (95% Wilson CI) | FP rate | Abstention | Safe defect recall |
|---|---:|---:|---:|---|---:|---:|---:|
| `test_id` | 170 | 90 | 0 | 0.0000 [0.0000, 0.0409] | 0.0000 | 0.0176 | 1.0000 |
| `test_ood_blur` | 170 | 90 | 0 | 0.0000 [0.0000, 0.0409] | 0.0000 | 0.2706 | 1.0000 |
| `test_ood_illumination` | 170 | 90 | 0 | 0.0000 [0.0000, 0.0409] | 0.0000 | 0.4529 | 1.0000 |
| `test_ood_rotation` | 170 | 90 | 0 | 0.0000 [0.0000, 0.0409] | 0.0000 | 0.0235 | 1.0000 |
| `test_ood_combined` | 170 | 90 | 0 | 0.0000 [0.0000, 0.0409] | 0.0000 | 0.6647 | 1.0000 |
