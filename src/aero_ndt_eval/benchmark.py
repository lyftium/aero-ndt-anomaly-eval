"""End-to-end deterministic NDT benchmark runner, Markdown/JSON report, and CI gate."""

from __future__ import annotations

import platform
import time
from typing import Any, Dict, List

from .conformal import calibrate_split_conformal, evaluate_split
from .detector import NominalBaselineDetector
from .synthetic_ndt import build_disjoint_dataset, dataset_fingerprint


def run_benchmark(
    seed: int = 20261226,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.05,
    max_id_fn_rate: float = 0.08,
    max_ood_fn_rate: float = 0.15,
) -> Dict[str, Any]:
    """Run the full synthetic NDT benchmark and return a deterministic audit payload."""
    t0 = time.perf_counter()
    splits = build_disjoint_dataset(seed=seed)
    fp = dataset_fingerprint(splits)

    detector = NominalBaselineDetector().fit(splits["train"])
    cal_scores = detector.score_many(splits["cal"])
    cal_labels = [s.is_defect for s in splits["cal"]]
    thresholds = calibrate_split_conformal(
        cal_scores,
        cal_labels,
        alpha_fn=alpha_fn,
        alpha_fp=alpha_fp,
    )

    eval_splits = [
        "test_id",
        "test_ood_blur",
        "test_ood_illumination",
        "test_ood_rotation",
        "test_ood_combined",
    ]
    results: Dict[str, Dict[str, Any]] = {}
    for name in eval_splits:
        scores = detector.score_many(splits[name])
        labels = [s.is_defect for s in splits[name]]
        results[name] = evaluate_split(name, scores, labels, thresholds).to_dict()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    gate_checks: List[Dict[str, Any]] = []
    id_fn = results["test_id"]["fn_rate"]
    gate_checks.append(
        {
            "check": "id_fn_rate_within_budget",
            "value": id_fn,
            "limit": max_id_fn_rate,
            "passed": id_fn <= max_id_fn_rate,
        }
    )
    for ood_name in eval_splits[1:]:
        ood_fn = results[ood_name]["fn_rate"]
        gate_checks.append(
            {
                "check": f"{ood_name}_fn_rate_within_budget",
                "value": ood_fn,
                "limit": max_ood_fn_rate,
                "passed": ood_fn <= max_ood_fn_rate,
            }
        )

    gate_passed = all(c["passed"] for c in gate_checks)

    return {
        "schema_version": "aero-ndt-eval.v1",
        "synthetic_only": True,
        "seed": seed,
        "dataset_fingerprint_sha256": fp,
        "hardware": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "device": "cpu",
        },
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "detector_baseline": detector.summary(),
        "conformal": thresholds.to_dict(),
        "metrics": results,
        "ci_gate": {
            "passed": gate_passed,
            "checks": gate_checks,
        },
        "runtime_ms": elapsed_ms,
    }


def render_markdown_report(payload: Dict[str, Any]) -> str:
    """Render a deterministic Markdown audit report from a benchmark payload."""
    lines = [
        "# Aerospace NDT Conformal Anomaly Evaluation Report",
        "",
        f"- **Data provenance:** 100% synthetic (`seed={payload['seed']}`, `dataset_sha256={payload['dataset_fingerprint_sha256'][:12]}...`)",
        f"- **Hardware:** CPU (`{payload['hardware']['machine']}`, Python `{payload['hardware']['python']}`)",
        f"- **Conformal config:** `alpha_fn={payload['conformal']['alpha_fn']}`, `alpha_fp={payload['conformal']['alpha_fp']}`, "
        f"`n_cal_defects={payload['conformal']['n_cal_defects']}`, `auto_pass_enabled={payload['conformal']['auto_pass_enabled']}`",
        f"- **CI safety gate:** `{'PASS' if payload['ci_gate']['passed'] else 'FAIL'}`",
        "",
        "| Split | n | Defects | FN | FN rate (95% Wilson CI) | FP rate | Abstention | Safe defect recall |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for name, m in payload["metrics"].items():
        lo, hi = m["fn_rate_ci95"]
        lines.append(
            f"| `{name}` | {m['n_total']} | {m['n_defects']} | {m['false_negatives']} | "
            f"{m['fn_rate']:.4f} [{lo:.4f}, {hi:.4f}] | {m['fp_rate']:.4f} | "
            f"{m['abstention_rate']:.4f} | {m['defect_recall_incl_abstain']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)
