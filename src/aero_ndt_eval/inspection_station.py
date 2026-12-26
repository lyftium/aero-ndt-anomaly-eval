"""Build the offline interactive NDT inspection station (single HTML file).

The station reuses the benchmark pipeline unchanged: the same panel-disjoint
synthetic dataset, the same nominal-baseline scorer fitted on the train split
only, and the same split-conformal calibration on the calibration split. It
exports, for every calibration and test patch, the pixels, the four inspection
features, the per-feature positive z-scores and the anomaly score, plus the
fitted baseline and the default conformal thresholds.

Everything the browser shows is computed from these exported values or
recomputed from the calibration scores with the same split-conformal rule.
No metric is hard-coded. All patches are procedurally generated (synthetic).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .conformal import calibrate_split_conformal, decide_triage
from .detector import FEATURE_NAMES, NominalBaselineDetector, extract_patch_features
from .synthetic_ndt import SamplePatch, build_disjoint_dataset, dataset_fingerprint

TEMPLATE_PATH = Path(__file__).resolve().parent / "station" / "inspection_station.template.html"
DATA_MARKER = "/*__NDT_STATION_DATA__*/"

CONDITIONS: Dict[str, Dict[str, str]] = {
    "test_id": {"label": "Nominal acquisition", "label_fr": "Acquisition nominale"},
    "test_ood_blur": {"label": "Blur (OOD)", "label_fr": "Flou (hors distribution)"},
    "test_ood_illumination": {"label": "Illumination shift (OOD)", "label_fr": "Éclairage modifié (hors distribution)"},
    "test_ood_rotation": {"label": "Rotation (OOD)", "label_fr": "Rotation (hors distribution)"},
    "test_ood_combined": {
        "label": "Blur + illumination + rotation (OOD)",
        "label_fr": "Flou + éclairage + rotation (hors distribution)",
    },
}

TILES_PER_PART = 16
TILES_PER_ROW = 4


def _encode_pixels(pixels: Sequence[Sequence[float]]) -> str:
    raw = bytes(max(0, min(255, int(round(v * 255.0)))) for row in pixels for v in row)
    return base64.b64encode(raw).decode("ascii")


def _zone_record(
    sample: SamplePatch,
    detector: NominalBaselineDetector,
    means: Sequence[float],
    stds: Sequence[float],
) -> Dict[str, Any]:
    feats = extract_patch_features(sample.pixels)
    z_pos = [round(max(0.0, (x - mu) / sd), 4) for x, mu, sd in zip(feats, means, stds)]
    return {
        "id": sample.sample_id,
        "panel": sample.panel_id,
        "label": sample.label,
        "defect": sample.is_defect,
        "severity": sample.severity,
        "score": detector.score_patch(sample),
        "features": [round(v, 5) for v in feats],
        "z": z_pos,
        "px": _encode_pixels(sample.pixels),
    }


def _assemble_parts(split: str, zones: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = []
    prefix = split.replace("test_", "").upper().replace("_", "-")
    for start in range(0, len(zones), TILES_PER_PART):
        chunk = zones[start : start + TILES_PER_PART]
        parts.append(
            {
                "part_id": f"{prefix}-{len(parts) + 1:02d}",
                "rows": math.ceil(len(chunk) / TILES_PER_ROW),
                "cols": TILES_PER_ROW,
                "zones": [z["id"] for z in chunk],
            }
        )
    return parts


def build_station_payload(
    seed: int = 20261226,
    alpha_fn: float = 0.05,
    alpha_fp: float = 0.05,
) -> Dict[str, Any]:
    """Run the benchmark pipeline and return the data embedded in the station."""
    splits = build_disjoint_dataset(seed=seed)
    detector = NominalBaselineDetector().fit(splits["train"])
    summary = detector.summary()
    means = [summary[name]["mean"] for name in FEATURE_NAMES]
    stds = [summary[name]["std"] for name in FEATURE_NAMES]

    cal_scores = detector.score_many(splits["cal"])
    cal_labels = [s.is_defect for s in splits["cal"]]
    thresholds = calibrate_split_conformal(cal_scores, cal_labels, alpha_fn=alpha_fn, alpha_fp=alpha_fp)

    conditions: Dict[str, Any] = {}
    for split, names in CONDITIONS.items():
        zones = [_zone_record(s, detector, means, stds) for s in splits[split]]
        for zone in zones:
            zone["decision"] = decide_triage(zone["score"], thresholds)
        conditions[split] = {
            **names,
            "zones": zones,
            "parts": _assemble_parts(split, zones),
        }

    return {
        "schema_version": "aero-ndt-station.v1",
        "synthetic_only": True,
        "seed": seed,
        "dataset_fingerprint_sha256": dataset_fingerprint(splits),
        "patch_size": len(splits["train"][0].pixels),
        "feature_names": list(FEATURE_NAMES),
        "baseline": summary,
        "train_nominal_count": len(splits["train"]),
        "calibration": [
            {"score": s, "defect": d, "label": sample.label}
            for s, d, sample in zip(cal_scores, cal_labels, splits["cal"])
        ],
        "default_alpha_fn": alpha_fn,
        "default_alpha_fp": alpha_fp,
        "default_thresholds": thresholds.to_dict(),
        "conditions": conditions,
    }


def render_station_html(payload: Dict[str, Any], template: str | None = None) -> str:
    """Inline the payload into the station template."""
    html = template if template is not None else TEMPLATE_PATH.read_text(encoding="utf-8")
    if html.count(DATA_MARKER) != 1:
        raise ValueError("station template must contain exactly one data marker")
    data = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    # Keep the JSON from terminating the surrounding <script> element.
    data = data.replace("</", "<\\/")
    return html.replace(DATA_MARKER, data)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the offline NDT inspection station as one HTML file.")
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--alpha-fn", type=float, default=0.05)
    parser.add_argument("--alpha-fp", type=float, default=0.05)
    parser.add_argument("--out", type=Path, default=Path("demo/ndt-inspection-station.html"))
    args = parser.parse_args(argv)
    payload = build_station_payload(seed=args.seed, alpha_fn=args.alpha_fn, alpha_fp=args.alpha_fp)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_station_html(payload), encoding="utf-8")
    n_zones = sum(len(c["zones"]) for c in payload["conditions"].values())
    print(f"wrote {args.out} ({n_zones} synthetic test zones, {len(payload['calibration'])} calibration patches)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
