"""Tests for the offline interactive NDT inspection station export."""

from __future__ import annotations

import base64
import json

from aero_ndt_eval.conformal import calibrate_split_conformal, decide_triage
from aero_ndt_eval.detector import NominalBaselineDetector
from aero_ndt_eval.inspection_station import (
    CONDITIONS,
    DATA_MARKER,
    build_station_payload,
    render_station_html,
)
from aero_ndt_eval.synthetic_ndt import build_disjoint_dataset


def _embedded(html: str) -> dict:
    start = html.index('<script id="ndt-data"')
    start = html.index(">", start) + 1
    end = html.index("</script>", start)
    return json.loads(html[start:end].replace("<\\/", "</"))


def test_payload_matches_benchmark_pipeline() -> None:
    payload = build_station_payload()
    assert payload["synthetic_only"] is True
    splits = build_disjoint_dataset(seed=payload["seed"])
    detector = NominalBaselineDetector().fit(splits["train"])
    thresholds = calibrate_split_conformal(
        detector.score_many(splits["cal"]), [s.is_defect for s in splits["cal"]]
    )
    assert payload["default_thresholds"] == thresholds.to_dict()
    assert len(payload["calibration"]) == len(splits["cal"])
    for split in CONDITIONS:
        zones = payload["conditions"][split]["zones"]
        assert [z["id"] for z in zones] == [s.sample_id for s in splits[split]]
        for zone, sample in zip(zones, splits[split]):
            assert zone["score"] == detector.score_patch(sample)
            assert zone["decision"] == decide_triage(zone["score"], thresholds)
            assert len(base64.b64decode(zone["px"])) == payload["patch_size"] ** 2


def test_parts_cover_every_zone_once() -> None:
    payload = build_station_payload()
    for cond in payload["conditions"].values():
        in_parts = [zid for part in cond["parts"] for zid in part["zones"]]
        assert sorted(in_parts) == sorted(z["id"] for z in cond["zones"])
        assert len(in_parts) == len(set(in_parts))


def test_rendered_html_is_deterministic_and_self_contained() -> None:
    payload = build_station_payload()
    html = render_station_html(payload)
    assert html == render_station_html(build_station_payload())
    assert DATA_MARKER not in html
    assert _embedded(html)["dataset_fingerprint_sha256"] == payload["dataset_fingerprint_sha256"]
    assert "http://" not in html and "https://" not in html
