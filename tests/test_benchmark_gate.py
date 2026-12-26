"""End-to-end deterministic benchmark and CI safety-gate tests."""

from __future__ import annotations

import json
from pathlib import Path

from aero_ndt_eval.benchmark import render_markdown_report, run_benchmark
from aero_ndt_eval.cli import main


def test_benchmark_gate_passes_and_is_reproducible() -> None:
    r1 = run_benchmark(seed=20261226)
    r2 = run_benchmark(seed=20261226)
    assert r1["dataset_fingerprint_sha256"] == r2["dataset_fingerprint_sha256"]
    assert r1["metrics"] == r2["metrics"]
    assert r1["ci_gate"]["passed"] is True
    assert r1["metrics"]["test_id"]["fn_rate"] <= 0.08
    md = render_markdown_report(r1)
    assert "test_ood_combined" in md


def test_cli_writes_json_and_markdown(tmp_path: Path) -> None:
    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    rc = main(["--seed", "20261226", "--out-json", str(out_json), "--out-md", str(out_md), "--enforce-gate"])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["synthetic_only"] is True
    assert out_md.read_text(encoding="utf-8").startswith("# Aerospace NDT")
