"""CLI entrypoint for deterministic NDT conformal benchmark and CI gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .benchmark import render_markdown_report, run_benchmark


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthetic aerospace NDT conformal anomaly evaluator")
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--alpha-fn", type=float, default=0.05)
    parser.add_argument("--alpha-fp", type=float, default=0.05)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--enforce-gate", action="store_true")
    args = parser.parse_args(argv)

    payload = run_benchmark(seed=args.seed, alpha_fn=args.alpha_fn, alpha_fp=args.alpha_fp)
    md = render_markdown_report(payload)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")

    print(md)
    if args.enforce_gate and not payload["ci_gate"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
