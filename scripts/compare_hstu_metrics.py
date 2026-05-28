#!/usr/bin/env python3
"""Compare HSTU eval metrics from a training log against upstream-reported numbers.

Parses lines like `Eval metrics: {'HR@10': 0.30..., 'HR@50': ..., 'NDCG@10': ..., 'MRR': ..., 'num_users': ...}`
emitted by `DistTrainer._log_eval_metrics`. Uses the LAST such line in the log
(i.e., the final eval after training completes).

Upstream-reported metrics (verified 04/15/2024, from meta-recsys/generative-recommenders README):
  ml-1m:  HR@10=0.3097, HR@50=0.5754, NDCG@10=0.1720
  ml-20m: HR@10=0.3273, HR@50=0.5889, NDCG@10=0.1895
"""
from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

UPSTREAM = {
    "ml-1m": {
        "HR@10": 0.3097, "HR@50": 0.5754, "HR@200": 0.7716,
        "NDCG@10": 0.1720, "NDCG@50": 0.2307, "NDCG@200": 0.2606,
    },
    "ml-20m": {
        "HR@10": 0.3273, "HR@50": 0.5889, "HR@200": 0.7952,
        "NDCG@10": 0.1895, "NDCG@50": 0.2473, "NDCG@200": 0.2787,
    },
}

# Acceptance: each tracked metric within this absolute tolerance of upstream.
ABS_TOL = 0.01

_LINE_RE = re.compile(r"Eval metrics:\s*(\{.*\})")


def parse_last_metrics(log_path: Path) -> dict:
    last = None
    with log_path.open("r", errors="replace") as f:
        for line in f:
            m = _LINE_RE.search(line)
            if m:
                last = m.group(1)
    if last is None:
        raise SystemExit(f"No 'Eval metrics: {{...}}' line found in {log_path}")
    try:
        return ast.literal_eval(last)
    except (ValueError, SyntaxError) as e:
        raise SystemExit(f"Failed to parse metrics dict {last!r}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--dataset", required=True, choices=sorted(UPSTREAM.keys()))
    ap.add_argument("--abs-tol", type=float, default=ABS_TOL)
    args = ap.parse_args()

    got = parse_last_metrics(args.log)
    ref = UPSTREAM[args.dataset]

    print(f"Dataset: {args.dataset}")
    print(f"Log:     {args.log}")
    print(f"Tol:     {args.abs_tol:.4f} (absolute)")
    print(f"Eval over {int(got.get('num_users', 0))} users")
    print()
    print(f"{'metric':<10} {'got':>10} {'upstream':>10} {'abs_delta':>11} {'rel_%':>8}  status")
    print("-" * 60)

    all_pass = True
    for metric, ref_val in ref.items():
        if metric not in got:
            print(f"{metric:<10} {'MISSING':>10}")
            all_pass = False
            continue
        val = float(got[metric])
        delta = val - ref_val
        rel = 100.0 * delta / ref_val if ref_val else 0.0
        ok = abs(delta) <= args.abs_tol
        all_pass = all_pass and ok
        status = "PASS" if ok else "FAIL"
        print(f"{metric:<10} {val:>10.4f} {ref_val:>10.4f} {delta:>+11.4f} {rel:>+7.2f}%  {status}")

    if "MRR" in got:
        print(f"{'MRR':<10} {float(got['MRR']):>10.4f} {'(no ref)':>10}")

    print()
    if all_pass:
        print(f"OK: all tracked metrics within {args.abs_tol:.4f} absolute of upstream.")
        return 0
    print(f"FAIL: at least one metric exceeds {args.abs_tol:.4f} absolute tolerance.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
