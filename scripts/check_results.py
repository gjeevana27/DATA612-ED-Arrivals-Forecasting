"""Compare a pipeline run with the numbers in our report.

Usage:
    python scripts/check_results.py --out outputs/full_run [--quick]

Baselines are deterministic (NumPy least squares and averages), so they must match
the report to 3 decimals. The deep models depend on the GPU, TensorFlow version and
cuDNN kernels, so they are checked within a small tolerance. In --quick mode the deep
models are trained for only 2 epochs, so we only check that their results exist.
"""
import argparse
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["MAE", "RMSE", "MAE busy", "MAE holiday"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output folder of the pipeline run")
    ap.add_argument("--quick", action="store_true", help="smoke-test run: only check baselines")
    args = ap.parse_args()

    exp = json.load(open(os.path.join(HERE, "..", "expected_results.json")))
    tol = exp["tolerance"]
    res = os.path.join(args.out, "results")
    failures = 0

    def check(label, got, want, t):
        nonlocal failures
        ok = abs(got - want) <= t + 1e-9
        failures += not ok
        print(f"  {'PASS' if ok else 'FAIL'}  {label:48s} got {got:.3f}  report {want:.3f}  (tol {t})")

    print("\nBaselines on the test set (must match the report):")
    table = pd.read_csv(os.path.join(res, "test_results_table.csv"), index_col=0)
    for name, vals in exp["baselines_test"].items():
        for c in COLS:
            check(f"{name} | {c}", float(table.loc[name, c]), vals[c], tol["baselines"])

    log = pd.read_csv(os.path.join(res, "test_results.csv"))
    print("\nDeep models on the test set (mean over seeds 0, 1, 2):")
    for model, vals in exp["deep_test_per_seed_mean"].items():
        rows = log[log["name"] == f"{model} | FINAL | test"]
        if len(rows) != 3:
            print(f"  FAIL  {model}: expected 3 seeds in the test log, found {len(rows)}")
            failures += 1
            continue
        if args.quick:
            print(f"  ok    {model}: 3 seeds trained and scored (quick mode, MAE {rows['MAE'].mean():.3f}, not compared)")
            continue
        for c in COLS:
            t = tol["deep_MAE_RMSE"] if c in ("MAE", "RMSE") else tol["deep_subgroups"]
            check(f"{model} | {c}", float(rows[c].mean()), vals[c], t)

    print()
    if failures:
        print(f"{failures} check(s) failed")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
