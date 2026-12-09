"""How much error is unavoidable? A Poisson noise-floor check (Section 6.7 of the report).

If hourly arrivals are Poisson around their true rate, even a model that knew the
rate exactly would still have MAE = E|Y - rate| and RMSE = sqrt(mean rate). We use the
training hour x weekday profile as the rate and score the same 6,055 test windows the
notebook uses. We also check the Poisson assumption: the variance of the residuals
around the profile should be close to the mean.

Usage:
    python scripts/noise_floor.py [--data data/uihc_ed_arrivals.csv] [--out results/noise_floor.txt]
"""
import argparse
import os
from math import lgamma

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
HORIZON, MAX_L = 24, 168


def poisson_mae(rate, kmax=80):
    k = np.arange(kmax)
    logp = k * np.log(rate) - rate - np.array([lgamma(i + 1) for i in k])
    return float((np.exp(logp) * np.abs(k - rate)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "..", "data", "uihc_ed_arrivals.csv"))
    ap.add_argument("--out", default=None, help="optional text file to save the result")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    df["timestamp"] = pd.to_datetime(df["Date"]) + pd.to_timedelta(df["Hour"].astype(int), unit="h")
    df = df.sort_values("timestamp").reset_index(drop=True)

    # same chronological 70/15/15 split and test windows as the notebook
    n = len(df)
    a, b = int(n * 0.70), int(n * 0.85)
    how = (df["timestamp"].dt.day_of_week * 24 + df["timestamp"].dt.hour).to_numpy()
    y = df["Arrivals"].to_numpy(float)
    profile = pd.Series(y[:a]).groupby(how[:a]).mean().reindex(range(168)).to_numpy()

    t0 = np.arange(b + MAX_L, n - HORIZON + 1)
    idx = t0[:, None] + np.arange(HORIZON)[None, :]
    rate, y_test = profile[how[idx]], y[idx]

    resid_tr = y[:a] - profile[how[:a]]
    rates, inv = np.unique(rate, return_inverse=True)
    floor_mae = float(np.array([poisson_mae(r) for r in rates])[inv].mean())

    lines = [
        f"test windows: {len(t0)}",
        f"training residual variance / mean (1 = Poisson): {resid_tr.var() / y[:a].mean():.3f}",
        f"test residual variance / mean (1 = Poisson):     {(y_test - rate).var() / y_test.mean():.3f}",
        f"Poisson noise floor on the test set: MAE {floor_mae:.3f}, RMSE {np.sqrt(rate.mean()):.3f}",
        f"hour x weekday mean on the test set: MAE {np.abs(y_test - rate).mean():.3f}, "
        f"RMSE {np.sqrt(((y_test - rate) ** 2).mean()):.3f}",
    ]
    print("\n".join(lines))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
