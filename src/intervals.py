"""Prediction ranges from past forecast errors (split-conformal style), checked for coverage."""
import numpy as np
import pandas as pd
from src.backtest import rolling_forecast

FLOOR = 20.0     # keeps relative errors sane at quiet night hours


def calibrate(model, df, start, n_days=56, alpha=0.2, floor=FLOOR):
    """Run rolling forecasts over `n_days` BEFORE the test period and learn how big the
    (relative) errors usually are.  Returns the (alpha/2, 1-alpha/2) quantiles of
    (actual - forecast) / (forecast + floor)."""
    p, _ = rolling_forecast(model, df, start, n_days)
    s = (p.actual - p.pred) / (p.pred + floor)
    return float(s.quantile(alpha / 2)), float(s.quantile(1 - alpha / 2))


def apply_interval(p, q, floor=FLOOR):
    p = p.copy()
    p["lo"] = np.clip(p.pred + q[0] * (p.pred + floor), 0, None)
    p["hi"] = p.pred + q[1] * (p.pred + floor)
    return p


def coverage(p):
    """Share of hours whose actual value fell inside [lo, hi]."""
    p = p.dropna(subset=["pred"]).copy()
    p["day"] = p.ts.dt.normalize()
    inside = (p.actual >= p.lo) & (p.actual <= p.hi)
    top = p.groupby("day").actual.rank(method="first", ascending=False) <= 3
    return dict(coverage=float(inside.mean()), peak_hour_coverage=float(inside[top].mean()),
                below_range=float((p.actual < p.lo).mean()), above_range=float((p.actual > p.hi).mean()),
                avg_width=float((p.hi - p.lo).mean()))