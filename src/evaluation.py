import numpy as np
import pandas as pd


def mae(a, p):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(p))))


def rmse(a, p):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(p)) ** 2)))


def summarize(pred_df):
    """pred_df columns: ts, pred, actual."""
    d = pred_df.dropna(subset=["pred"]).copy()
    d["day"] = d["ts"].dt.normalize()
    err = d["actual"] - d["pred"]                      # positive = under-forecast
    top_a = d.groupby("day")["actual"].rank(method="first", ascending=False) <= 3
    top_p = d.groupby("day")["pred"].rank(method="first", ascending=False) <= 3
    return {
        "MAE": mae(d.actual, d.pred),
        "RMSE": rmse(d.actual, d.pred),
        "peak_MAE": mae(d.actual[top_a], d.pred[top_a]),          # error at the 3 busiest hours
        "under_MAE": float(err.clip(lower=0).mean()),             # empty-station risk
        "over_MAE": float((-err).clip(lower=0).mean()),
        "peak_hit_rate": float((top_a & top_p).sum() / top_a.sum()),  # predicted top-3 hours that were truly top-3
    }