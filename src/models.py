import logging
import numpy as np
import pandas as pd
import lightgbm as lgb
from src.features import build_features


def day_index(day):
    return pd.date_range(pd.Timestamp(day), periods=24, freq="h")


# ---------- 1. Baseline: same hour last week ----------
class SeasonalNaive:
    name = "seasonal_naive"

    def predict(self, df, day):
        return df["cnt"].shift(168).reindex(day_index(day)).to_numpy()


# ---------- 2. LightGBM ----------
class LGBMForecaster:
    name = "lightgbm"

    def __init__(self, X, y, window_days=365, target="ratio", retrain_every=7, **params):
        self.X, self.y = X, y
        self.window_days, self.target, self.retrain_every = window_days, target, retrain_every
        self.params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31,
                           min_child_samples=20, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, random_state=0, verbose=-1)
        self.params.update(params)
        self.model, self.fit_day = None, None

    def _to_target(self, y, lvl):
        if self.target == "log":
            return np.log1p(y)
        if self.target == "ratio":      # demand relative to recent level -> handles growth
            return y / (lvl + 1)
        return y

    def _from_target(self, p, lvl):
        if self.target == "log":
            p = np.expm1(p)
        elif self.target == "ratio":
            p = p * (lvl + 1)
        return np.clip(p, 0, None)

    def fit(self, day):
        day = pd.Timestamp(day)
        lo = day - pd.Timedelta(days=self.window_days) if self.window_days else self.X.index.min()
        m = (self.X.index >= lo) & (self.X.index < day)      # strictly before the forecast day
        Xt, yt = self.X[m], self.y[m]
        ok = Xt.notna().all(axis=1)
        Xt, yt = Xt[ok], yt[ok]
        self.model = lgb.LGBMRegressor(**self.params).fit(
            Xt, self._to_target(yt.to_numpy(), Xt["level_7d"].to_numpy()))
        self.fit_day = day

    def predict(self, df, day):
        day = pd.Timestamp(day)
        if self.model is None or (day - self.fit_day).days >= self.retrain_every:
            self.fit(day)
        Xd = self.X.loc[day_index(day)]
        return self._from_target(self.model.predict(Xd), Xd["level_7d"].to_numpy())


DEFAULT_CFG = dict(weather_mode="proxy", lags=(24, 48, 168), window_days=365,
                   target="ratio", num_leaves=31, learning_rate=0.05,
                   noise_mult=0.0, retrain_every=7)


def make_lgbm(df, **overrides):
    cfg = {**DEFAULT_CFG, **overrides}
    X = build_features(df, cfg["weather_mode"], tuple(cfg["lags"]), cfg["noise_mult"])
    return LGBMForecaster(X, df["cnt"], window_days=cfg["window_days"], target=cfg["target"],
                          retrain_every=cfg["retrain_every"],
                          num_leaves=cfg["num_leaves"], learning_rate=cfg["learning_rate"])


# ---------- 3. Prophet (classical time-series, calendar only) ----------
class ProphetForecaster:
    name = "prophet"

    def __init__(self, window_days=None, retrain_every=7,
                 changepoint_prior_scale=0.05, seasonality_mode="additive"):
        self.window_days, self.retrain_every = window_days, retrain_every
        self.cps, self.mode = changepoint_prior_scale, seasonality_mode
        self.model, self.fit_day = None, None

    @staticmethod
    def _frame(d, with_y):
        f = pd.DataFrame({"ds": d.index,
                          "is_workday": (d["workingday"] == 1).to_numpy(),
                          "is_off": (d["workingday"] == 0).to_numpy(),
                          "holiday": d["holiday"].to_numpy()})
        if with_y:
            f["y"] = d["cnt"].to_numpy()
        return f

    def fit(self, df, day):
        from prophet import Prophet
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
        day = pd.Timestamp(day)
        tr = df[df.index < day]
        if self.window_days:
            tr = tr[tr.index >= day - pd.Timedelta(days=self.window_days)]
        m = Prophet(daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=True,
                    changepoint_prior_scale=self.cps, seasonality_mode=self.mode)
        # separate daily shapes for working days vs days off
        m.add_seasonality("daily_work", period=1, fourier_order=10, condition_name="is_workday")
        m.add_seasonality("daily_off", period=1, fourier_order=10, condition_name="is_off")
        m.add_regressor("holiday")
        m.fit(self._frame(tr, True))
        self.model, self.fit_day = m, day

    def predict(self, df, day):
        day = pd.Timestamp(day)
        if self.model is None or (day - self.fit_day).days >= self.retrain_every:
            self.fit(df, day)
        fut = self._frame(df.loc[day_index(day)], False)   # calendar only, known in advance
        return np.clip(self.model.predict(fut)["yhat"].to_numpy(), 0, None)