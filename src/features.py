import numpy as np
import pandas as pd

WEATHER_RAW = ["temp", "hum", "windspeed", "weathersit"]
ALL_WEATHER = WEATHER_RAW + ["atemp"]


def build_features(df, weather_mode="proxy", lags=(24, 48, 168), noise_mult=0.0, seed=0):
    """Leakage-safe features. Forecast is issued at MIDNIGHT of day D.

    Every row's features only use information from before that row's day starts,
    EXCEPT weather_mode 'oracle'/'noisy', which are diagnostics only.

    weather_mode:
      none   - no weather at all
      proxy  - yesterday's daily mean weather (what an operator really has at midnight)
      oracle - the actual weather of the day (NOT available in reality; upper bound)
      noisy  - actual weather + day-level random error (simulates an imperfect forecast)
    """
    assert min(lags) >= 24, "lags < 24h are not known at midnight"
    day = df.index.normalize()
    X = pd.DataFrame(index=df.index)

    # --- calendar: known in advance ---
    X["hr"] = df.index.hour
    X["weekday"] = df.index.weekday
    X["workingday"] = df["workingday"]
    X["holiday"] = df["holiday"]
    X["mnth"] = df.index.month
    X["season"] = df["season"]

    # --- past demand: only values that end before midnight ---
    for L in lags:
        X[f"lag_{L}"] = df["cnt"].shift(L)
    X["same_hr_4w"] = pd.concat([df["cnt"].shift(168 * k) for k in range(1, 5)], axis=1).mean(axis=1)
    daily = df["cnt"].resample("D").mean()
    X["level_7d"] = daily.rolling(7, min_periods=7).mean().shift(1).reindex(day).values
    X["yday_mean"] = daily.shift(1).reindex(day).values

    # --- weather ---
    if weather_mode == "proxy":
        dw = df[WEATHER_RAW].groupby(day).mean().shift(1)  # yesterday's daily mean
        for c in WEATHER_RAW:
            X[f"prev_{c}"] = dw[c].reindex(day).values
    elif weather_mode in ("oracle", "noisy"):
        W = df[WEATHER_RAW].copy()
        if weather_mode == "noisy":
            rng = np.random.default_rng(seed)
            codes = pd.factorize(day)[0]
            nd = codes.max() + 1
            dn = lambda sd: rng.normal(0, sd, nd)[codes]  # same error for the whole day
            W["temp"] = W["temp"] + dn(0.05 * noise_mult)          # 0.05 ~ 2 degC
            W["hum"] = (W["hum"] + dn(0.07 * noise_mult)).clip(0, 1)
            W["windspeed"] = (W["windspeed"] + dn(0.05 * noise_mult)).clip(0, 1)
            W["weathersit"] = (W["weathersit"] + dn(0.4 * noise_mult)).round().clip(1, 4)
        for c in WEATHER_RAW:
            X[c] = W[c]
    elif weather_mode != "none":
        raise ValueError(weather_mode)
    return X


def leakage_check(df, day, **kw):
    """Blank out all demand+weather from `day` onwards, rebuild features, and compare
    the features of `day`. Returns the list of columns that CHANGED (= leaking).
    Empty list = clean. For 'oracle' it should list the weather columns (proves the test works)."""
    day = pd.Timestamp(day)
    full = build_features(df, **kw)
    cut = df.copy()
    cut.loc[cut.index >= day, ["cnt"] + ALL_WEATHER] = np.nan
    part = build_features(cut, **kw)
    idx = pd.date_range(day, periods=24, freq="h")
    a, b = full.loc[idx], part.loc[idx]
    return [c for c in a.columns if not np.allclose(a[c], b[c], equal_nan=True)]