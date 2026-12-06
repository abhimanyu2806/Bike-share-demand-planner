"""What-if weather scenarios.  HYPOTHETICAL: never the weather of the forecast day.

A second, weather-aware model is trained on days BEFORE the forecast day (their real weather is
history).  For the forecast day we then plug in the operator's imagined weather instead of the
real one, so nothing from the future is used."""
import numpy as np
import pandas as pd
from src.models import make_lgbm, day_index

WEATHER_LABELS = {1: "Clear", 2: "Cloudy / mist", 3: "Light rain or snow"}
C_RANGE = 47.0        # UCI page: temp = (t + 8) / 47.  Approximate; the Readme says /41.


def build_scenario_model(df, cfg, day):
    fc = make_lgbm(df, **{**cfg, "weather_mode": "oracle", "retrain_every": 1})
    fc.fit(day)                                   # uses rows strictly before `day`
    return fc


def scenario_forecast(fc, df, day, weathersit, temp_delta_c=0.0):
    day = pd.Timestamp(day)
    idx = day_index(day)
    past = df[df.index < day]
    recent = past[past.index >= day - pd.Timedelta(days=7)]
    same = past[(past.weathersit == weathersit) & (past.index >= day - pd.Timedelta(days=180))]
    if len(same) < 24:
        same = past[past.weathersit == weathersit]
    X = fc.X.loc[idx].copy()
    X["temp"] = float(np.clip(recent["temp"].mean() + temp_delta_c / C_RANGE, 0, 1))
    X["hum"] = float(same["hum"].mean())
    X["windspeed"] = float(same["windspeed"].mean())
    X["weathersit"] = float(weathersit)
    return fc._from_target(fc.model.predict(X), X["level_7d"].to_numpy(float))