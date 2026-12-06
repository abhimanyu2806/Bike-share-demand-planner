import time
import pandas as pd
from src.models import day_index


def rolling_forecast(model, df, start, n_days=28):
    """Forecast each day (24h) from its midnight, one day at a time."""
    start = pd.Timestamp(start)
    rows, t0 = [], time.time()
    for k in range(n_days):
        day = start + pd.Timedelta(days=k)
        idx = day_index(day)
        pred = model.predict(df, day)
        rows.append(pd.DataFrame({"ts": idx, "pred": pred,
                                  "actual": df.loc[idx, "cnt"].to_numpy()}))
    return pd.concat(rows, ignore_index=True), time.time() - t0