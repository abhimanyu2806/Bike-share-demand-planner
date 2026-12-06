from pathlib import Path
import pandas as pd

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "hour.csv"
TEST_DAYS = 28

DAY_COLS = ["season", "yr", "mnth", "holiday", "weekday", "workingday"]
WEATHER_COLS = ["weathersit", "temp", "atemp", "hum", "windspeed"]


def load_data(path=RAW_PATH):
    """Load hour.csv onto a complete hourly grid.

    - Builds a proper timestamp index.
    - Inserts rows for missing hours (the raw file skips some).
    - Missing hours get cnt = 0 and a was_missing flag.
    - Drops casual/registered: they sum to cnt, so they leak the target.
    """
    df = pd.read_csv(path, parse_dates=["dteday"])
    df["ts"] = df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
    df = df.set_index("ts").sort_index()

    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h", name="ts")
    df = df.reindex(full_idx)

    df["was_missing"] = df["cnt"].isna().astype(int)

    df["hr"] = df.index.hour
    df["dteday"] = df.index.normalize()
    df[DAY_COLS] = df.groupby("dteday")[DAY_COLS].transform("first")
    df[WEATHER_COLS] = df[WEATHER_COLS].ffill()

    df["cnt"] = df["cnt"].fillna(0)
    df = df.drop(columns=["instant", "casual", "registered"], errors="ignore")
    return df


def split_data(df, test_days=TEST_DAYS):
    """Last `test_days` full days = test. Everything before = train/tuning."""
    test_start = df.index.max().normalize() - pd.Timedelta(days=test_days - 1)
    train = df[df.index < test_start]
    test = df[df.index >= test_start]
    return train, test, test_start