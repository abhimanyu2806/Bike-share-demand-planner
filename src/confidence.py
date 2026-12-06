"""Honest-uncertainty flags. Uses ONLY calendar facts and demand from before the forecast day."""
import pandas as pd

# which earlier days each model leans on for its inputs
REFERENCE_DAYS = {
    "lightgbm":       [(1, "yesterday"), (2, "two days ago"), (7, "the same weekday last week")],
    "seasonal_naive": [(7, "the same weekday last week")],
}
UNUSUAL_PCT = 0.50      # a reference day more than 30% away from normal counts as unusual
ORDER = {"normal": 0, "lower": 1, "low": 2}


def assess(df, day, model_key, ignored=(), unusual_pct=UNUSUAL_PCT):
    day = pd.Timestamp(day)
    daily = df.groupby("dteday").agg(cnt=("cnt", "sum"), holiday=("holiday", "first"),
                                     workingday=("workingday", "first"))
    level, reasons = "normal", []

    def bump(new):
        nonlocal level
        if ORDER[new] > ORDER[level]:
            level = new

    # 1) the day itself is a public holiday (calendar fact, known in advance)
    if daily.loc[day, "holiday"] == 1:
        n_prev = int((daily[daily.index < day].holiday == 1).sum())
        if "type of day" in ignored:
            reasons.append("This is a public holiday and this model ignores holidays completely, "
                           "so a large miss is likely.")
        else:
            reasons.append(f"This is a public holiday. The model has seen only {n_prev} public holidays "
                           "in its history and each one behaves differently from an ordinary day.")
        bump("low")
        # 1b) the next day is a public holiday (calendar fact, known in advance)
    nxt = day + pd.Timedelta(days=1)
    if nxt in daily.index and daily.loc[nxt, "holiday"] == 1:
        reasons.append("Tomorrow is a public holiday. The day before a holiday can behave differently "
                       "from an ordinary day, and the model has only a few examples of it.")
        bump("lower")
    # typical total for each day type from the 8 weeks BEFORE the forecast day
    recent = daily[(daily.index < day) & (daily.index >= day - pd.Timedelta(weeks=8)) & (daily.holiday == 0)]
    typical = recent.groupby("workingday").cnt.median()

    # 2) the days the model copies from were holidays, or unusually quiet/busy
    for lag, label in REFERENCE_DAYS[model_key]:
        d = day - pd.Timedelta(days=lag)
        if d not in daily.index:
            continue
        if daily.loc[d, "holiday"] == 1:
            reasons.append(f"The model relies on {label} ({d:%a %d %b}), which was a public holiday, "
                           "so that reference is not representative.")
            bump("lower")
        elif daily.loc[d, "workingday"] in typical.index:
            r = daily.loc[d, "cnt"] / typical[daily.loc[d, "workingday"]]
            if abs(r - 1) > unusual_pct:
                reasons.append(f"The model relies on {label} ({d:%a %d %b}), which was unusually "
                               f"{'quiet' if r < 1 else 'busy'} ({abs(r - 1) * 100:.0f}% "
                               f"{'below' if r < 1 else 'above'} normal), so the forecast may follow that oddity.")
                bump("lower")
    return dict(level=level, reasons=reasons)