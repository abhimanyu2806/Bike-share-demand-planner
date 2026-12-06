"""Model-faithful, plain-language explanations.

Method: exact Shapley values over a handful of plain-language FACTOR GROUPS.
A factor is "switched off" by replacing its inputs with values from comparable past days
(all strictly before the forecast day), and the model is asked again. Nothing here is
hand-written per model: the numbers always come from calling the selected model.
"""
import numpy as np
import pandas as pd
from math import factorial

# plain-language factor -> model input columns (only columns that exist are used)
GROUPS = {
    "time of day":              ["hr"],
    "type of day":              ["weekday", "workingday", "holiday"],
    "time of year":             ["mnth", "season"],
    "same hour last week":      ["lag_168", "lag_336", "same_hr_4w"],
    "same hour in recent days": ["lag_24", "lag_48"],
    "recent overall demand":    ["level_7d", "yday_mean"],
}
WEATHER_COLS = {"temp", "hum", "windspeed", "weathersit", "prev_temp", "prev_hum",
                "prev_windspeed", "prev_weathersit"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------- prediction functions
def lgbm_fn(fc):
    """predict_fn for a fitted LGBMForecaster: DataFrame of features -> rentals."""
    cols = list(fc.X.columns)
    return lambda Z: fc._from_target(fc.model.predict(Z[cols]), Z["level_7d"].to_numpy(float))


def naive_fn():
    """Seasonal-naive baseline expressed on the same features: same hour last week."""
    return lambda Z: Z["lag_168"].to_numpy(float)


# ---------------------------------------------------------------- Shapley machinery
def active_groups(columns):
    cols = list(columns)
    g = {n: [c for c in cs if c in cols] for n, cs in GROUPS.items()}
    g = {n: cs for n, cs in g.items() if cs}
    rest = [c for c in cols if c not in {c for cs in g.values() for c in cs}]
    if rest:
        g["other factors"] = rest
    return g


def shapley(predict_fn, xa, ba, cols, groups):
    """Exact Shapley values over factor groups.
    xa: (n, p) rows to explain.  ba: (n, m, p) background rows for each row (or (m, p) shared).
    Value of a coalition S = mean prediction when groups in S keep the row's own values and
    all other groups take background values.  Returns phi (n, G), base (n,), fx (n,)."""
    names = list(groups)
    G = len(names)
    n, p = xa.shape
    if ba.ndim == 2:
        ba = np.broadcast_to(ba[None], (n,) + ba.shape)
    m = ba.shape[1]
    pos = {c: i for i, c in enumerate(cols)}
    gm = np.zeros((G, p), dtype=bool)
    for g, nm in enumerate(names):
        for c in groups[nm]:
            gm[g, pos[c]] = True
    v = np.zeros((2 ** G, n))
    for S in range(2 ** G):
        keep = np.zeros(p, dtype=bool)
        for g in range(G):
            if S >> g & 1:
                keep |= gm[g]
        mix = np.where(keep, xa[:, None, :], ba).reshape(n * m, p)
        v[S] = np.asarray(predict_fn(pd.DataFrame(mix, columns=cols))).reshape(n, m).mean(axis=1)
    w = [factorial(s) * factorial(G - s - 1) / factorial(G) for s in range(G)]
    phi = np.zeros((n, G))
    for g in range(G):
        for S in range(2 ** G):
            if not S >> g & 1:
                phi[:, g] += w[bin(S).count("1")] * (v[S | (1 << g)] - v[S])
    return phi, v[0], v[-1]


def typical_day_bg(X, day, K=15, weeks=8):
    """Background = the K most recent comparable days (same working/non-working type, not
    holidays) in the `weeks` before `day`.  Returns array (24, K, p) and the list of days."""
    day = pd.Timestamp(day)
    daily = X[["workingday", "holiday"]].groupby(X.index.normalize()).first()
    wk = daily.loc[day, "workingday"]
    pool = daily[(daily.index < day) & (daily.index >= day - pd.Timedelta(weeks=weeks))
                 & (daily.workingday == wk) & (daily.holiday == 0)].index
    days = []
    for d in pool[::-1]:
        rows = X.loc[d: d + pd.Timedelta(hours=23)]
        if len(rows) == 24 and not rows.isna().any().any():
            days.append(d)
        if len(days) == K:
            break
    if len(days) < 5:
        raise ValueError("not enough comparable past days to build a reference")
    assert all(d < day for d in days), "reference days must be before the forecast day"
    arr = np.stack([X.loc[d: d + pd.Timedelta(hours=23)].to_numpy(float) for d in days], axis=1)
    return arr, days


def explain(predict_fn, X, day, top_k=3, K=15, weeks=8):
    """Numbers behind the explanation for one forecast day."""
    day = pd.Timestamp(day)
    idx = pd.date_range(day, periods=24, freq="h")
    x = X.loc[idx]
    cols = list(X.columns)
    groups = active_groups(cols)
    xa = x.to_numpy(float)
    bg3, ref_days = typical_day_bg(X, day, K, weeks)
    # (1) reference = same hour on comparable days -> "vs a typical day" (day + peak hours)
    phi_t, typ, fx = shapley(predict_fn, xa, bg3, cols, groups)
    # (2) reference = any hour of comparable days -> "why is this hour a peak"
    peaks = np.argsort(-fx, kind="stable")[:top_k]
    phi_a, avg, _ = shapley(predict_fn, xa[peaks], bg3.reshape(-1, bg3.shape[2]), cols, groups)
    return dict(day=day, names=list(groups), cols=cols, groups=groups, x=x, fx=fx, typ=typ,
                phi_t=phi_t, peaks=peaks, phi_a=phi_a, avg=avg, bg3=bg3, ref_days=ref_days)


def ignored_groups(predict_fn, X, day, n=150, seed=0):
    """Factors the model never reacts to: swap the factor's inputs with values from random past
    rows and see whether any forecast for `day` changes at all."""
    day = pd.Timestamp(day)
    past = X[X.index < day].dropna()
    samp = past.sample(min(n, len(past)), random_state=seed)
    x = X.loc[pd.date_range(day, periods=24, freq="h")]
    base = np.asarray(predict_fn(x), float)
    out = []
    for g, cols in active_groups(X.columns).items():
        Z = pd.concat([x] * len(samp), ignore_index=True)
        for c in cols:
            Z[c] = np.repeat(samp[c].to_numpy(float), 24)
        diff = np.abs(np.asarray(predict_fn(Z), float).reshape(len(samp), 24) - base[None]).max()
        if diff < 1e-9:
            out.append(g)
    return out


# ---------------------------------------------------------------- plain-language text
def hour_label(h):
    return f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}"


def approx(v):
    v = abs(float(v))
    if v < 10:
        return f"{int(round(v))}"
    if v < 100:
        return f"{int(round(v / 5) * 5)}"
    return f"{int(round(v / 10) * 10)}"


def ref_type_name(row):
    """Label of the comparison days (holidays are compared with ordinary days off)."""
    return "working day" if row["workingday"] == 1 else "day off"


def reason_text(ex, g, phi, h=None, mode="typical"):
    """One plain-language reason. h=None -> whole day; mode 'average' -> vs an average hour."""
    up = phi > 0
    x, pos = ex["x"], {c: i for i, c in enumerate(ex["cols"])}
    row = x.iloc[h if h is not None else 0]
    dtype = ref_type_name(row)

    def nums(col):
        """(actual, usual) in the same units as the sentence; None if not comparable."""
        if col not in pos or mode == "average":
            return None
        i = pos[col]
        if h is None:
            a, u = x[col].sum(), ex["bg3"][:, :, i].mean(axis=1).sum()
        else:
            a, u = x[col].iloc[h], ex["bg3"][h, :, i].mean()
        return (a, u) if (a > u) == up else None       # only quote numbers that agree with the push

    def compare(subject, verb, col, unit, hi_word, lo_word):
        n = nums(col)
        if n is None:
            return f"{subject} {verb} {hi_word if up else lo_word}"
        a, u = n
        if abs(a - u) < 0.05 * max(abs(u), 1):          # a 1-3% difference is not "above normal"
            return (f"{subject} {verb} close to usual ({a:.0f} vs {u:.0f} {unit}), "
                    f"which the model still treats as a small push {'up' if up else 'down'}")
        return f"{subject} {verb} {hi_word if up else lo_word} ({a:.0f} vs usual {u:.0f} {unit})"

    when = "day" if h is None else "hour"
    if g == "time of day":
        return f"{hour_label(h)} is normally a {'busy' if up else 'quiet'} time of day on a {dtype}"
    if g == "type of day":
        if row["holiday"] == 1:
            return f"it is a public holiday ({WEEKDAYS[int(row['weekday'])]})"
        return (f"it is a {WEEKDAYS[int(row['weekday'])]}, which usually runs "
                f"{'busier' if up else 'quieter'} than other {dtype}s")
    if g == "time of year":
        month = pd.Timestamp(ex["day"]).strftime("%B")
        return f"{month} usually has {'more' if up else 'less'} riding than the recent weeks"
    if g == "same hour last week":
        if mode == "typical":
            return compare(f"the same {when} last week", "was", "lag_168", "rentals",
                           "busier than usual", "quieter than usual")
        return f"the same hour last week was {'busy' if up else 'quiet'}"
    if g == "same hour in recent days":
        if mode == "typical":
            return compare("the last couple of days", "were", "lag_24", "rentals yesterday",
                           "busier than usual", "quieter than usual")
        return f"recent days at this hour were {'busy' if up else 'quiet'}"
    if g == "recent overall demand":
        if mode == "typical":
            unit = "rentals per day" if h is None else "rentals per hour"
            return compare("demand over the past week", "has been", "level_7d", unit,
                           "above normal", "below normal")
        return f"overall demand over the past week has been {'high' if up else 'low'}"
    return "other conditions"


def top_reasons(phi_row, names, n, min_abs):
    order = np.argsort(-np.abs(phi_row))
    return [(names[j], float(phi_row[j])) for j in order[:n] if abs(phi_row[j]) >= min_abs]


def write_text(ex, conf, model_label, ignored):
    """Operator-facing text. conf comes from confidence.assess()."""
    names, x, fx, typ = ex["names"], ex["x"], ex["fx"], ex["typ"]
    dtype = ref_type_name(x.iloc[0])
    total, typ_total = fx.sum(), typ.sum()
    diff = total - typ_total
    date = pd.Timestamp(ex["day"])
    day_phi = ex["phi_t"].sum(axis=0)

    # ---- day level
    if abs(diff) < max(0.03 * typ_total, 20):
        head = (f"{model_label} expects about {approx(total)} rentals on {date:%A %d %B}, "
                f"close to a typical {dtype} (about {approx(typ_total)}).")
    else:
        head = (f"{model_label} expects about {approx(total)} rentals on {date:%A %d %B}, about "
                f"{approx(diff)} {'more' if diff > 0 else 'fewer'} than a typical {dtype} "
                f"(about {approx(typ_total)}).")
    day_reasons = [f"{reason_text(ex, g, p)}: about {approx(p)} {'more' if p > 0 else 'fewer'} rentals"
                   for g, p in top_reasons(day_phi, names, 3, 15)]

    # ---- peak hours
    peaks = []
    for i, h in enumerate(ex["peaks"]):
        d_h = fx[h] - typ[h]
        vs = (f"About {approx(d_h)} {'more' if d_h > 0 else 'fewer'} than a typical {dtype} at this hour "
              f"(about {approx(typ[h])})" if abs(d_h) >= 8 else
              f"Close to a typical {dtype} at this hour (about {approx(typ[h])})")
        why_t = [f"{reason_text(ex, g, p, h)} ({'+' if p > 0 else '-'}{approx(p)})"
                 for g, p in top_reasons(ex["phi_t"][h], names, 2, 8)]
        if why_t:
            vs += ", mainly because " + "; ".join(why_t) + "."
        else:
            vs += "."
        why_a = [f"{reason_text(ex, g, p, h, 'average')}: about {approx(p)} "
                 f"{'more' if p > 0 else 'fewer'} rentals than an average hour"
                 for g, p in top_reasons(ex["phi_a"][i], names, 3, 10)]
        peaks.append(dict(hour=int(h), label=hour_label(h), rentals=float(fx[h]), rank=i + 1,
                          vs_typical=vs, why_busy=why_a))

    # ---- what this model ignores + honest uncertainty
    notes = []
    if ignored:
        notes.append("This model ignores: " + ", ".join(ignored) + ".")
    if not any(c in WEATHER_COLS for c in ex["cols"]):
        notes.append("This forecast does not use the weather, because tomorrow's weather is not known "
                     "when the forecast is made. If heavy rain, snow or extreme temperatures are expected, "
                     "expect fewer rentals than shown.")
    return dict(headline=head, day_reasons=day_reasons, peaks=peaks, notes=notes,
                confidence=conf, ignored=ignored)


# ---------------------------------------------------------------- validation of explanations
def perturbation_check(predict_fn, ex, top_n=2, min_abs=8):
    """Test exactly what the peak-hour text cites.  For each cited reason, put that factor back
    to what it was on the comparable days (averaged over all of them), re-predict, and compare
    with the claimed effect.  Removing a factor that "added +40" should lower the forecast by ~40."""
    pos = {c: i for i, c in enumerate(ex["cols"])}
    rows = []
    for h in ex["peaks"]:
        x0 = ex["x"].iloc[[h]].to_numpy(float)
        f0 = float(predict_fn(pd.DataFrame(x0, columns=ex["cols"]))[0])
        ref = ex["bg3"][h]                                   # (K, p): same hour on comparable days
        for g, phi in top_reasons(ex["phi_t"][h], ex["names"], top_n, min_abs):
            Z = pd.DataFrame(np.repeat(x0, len(ref), axis=0), columns=ex["cols"])
            for c in ex["groups"][g]:
                Z[c] = ref[:, pos[c]]
            effect = f0 - float(np.mean(predict_fn(Z)))      # forecast change when factor is removed
            rows.append(dict(day=ex["day"], hour=int(h), factor=g, claimed=phi, effect=effect,
                             same_direction=bool(np.sign(effect) == np.sign(phi)),
                             ratio=effect / phi))
    out = pd.DataFrame(rows, columns=["day", "hour", "factor", "claimed", "effect", "same_direction", "ratio"])
    out["same_direction"] = out["same_direction"].astype(bool)
    return out


def explain_day(predict_fn, X, df, day, model_key, label, **kw):
    """One call for the app and notebooks: numbers + confidence + operator text."""
    from src.confidence import assess
    ex = explain(predict_fn, X, day, **kw)
    ig = ignored_groups(predict_fn, X, day)
    conf = assess(df, day, model_key, ig)
    return ex, write_text(ex, conf, label, ig)