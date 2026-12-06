"""Bike-share demand planner with explainable forecasts.  Run:  streamlit run app.py"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data import load_data, split_data
from src.models import make_lgbm
from src.evaluation import mae, rmse
from src.explain import (lgbm_fn, naive_fn, explain_day, perturbation_check, hour_label,
                         approx, ref_type_name)
from src.recommend import recommend, phases
from src.scenarios import build_scenario_model, scenario_forecast, WEATHER_LABELS

ART = ROOT / "artifacts"
st.set_page_config(page_title="Bike-share demand planner", page_icon="🚲", layout="wide")

MODELS = {"Forecasting model (LightGBM, selected)": "lightgbm",
          "Baseline (same hour last week)": "seasonal_naive"}
LABEL = {"lightgbm": "The forecasting model", "seasonal_naive": "The baseline (same hour last week)"}
SHORT = {"lightgbm": "LightGBM", "seasonal_naive": "Baseline", "prophet": "Prophet"}
WEATHER_CODE = {1: "clear", 2: "cloudy or misty", 3: "light rain or snow", 4: "heavy rain or snow"}
CONF_BADGE = {"normal": "🟢 Normal", "lower": "🟠 Lower", "low": "🔴 Low"}
CONF_COLOR = {"normal": "#3aa17e", "lower": "#f0a202", "low": "#e4572e"}
PHASE_STYLE = {"peak": ("Peak demand", "#e4572e"), "ready": ("Get bikes ready", "#f0a202"),
               "move": ("Good time to move bikes", "#3aa17e"), "normal": ("Normal", "#8fa3b8"),
               "quiet": ("Quiet day", "#8fa3b8")}
QUICK_DAYS = {"Normal weekday (Wed 12 Dec)": "2012-12-12",
              "Christmas Eve (Mon 24 Dec)": "2012-12-24",
              "Christmas Day (Tue 25 Dec)": "2012-12-25",
              "Rainy Sunday (9 Dec)": "2012-12-09",
              "Cold, windy Saturday (22 Dec)": "2012-12-22"}


# ------------------------------------------------------------------ cached loading
@st.cache_data(show_spinner="Loading data...")
def load_all():
    df = load_data()
    _, _, test_start = split_data(df)
    preds = pd.read_parquet(ART / "predictions.parquet")
    cfg = json.load(open(ART / "best_config.json"))
    cfg["lags"] = tuple(cfg["lags"])
    cfg["retrain_every"] = 1
    iv_path = ART / "intervals.parquet"
    intervals = pd.read_parquet(iv_path) if iv_path.exists() else None
    return df, test_start, preds, cfg, intervals


def read_csv_optional(name, **kw):
    path = ART / name
    return pd.read_csv(path, **kw) if path.exists() else None


DF, TEST_START, PREDS, CFG, INTERVALS = load_all()


@st.cache_resource(show_spinner=False)
def base_forecaster():
    return make_lgbm(DF, **CFG)             # builds the leakage-safe features once


@st.cache_resource(show_spinner="Training the model on data before this day...")
def fitted_forecaster(day_str):
    fc = copy.copy(base_forecaster())
    fc.fit(pd.Timestamp(day_str))           # uses only rows strictly before the day
    return fc


@st.cache_resource(show_spinner="Explaining the forecast...")
def explanation(day_str, key):
    day = pd.Timestamp(day_str)
    if key == "lightgbm":
        fc = fitted_forecaster(day_str)
        fn, X = lgbm_fn(fc), fc.X
    else:
        fn, X = naive_fn(), base_forecaster().X
    ex, txt = explain_day(fn, X, DF, day, key, LABEL[key])
    return ex, txt, fn


@st.cache_resource(show_spinner="Training the weather what-if model...")
def scenario_model(day_str):
    return build_scenario_model(DF, CFG, pd.Timestamp(day_str))


def hour_axis(fig, height):
    fig.update_layout(height=height, font=dict(size=14), legend=dict(orientation="h"),
                      hovermode="x unified", margin=dict(t=20),
                      xaxis=dict(title="Hour of day", tickmode="array", tickvals=list(range(0, 24, 2)),
                                 ticktext=[hour_label(h) for h in range(0, 24, 2)]),
                      yaxis=dict(title="Rentals per hour"))
    return fig


# ------------------------------------------------------------------ sidebar
test_end = TEST_START + pd.Timedelta(days=27)


def _set_day(d):
    st.session_state["day_pick"] = pd.Timestamp(d).date()


if "day_pick" not in st.session_state:
    st.session_state["day_pick"] = pd.Timestamp("2012-12-12").date()

st.sidebar.title("🚲 Planner")
st.sidebar.header("1. Choose a day")
day_in = st.sidebar.date_input("Day to forecast", key="day_pick",
                               min_value=TEST_START.date(), max_value=test_end.date())
st.sidebar.caption("Days from the test period (4 to 31 Dec 2012) that show how the tool behaves:")
for label, d in QUICK_DAYS.items():
    st.sidebar.button(label, on_click=_set_day, args=(d,), key=f"quick_{d}")

st.sidebar.header("2. Choose a model")
model_name = st.sidebar.radio("Model", list(MODELS), label_visibility="collapsed")
key = MODELS[model_name]
st.sidebar.caption("The forecast is issued at midnight before the chosen day, using only what an "
                   "operator would know then: the calendar and rentals up to the previous midnight. "
                   "The weather of the forecast day is never used.")

day = pd.Timestamp(day_in)
day_str = str(day.date())

# ------------------------------------------------------------------ data for the chosen day
p = PREDS[(PREDS.model == key) & (PREDS.ts.dt.normalize() == day)].sort_values("ts")
hours = list(range(24))
pred, actual = p.pred.to_numpy(), p.actual.to_numpy()
lo = hi = None
if INTERVALS is not None:
    iv = INTERVALS[(INTERVALS.model == key) & (INTERVALS.ts.dt.normalize() == day)].sort_values("ts")
    if len(iv) == 24:
        lo, hi = iv.lo.to_numpy(), iv.hi.to_numpy()

ex, txt, fn = explanation(day_str, key)
conf = txt["confidence"]
pm = PREDS[PREDS.model == key]
base_pm = PREDS[PREDS.model == "seasonal_naive"]

st.title("🚲 Bike-share demand planner")
st.caption("How many bikes will be rented in each hour of tomorrow, why, and when to move bikes.")
tab1, tab2, tab3, tab4 = st.tabs(["📈 Forecast", "🌦️ What if the weather changes?",
                                  "📊 Model comparison", "🔍 Are the explanations trustworthy?"])

# ================================================================== TAB 1: forecast
with tab1:
    with st.expander("How to read this page"):
        st.markdown("- Pick a day and a model in the left bar. Each day is forecast at the midnight before it.\n"
                    "- The coloured box shows how much to trust the forecast. Read the reasons under it.\n"
                    "- The shaded band on the chart is the range the rentals usually fall in (80% of the time).\n"
                    "- 'Why the model expects this' explains the forecast in plain words, with numbers.")

    st.subheader(f"{day:%A %d %B %Y}  |  {model_name}")
    if key == "seasonal_naive":
        st.info("You are looking at the simple baseline. It copies last week's rentals for the same hour "
                "and ignores everything else.")

    total, typ_total = float(ex["fx"].sum()), float(ex["typ"].sum())
    pct = (total - typ_total) / typ_total * 100
    dtype = ref_type_name(ex["x"].iloc[0])
    peak_h = int(np.argmax(pred))
    if abs(pct) < 5:
        verdict = f"About a normal {dtype}"
    else:
        verdict = f"{'Busier' if pct > 0 else 'Quieter'} than a typical {dtype}"
    st.markdown(f"### {verdict}: about {approx(total)} rentals")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Expected rentals today", f"{total:,.0f}", delta=f"{pct:+.0f}% vs a typical {dtype}",
              delta_color="off")
    k2.metric("Busiest hour", hour_label(peak_h), delta=f"about {pred[peak_h]:.0f} rentals", delta_color="off")
    k3.metric("Confidence", CONF_BADGE[conf["level"]],
              help="How much to trust this forecast. It drops on holidays and when the days the model "
                   "copies from were unusual.")
    k4.metric("Range at the busiest hour", f"{lo[peak_h]:.0f} to {hi[peak_h]:.0f}" if lo is not None else "n/a",
              help="80% of past hourly values fell inside a range like this.")

    if conf["level"] == "normal":
        st.success("Confidence: normal for this kind of day.")
    elif conf["level"] == "lower":
        st.warning("Confidence: lower than usual.")
    else:
        st.error("Confidence: LOW. This is an unusual day for the model.")
    for r in conf["reasons"]:
        st.write("•", r)

    fig = go.Figure()
    if lo is not None:
        fig.add_trace(go.Scatter(x=hours, y=hi, mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=hours, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(30,120,200,0.18)", name="Likely range (80%)"))
    fig.add_trace(go.Scatter(x=hours, y=pred, mode="lines+markers", name="Predicted"))
    fig.add_trace(go.Scatter(x=hours, y=actual, mode="lines+markers", name="Actual", line=dict(dash="dot")))
    st.plotly_chart(hour_axis(fig, 420))

    c1, c2, c3 = st.columns(3)
    c1.metric("Typical miss per hour (MAE), 28 test days", f"{mae(pm.actual, pm.pred):.1f}",
              help="MAE: on average the forecast is off by this many rentals in an hour.")
    c2.metric("Big-miss measure (RMSE), 28 test days", f"{rmse(pm.actual, pm.pred):.1f}",
              help="RMSE: like MAE but punishes big misses more.")
    c3.metric("Typical miss on this day", f"{mae(actual, pred):.1f}")
    st.caption(f"For comparison, the baseline's MAE over the same 28 days is "
               f"{mae(base_pm.actual, base_pm.pred):.1f} and its RMSE {rmse(base_pm.actual, base_pm.pred):.1f}.")

    st.subheader("Your day plan")
    ph = phases(pred, ex["typ"])
    plan = go.Figure()
    for name in ["peak", "ready", "move", "normal", "quiet"]:
        idx = [h for h in hours if ph[h] == name]
        if idx:
            label, color = PHASE_STYLE[name]
            plan.add_trace(go.Bar(x=idx, y=[pred[h] for h in idx], name=label, marker_color=color))
    plan.update_layout(barmode="overlay")
    st.plotly_chart(hour_axis(plan, 300))
    st.caption("Colours show what to do in each hour. The written recommendation is further down, "
               "after the explanation.")

    st.subheader("Top 3 peak hours")
    rows = []
    for pk in txt["peaks"]:
        h = pk["hour"]
        r = {"Rank": pk["rank"], "Hour": pk["label"], "Expected rentals": round(pk["rentals"])}
        if lo is not None:
            r["Likely range"] = f"{lo[h]:.0f} to {hi[h]:.0f}"
        r["Actual (for review)"] = round(actual[h])
        rows.append(r)
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    st.subheader("Why the model expects this")
    st.write(txt["headline"])
    for r in txt["day_reasons"]:
        st.markdown(f"- {r}")
    for pk in txt["peaks"]:
        with st.container(border=True):
            st.markdown(f"**#{pk['rank']}  {pk['label']}: about {pk['rentals']:.0f} rentals**")
            st.write(pk["vs_typical"])
            st.caption("Compared with an average hour of the day:")
            for w in pk["why_busy"]:
                st.markdown(f"- {w}")
    for n in txt["notes"]:
        st.info(n)

    st.subheader("Recommendation for the operator")
    for r in recommend(pred, lo, hi, conf["level"], typ=ex["typ"]):
        st.markdown(f"- {r}")

    out = {"hour": [hour_label(h) for h in hours], "expected_rentals": np.round(pred)}
    if lo is not None:
        out["range_low"], out["range_high"] = np.round(lo), np.round(hi)
    st.download_button("Download this day's forecast (CSV)", pd.DataFrame(out).to_csv(index=False).encode("utf-8"),
                       file_name=f"forecast_{day_str}_{key}.csv", mime="text/csv")

    with st.expander("Month at a glance: all 28 test days (dot colour = confidence)"):
        q = pm.copy()
        q["day"] = q.ts.dt.normalize()
        t = q.groupby("day").agg(predicted=("pred", "sum"), actual=("actual", "sum")).reset_index()
        cr = read_csv_optional("confidence_results.csv")
        if cr is not None:
            cr = cr[cr.model == key].copy()
            cr["day"] = pd.to_datetime(cr["day"])
            t = t.merge(cr[["day", "confidence"]], on="day", how="left")
        else:
            t["confidence"] = "normal"
        t["confidence"] = t["confidence"].fillna("normal")
        mf = go.Figure()
        mf.add_trace(go.Scatter(x=t.day, y=t.actual, mode="lines", name="Actual total", line=dict(dash="dot")))
        mf.add_trace(go.Scatter(x=t.day, y=t.predicted, mode="lines+markers", name="Predicted total",
                                marker=dict(size=10, color=[CONF_COLOR[c] for c in t.confidence])))
        sel = t[t.day == day]
        mf.add_trace(go.Scatter(x=sel.day, y=sel.predicted, mode="markers", name="Selected day",
                                marker=dict(size=20, symbol="circle-open", line=dict(width=3))))
        mf.update_layout(height=340, font=dict(size=14), legend=dict(orientation="h"), margin=dict(t=20),
                         yaxis=dict(title="Rentals per day"))
        st.plotly_chart(mf)
        st.caption("Green = normal confidence, orange = lower, red = low. Where the dotted line sits far "
                   "below the predicted line, the model predicted too many rentals.")

    with st.expander("Hindsight review: what actually happened (NOT known when the forecast was made)"):
        dd = DF[DF.index.normalize() == day]
        worst = int(dd.weathersit.max())
        err = actual - pred
        st.write(f"Actual weather: {WEATHER_CODE.get(worst, 'unknown')} at its worst, with "
                 f"{int((dd.weathersit >= 3).sum())} rainy or snowy hours. "
                 f"Public holiday: {'yes' if dd.holiday.iloc[0] == 1 else 'no'}.")
        st.write(f"The forecast was on average {abs(err.mean()):.0f} rentals per hour "
                 f"{'too high' if err.mean() < 0 else 'too low'} on this day (average miss {abs(err).mean():.0f}).")
        st.caption("This panel is only for judging the forecast afterwards. None of it was used to make "
                   "the forecast, the confidence level or the explanation.")

# ================================================================== TAB 2: what-if
with tab2:
    st.subheader("What if the weather is different from usual?")
    st.warning("Hypothetical scenario only. This is NOT the actual weather of the chosen day and NOT a "
               "weather forecast. It uses a separate weather-aware model, trained only on days before "
               "the chosen day, to show how sensitive demand is to weather.")
    if key != "lightgbm":
        st.info("The baseline only repeats last week, so it cannot react to weather. "
                "Switch the model in the sidebar to the forecasting model.")
    else:
        names = list(WEATHER_LABELS.values())
        wsel = st.radio("Imagined weather", names, horizontal=True)
        delta = st.slider("Temperature compared with the last 7 days (°C, approximate)", -10, 10, 0)
        show_actual = st.checkbox("Also show what actually happened (hindsight)")
        wcode = {v: k for k, v in WEATHER_LABELS.items()}[wsel]
        sc = scenario_forecast(scenario_model(day_str), DF, day, wcode, float(delta))
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=hours, y=pred, mode="lines", name="Base forecast (weather unknown)"))
        f2.add_trace(go.Scatter(x=hours, y=sc, mode="lines+markers", name=f"Scenario: {wsel}, {delta:+d}°C"))
        if show_actual:
            f2.add_trace(go.Scatter(x=hours, y=actual, mode="lines", name="Actual", line=dict(dash="dot")))
        st.plotly_chart(hour_axis(f2, 400))
        d = sc.sum() - pred.sum()
        m1, m2, m3 = st.columns(3)
        m1.metric("Base forecast, whole day", f"{pred.sum():,.0f}")
        m2.metric("Scenario, whole day", f"{sc.sum():,.0f}", delta=f"{d:+.0f} ({d / pred.sum() * 100:+.0f}%)")
        if show_actual:
            m3.metric("Actual, whole day (hindsight)", f"{actual.sum():,.0f}")
        st.caption("Temperature conversion is approximate (the dataset documentation gives two different scalings).")

# ================================================================== TAB 3: model comparison
with tab3:
    st.subheader("Every approach tried (28-day test period)")
    comp = read_csv_optional("comparison.csv", index_col=0)
    if comp is not None:
        cf = go.Figure(go.Bar(x=[SHORT.get(i, i) for i in comp.index], y=comp["MAE"],
                              text=comp["MAE"].round(1), textposition="outside"))
        cf.update_layout(height=300, font=dict(size=14), margin=dict(t=20),
                         yaxis=dict(title="MAE (lower is better)"))
        st.plotly_chart(cf)
        st.dataframe(comp)
        if {"lightgbm", "seasonal_naive"} <= set(comp.index):
            c = comp
            st.markdown(
                f"**Chosen: LightGBM.** Accuracy: MAE {c.loc['lightgbm', 'MAE']:.1f} vs "
                f"{c.loc['seasonal_naive', 'MAE']:.1f} for the baseline "
                f"({c.loc['lightgbm', 'MAE_vs_baseline_%']:.0f}% better), RMSE {c.loc['lightgbm', 'RMSE']:.1f} vs "
                f"{c.loc['seasonal_naive', 'RMSE']:.1f}. Speed: {c.loc['lightgbm', 'seconds']:.0f} s for 28 days "
                "with daily retraining. Simplicity: one model that uses recent demand and the calendar and "
                "can be explained factor by factor. The time-series model (Prophet) is slower and, using "
                "only the calendar, cannot adapt to recent demand.")
    st.subheader("Tuning results (validation = the 28 days before the test period)")
    tuning = read_csv_optional("tuning_results.csv")
    if tuning is not None:
        st.dataframe(tuning, hide_index=True)

    st.subheader("How much is weather knowledge worth?")
    gap = read_csv_optional("weather_gap.csv")
    seeds = read_csv_optional("weather_gap_seeds.csv")
    if gap is not None:
        gf = go.Figure(go.Bar(x=gap["weather"], y=gap["MAE"], text=gap["MAE"].round(1), textposition="outside"))
        gf.update_layout(height=320, font=dict(size=14), margin=dict(t=20),
                         yaxis=dict(title="MAE (lower is better)"))
        st.plotly_chart(gf)
        st.dataframe(gap, hide_index=True)
    if seeds is not None:
        st.write("Averaged over several random weather-forecast errors:")
        st.dataframe(seeds, hide_index=True)
    st.caption("Diagnostic only. The deployed model never sees the weather. 'Oracle' means perfect knowledge "
               "of the day's weather, which no operator has; 'noisy' simulates an imperfect forecast.")

    st.subheader("Prediction ranges: do they hold up?")
    isum = read_csv_optional("interval_summary.csv")
    if isum is not None:
        st.dataframe(isum.round(3), hide_index=True)
        st.caption("'coverage' is the share of test hours whose actual rentals fell inside the 80% range.")

    st.subheader(f"Where does the {LABEL[key].lower()} miss most?")
    q = pm.copy()
    q["day"] = q.ts.dt.normalize()
    q["err"] = q.actual - q.pred
    q["abs_err"] = q.err.abs()
    worst_days = q.groupby("day").agg(avg_miss=("abs_err", "mean"), avg_error=("err", "mean"))
    wx = DF.groupby("dteday").agg(rainy_hours=("weathersit", lambda s: int((s >= 3).sum())),
                                  public_holiday=("holiday", "first"))
    worst_days = worst_days.join(wx).sort_values("avg_miss", ascending=False).head(6).round(1)
    st.dataframe(worst_days)
    st.caption("avg_error below zero means the model predicted too many rentals.")

# ================================================================== TAB 4: explanation checks
with tab4:
    st.subheader("Check: does changing a cited reason move the forecast as the text says?")
    st.write("For each reason cited for a peak hour, we put that factor back to what it was on a typical "
             "comparable day, ask the model again, and compare with what the explanation claimed.")
    chk = perturbation_check(fn, ex)
    if len(chk) == 0:
        st.info("No reasons large enough to test on this day.")
    else:
        opts = [f"{hour_label(r.hour)}: {r.factor}" for r in chk.itertuples()]
        pick = st.selectbox("Pick a reason cited in the explanation", opts)
        r = chk.iloc[opts.index(pick)]
        a, b, c = st.columns(3)
        a.metric("Explanation claims this factor adds", f"{r.claimed:+.0f}")
        b.metric("Forecast change when we remove it", f"{-r.effect:+.0f}")
        c.metric("Verdict", "Matches" if r.same_direction and 0.5 < r.ratio < 1.5 else
                 ("Right direction, size differs" if r.same_direction else "Does not match"))
        st.dataframe(chk.assign(hour=chk.hour.map(hour_label)).drop(columns="day").round(1), hide_index=True)

    st.subheader("Summary over all 28 test days")
    val = read_csv_optional("explanation_validation.csv")
    if val is not None:
        st.dataframe(val, hide_index=True)
        st.caption("same_direction: share of cited reasons where removing the factor moved the forecast the "
                   "claimed way. ratio: actual change divided by claimed change (1.0 is perfect).")
    cr = read_csv_optional("confidence_results.csv")
    if cr is not None:
        st.write("Do low-confidence days really have bigger errors?")
        st.dataframe(cr.groupby(["model", "confidence"]).agg(days=("MAE", "size"), avg_miss=("MAE", "mean"))
                     .round(1))
    st.subheader("What the forecast is allowed to use")
    st.markdown("- Calendar facts known in advance: hour, weekday, working day, holiday, month.\n"
                "- Rentals up to the previous midnight (same hour yesterday, two days ago, last week, "
                "two weeks ago, and recent averages).\n"
                "- NOT used: the weather of the forecast day, or any rentals from the forecast day. "
                "The weather is unknown a day ahead and the dataset has no weather forecasts, so the "
                "deployed model uses no weather at all (the what-if tab is hypothetical).")