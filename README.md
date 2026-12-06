# Bike-Share Demand Planner with Explainable Forecasts

A forecasting tool for a city bike-share operator. It predicts how many bikes will be rented in
each hour of tomorrow, explains the forecast in plain language, says how much to trust it, and
recommends when to move bikes.

Built for: ML Engineering Internship screening assignment (Rapid Acceleration Partners) —
"Bike-Share Demand Planner with Explainable Forecasts".

**Contents:** [Live deployment](#live-deployment) · [What this does](#what-this-does) ·
[Project structure](#project-structure) · [Setup](#setup) · [Dataset](#dataset) ·
[Environment](#environment-used) · [Results](#results-on-the-last-28-days) ·
[Using the app](#using-the-app) · [Example explanations](#example-explanations) ·
[How it works](#how-it-works) · [Checks](#checks-that-protect-against-leakage-and-wrong-explanations) ·
[Reproduce](#reproduce-everything) · [Saved results](#saved-results-artifacts) ·
[Troubleshooting](#troubleshooting) · [Known limitations](#known-limitations)

## Live deployment

- Live app: <paste Streamlit link here>
- Demo video: <paste unlisted video link here>
- Write-up: [WRITEUP.md](WRITEUP.md) | Decisions as they happened: [decision_log.md](decision_log.md)

To use the live app: open the link, click one of the quick-pick days in the left bar (for example
"Christmas Day"), then read the page from top to bottom. See [Using the app](#using-the-app).

⚠️ Known limitation: the live app runs on Streamlit Community Cloud's free tier, which may put idle
apps to sleep (click the wake-up button; the first load afterwards is slow) and has limited memory.
Each newly chosen day trains a small model on the fly, which takes a few seconds. If the hosted app is
slow or unavailable, run it locally (see [Setup](#setup)): the same code and the same saved results.
The demo video was recorded from a local run.

## What this does

- **Forecasts** every hour of a chosen day (24 hours ahead), as if issued at the midnight before.
- **Compares three approaches**: "same hour last week" (baseline), LightGBM with calendar and lag
  features (chosen), and Prophet (classical time-series model).
- **Explains** each forecast in plain language: why the day is busier or quieter than a typical day, and
  why each of the top 3 peak hours is a peak, with sizes in rentals ("about 340 more rentals"). The
  explanation is computed from the selected model itself, so it changes when you switch models.
- **Says how much to trust the forecast**: a confidence level with reasons (holidays, unusual reference
  days) and an 80% range around every hour.
- **Recommends** when to get bikes in place and when to move them (city-wide; the data has no
  station-level stock).
- **Shows what weather would change** in a clearly labelled hypothetical what-if tab.
- **Tests its own explanations** live in the app, and over all 28 test days.

No paid APIs, hosted LLMs or agent frameworks are used. The explanation text comes from exact Shapley
values of the model plus sentence templates. All libraries are open source.

## Project structure

```
bike-demand-planner/
├── app.py                         # Streamlit app
├── src/
│   ├── data.py                    # loads hour.csv onto a complete hourly grid; train/test split
│   ├── features.py                # leakage-safe features + leakage_check()
│   ├── models.py                  # baseline, LightGBM wrapper, Prophet wrapper
│   ├── backtest.py                # rolling 24-hour-ahead forecasts
│   ├── evaluation.py              # MAE, RMSE, peak-hour error, over/under forecast split
│   ├── explain.py                 # Shapley explanations, plain-language text, perturbation check
│   ├── confidence.py              # confidence flags (calendar facts + past demand only)
│   ├── intervals.py               # 80% prediction ranges + coverage check
│   ├── scenarios.py               # hypothetical weather what-if
│   └── recommend.py               # operator recommendation + hourly day plan
├── notebooks/                     # run in order, see "Reproduce everything"
│   ├── 01_eda.ipynb
│   ├── 02_baseline_and_models.ipynb
│   ├── 03_tuning.ipynb
│   ├── 04_backtest_and_selection.ipynb
│   ├── 05_explanations.ipynb
│   ├── 06_explanation_validation.ipynb
│   └── 07_intervals_and_failures.ipynb
├── artifacts/                     # saved results the app reads (so it starts without retraining)
├── data/raw/hour.csv              # UCI Bike Sharing Dataset, hourly file
├── reports/figures/               # screenshots
├── requirements.txt               # packages to run the app
├── requirements-notebooks.txt     # extra packages to rerun the notebooks
├── WRITEUP.md
├── decision_log.md
└── README.md
```

## Setup

**1. Get the project** (clone the repo or unzip the submission) and open a terminal in its folder.

**2. Create a virtual environment.** Use Python 3.11 or newer (tested with Python <fill in>).
```
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Windows (cmd)
.venv\Scripts\activate.bat
# Mac/Linux
source .venv/bin/activate
```
On Windows PowerShell, if activation is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`
once and try again. You should see `(.venv)` at the start of the prompt.

**3. Install the app's packages:**
```
pip install -r requirements.txt
```

**4. Check the data is there.** `data/raw/hour.csv` is included. If it is missing, see [Dataset](#dataset).

**5. Start the app:**
```
streamlit run app.py
```
It opens at http://localhost:8501. The first load takes a little while (it builds the features); the
saved results in `artifacts/` mean nothing is retrained at startup.

## Dataset

- **Name:** UCI Bike Sharing Dataset (hourly file `hour.csv`)
- **Link:** https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- **License:** CC BY 4.0 (as listed on the UCI page)
- **Content:** hourly rentals in Washington D.C., 1 Jan 2011 to 31 Dec 2012, with weather, season,
  holiday and working-day columns. 17,379 rows.
- **Where to get it if `hour.csv` is missing:** download the zip from the link above and copy `hour.csv`
  (not `day.csv`) into `data/raw/`.

How the data was handled:

| Decision | What I did | Why |
|---|---|---|
| Missing hours | The raw file skips 165 hours (17,379 rows vs 17,544 expected). I inserted them with 0 rentals and a `was_missing` flag. | 110 of the 165 fall between midnight and 5 AM, so they are most likely hours with no rentals. |
| `casual`, `registered` | Dropped. | They add up to the target (`cnt`), so using them would leak it. |
| `atemp` | Not used. | Redundant with `temp`. |
| Test period | The last 28 days: 4 to 31 Dec 2012 (672 hours). | The assignment's rule. Training and tuning use only earlier rows. |
| Validation period | The 28 days before the test (6 Nov to 3 Dec 2012). | All tuning and thresholds were chosen here, never on the test days. |

## Environment used

- Python <fill in>, a laptop CPU, no GPU needed. Package versions are pinned in `requirements.txt`.
- Run time for the full 28-day backtest: baseline under 1 s, LightGBM about 16 s (retrained every day),
  Prophet about 50 s: roughly a minute in total (the limit is 10 minutes on a CPU). Run times vary from
  run to run with machine load (the same Prophet setting took 38 s once and 87 s another time).
- Random seeds are fixed (`random_state=0`; the weather-noise experiment uses seeds 0, 1 and 2).

Final LightGBM settings (chosen on the validation window): all available history, lags of 24, 48, 168 and
336 hours, 63 leaves, learning rate 0.1, 400 trees, raw (not rescaled) target, no weather input, retrained
every day. Prophet: calendar only, separate daily shapes for working days and days off, yearly
seasonality, holiday input, retrained weekly.

## Results on the last 28 days

| Model | MAE | RMSE | MAE at the 3 busiest hours | Run time, 28 days |
|---|---|---|---|---|
| Same hour last week (baseline) | 62.7 | 110.0 | 116.9 | under 1 s |
| **LightGBM (chosen)** | **43.8** | **74.9** | **79.4** | 16 s |
| Prophet | 64.7 | 100.1 | 127.5 | 50 s |

LightGBM is 30% better than the baseline on MAE and 32% on RMSE. Tuning helped out of sample too: the
default settings scored MAE 48.3 on the same test days. I chose LightGBM for accuracy, speed, and because
it can be explained factor by factor. Prophet only sees the calendar, so it cannot use recent demand.

**How much would weather knowledge be worth?** (diagnostic only; the deployed model uses no weather)

| Weather information | MAE | vs no weather (43.8) |
|---|---|---|
| none (deployed) | 43.8 | |
| yesterday's weather | 43.1 | about the same |
| forecast with about 6C error | 43.9 | 0% |
| forecast with about 4C error | 42.3 | -4% |
| forecast with about 2C error | 38.2 | -13% |
| forecast with about 1C error | 33.0 | -25% |
| perfect weather (nobody has this) | 31.2 | -29% |

The temperature errors are my assumption and approximate (the dataset documents two different temperature
scalings). The error rows are averages over 3 random seeds. Weather helps a lot only if the forecast is
accurate to about 2C or better.

**Prediction ranges (80%):** LightGBM's ranges covered 77.1% of test hours (73.8% at the peak hours), a
little under target, with a typical width of 133 rentals. The baseline's covered 79.6% but were about twice
as wide (261).

## Using the app

1. **Pick a day.** Use the date box or a quick-pick button (normal weekday, Christmas Eve, Christmas Day,
   rainy Sunday, a cold windy Saturday).
2. **Pick a model.** The forecasting model (LightGBM) or the baseline. Everything on the page updates,
   including the explanation.
3. **Read the top of the page.** A headline ("Busier than a typical working day"), four cards (expected
   rentals, busiest hour, confidence, range), and a coloured confidence box with the reasons.
4. **Look at the chart.** Predicted vs actual rentals for the 24 hours, with the 80% range shaded.
5. **Check the error summary.** MAE and RMSE over the 28 test days for the selected model, and for the day.
6. **Read "Your day plan" and the top 3 peak hours.** Hours are coloured as peak, get ready, or a good time
   to move bikes.
7. **Read "Why the model expects this".** Day-level reasons, then each peak hour.
8. **Read the recommendation for the operator** below the explanation.
9. **Try the other tabs:** *What if the weather changes?* (hypothetical weather, with a hindsight tickbox),
   *Model comparison* (every approach, tuning, weather value, ranges, biggest misses), and *Are the
   explanations trustworthy?* (pick a cited reason and see whether the forecast moves as claimed).
10. **Hindsight review** (collapsed, at the bottom): what actually happened that day. It is clearly
    separated because none of it was known at forecast time.

## Example explanations

Normal day (Wed 12 Dec, forecasting model):
> The forecasting model expects about 5480 rentals on Wednesday 12 December, about 180 more than a typical
> working day (about 5300).
> - demand over the past week has been above normal (5085 vs usual 4819 rentals per day): about 340 more rentals
> - it is a Wednesday, which usually runs quieter than other working days: about 150 fewer rentals
> - December usually has more riding than the recent weeks: about 110 more rentals

Same day with the baseline selected:
> This model ignores: time of day, type of day, time of year, same hour in recent days, recent overall demand.

Public holiday (Tue 25 Dec), confidence LOW:
> This is a public holiday. The model has seen only 20 public holidays in its history and each one behaves
> differently from an ordinary day.

Every forecast also carries this note, because no model here sees the weather:
> This forecast does not use the weather, because tomorrow's weather is not known when the forecast is made.
> If heavy rain, snow or extreme temperatures are expected, expect fewer rentals than shown.

## How it works

**What the forecast may use.** A forecast for day D is made at the midnight before D. It uses only calendar
facts known in advance (hour, weekday, working day, holiday, month, season) and demand from before that
midnight (the same hour 1, 2, 7 and 14 days earlier, the 4-week average for that hour, the 7-day average level,
and yesterday's average). It never uses the weather or the rentals of day D itself. The dataset contains
observed weather, not forecasts, and an operator does not know tomorrow's weather, so the deployed model uses
none. Models are retrained only on rows before the forecast day.

**Explanations.** The model's inputs are grouped into six plain-language factors: time of day, type of day,
time of year, same hour last week, same hour in recent days, and recent overall demand. A factor is "switched
off" by replacing its inputs with values from comparable recent days (same kind of day, working or day off,
the 15 most recent such days in the previous 8 weeks, never the forecast day or later). Exact Shapley values
over the six factors (64 combinations) then split the difference between the forecast and a typical comparable
day into one share per factor; the shares add up exactly. Sentence templates turn the shares into text; the
numbers and the choice of reasons come from the model. The baseline goes through the same code. Factors a model
never reacts to are found by testing it, and the text then says "this model ignores ...".

**Confidence.** Only calendar facts and past demand are used. The level is LOW on a public holiday, and
"lower" on the day before a holiday or when a day the model copies from (yesterday, two days ago, last week)
was a holiday or more than 50% away from a normal day of the same type. The 50% limit was chosen on the 90 days
before the test period.

**Prediction ranges.** Learned from the model's own relative errors over the 56 days before the test period
(split-conformal style), then checked on the test days.

**What-if tab.** A separate weather-aware model, trained only on days before the chosen day, forecasts the day
under an imagined weather type and temperature. It is hypothetical by design and never feeds the main forecast.

**Why the deployed model has no weather.** Yesterday's weather did not help, and forecasts with errors above
about 4C do not help either (see the weather table above). Choosing no weather was decided on the validation
window and was not changed after seeing test results.

## Checks that protect against leakage and wrong explanations

| Check | Where | Result |
|---|---|---|
| Features of day D do not change when all demand and weather from D onward is erased | `leakage_check()`; notebooks 02 and 04 | Clean for no-weather and yesterday's-weather modes; correctly flags the weather columns when real weather is included; passes on all 28 test days |
| Shapley shares add up to forecast minus typical day | notebook 06 | largest error 2e-13 |
| The explained forecast is the backtest forecast | notebook 06 | difference 0.0 |
| Explanation unchanged when all data from the forecast day onward is erased | notebook 06 | difference 0.0 |
| Removing a cited reason moves the forecast the claimed way | notebook 06; also live in the app | LightGBM: 98% of 168 checks, median size ratio 1.04, 86% within 0.5x to 1.5x. Baseline: 100% of 81 (exact, because it is linear) |
| Low-confidence days really have bigger errors | notebooks 06 and 07 | On 90 earlier days: LightGBM +19%, baseline +90%. On test days: LightGBM +46% |

My first version of the perturbation test was wrong (it reported 82% and 38%); I found and fixed the flaw. The
story is in the decision log (Entry 12).

## Reproduce everything

```
pip install -r requirements-notebooks.txt
```
Then run the notebooks in `notebooks/` in order, top to bottom: <fill in your total time> on <your machine>
(Prophet and the weather experiments are the slowest).

| Notebook | What it does | Saves |
|---|---|---|
| 01_eda | looks at the data | |
| 02_baseline_and_models | three approaches on the validation window, leakage check | |
| 03_tuning | tuning of LightGBM and Prophet | tuning_results.csv, best_config.json |
| 04_backtest_and_selection | rolling 24-hour forecasts for the 28 test days, comparison, weather experiment | predictions.parquet, comparison.csv, weather_gap.csv, weather_gap_seeds.csv |
| 05_explanations | prints explanations for sample days | |
| 06_explanation_validation | checks the explanations are faithful, flags on test days | explanation_validation.csv, explanation_claims.csv, confidence_results.csv |
| 07_intervals_and_failures | prediction ranges, worst-day analysis, flag check on earlier days | intervals.parquet, interval_summary.csv |

## Saved results (artifacts)

| File | Content |
|---|---|
| predictions.parquet | the rolling forecasts and actuals for all three models |
| comparison.csv | MAE, RMSE, peak-hour error, over/under split, run time per model |
| tuning_results.csv, best_config.json | every tuning run, and the chosen settings |
| weather_gap.csv, weather_gap_seeds.csv | the weather experiment |
| intervals.parquet, interval_summary.csv | 80% ranges and their coverage |
| explanation_validation.csv, explanation_claims.csv | the explanation checks |
| confidence_results.csv | confidence level and error for each test day |

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project's root folder; `src/__init__.py` must exist. In notebooks, the first cell adds the parent folder to the path. |
| `ModuleNotFoundError` for a package | The virtual environment is not active or the install did not finish. Activate `.venv` and run `pip install -r requirements.txt` again. |
| `FileNotFoundError ... hour.csv` | Put the hourly file at `data/raw/hour.csv` (see [Dataset](#dataset)). |
| Activation script blocked on Windows | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again. |
| Prophet fails to install (notebooks only) | The app does not need Prophet. Its results are already saved in `artifacts/`. |
| Prophet prints a warning about 730 days | Harmless: there are about 700 days of history, so the yearly pattern is weakly identified. |
| The app is slow for a new day | It trains the model on data before that day (a few seconds), then caches it. |
| Port already in use | `streamlit run app.py --server.port 8502` |

## Known limitations

- Only 28 test days and one tuning window, so differences of a few points are noise.
- All three models over-forecast in the test period, mostly in Christmas week and on a few weather days. The
  worst day, Christmas Eve, is not marked as a holiday in the data; all three models missed it by 138 to 153
  rentals per hour.
- The confidence flags look backwards: they cannot warn about the first day of a change or about the weather of
  the day itself, which is not known at midnight. For LightGBM the flag is only moderate.
- The 80% ranges covered slightly less than 80% of hours, and least at the peak hours.
- Explanations share credit between overlapping factors, and 3 of 168 cited reasons moved the forecast the wrong
  way (likely interactions between factors).
- The data is city-wide, so the recommendations cannot say which station needs bikes.
- The what-if tab uses a separate model and hypothetical weather only; temperatures there are approximate.
- Live hosting on a free tier may be slow or asleep; the local run is the reference.

## Credits and license

Data: Fanaee-T, Hadi, and Gama, Joao, "Event labeling combining ensemble detectors and background knowledge",
Progress in Artificial Intelligence (2013), via the UCI Machine Learning Repository (CC BY 4.0).
Libraries: pandas, NumPy, scikit-learn, LightGBM, Prophet, Plotly, Streamlit, PyArrow (all open source).