# Bike-Share Demand Planner with Explainable Forecasts

Forecasts how many bikes will be rented in each hour of tomorrow, explains the forecast in plain
language, says how far to trust it, and recommends when to move bikes. Built on the UCI Bike Sharing
dataset for the RAP ML Engineering Internship assignment.

| | |
|---|---|
| Live app | https://bike-share-demand-planner.streamlit.app/ |
| Demo video | https://youtu.be/NHW3xmb9Zm0 |
| Write-up | [WRITEUP.md](WRITEUP.md) (also submitted as WRITEUP.pdf) |
| Decision log | [decision_log.md](decision_log.md) |

The live app runs on a free tier. If it is asleep, click the wake-up button and wait a moment. A newly
chosen day also takes a few seconds the first time, because a small model is trained on the spot. To run
the same app yourself, follow [Run the app](#run-the-app).

## What it does

- Forecasts every hour of a chosen day, as if issued at the midnight before it.
- Compares three approaches: "same hour last week" (baseline), LightGBM (chosen) and Prophet.
- Explains each forecast in plain language, with sizes in rentals, for the whole day and for the top 3
  peak hours. The explanation comes from the selected model, so it changes when you switch models.
- Shows a confidence level with reasons and an 80% range around every hour.
- Recommends when to get bikes in place and when to move them (city-wide).
- Includes a clearly labelled what-if tab for hypothetical weather.

All libraries are open source. No paid APIs, hosted LLMs or agent frameworks are used.

## Results on the last 28 days (4 to 31 Dec 2012)

| Model | MAE | RMSE | MAE at the 3 busiest hours | Run time, 28 days |
|---|---|---|---|---|
| Same hour last week (baseline) | 62.7 | 110.0 | 116.9 | under 1 s |
| **LightGBM (chosen)** | **43.8** | **74.9** | **79.4** | 16 s |
| Prophet | 64.7 | 100.1 | 127.5 | 50 s |

LightGBM is 30% better than the baseline on MAE and 32% on RMSE. Everything runs in about a minute on a
CPU (the limit is 10 minutes). The tuned settings beat the defaults on the test days too (MAE 43.8 vs 48.3).
I chose LightGBM for accuracy, speed, and because it can be explained factor by factor. Prophet only sees
the calendar, so it cannot use recent demand.

**How much would weather knowledge be worth?** (diagnostic only; the deployed model uses no weather)

| Weather information | MAE | vs no weather (43.8) |
|---|---|---|
| none (deployed) | 43.8 | |
| yesterday's weather | 43.1 | about the same |
| forecast off by about 4C | 42.3 | -4% |
| forecast off by about 2C | 38.2 | -13% |
| forecast off by about 1C | 33.0 | -25% |
| perfect weather (nobody has this) | 31.2 | -29% |

The temperature errors are my assumption and approximate. Weather only helps a lot if the forecast is
accurate to about 2C or better, so the deployed model uses none.

**Prediction ranges (80%):** LightGBM's ranges covered 77.1% of test hours (73.8% at the peak hours).

## Run the app

You need Python 3.11 or newer, an internet connection for the install, and about 1 GB of free disk space.
Run every command from the project's root folder (the one containing `app.py`).

**1. Get the project.** Unzip the submitted zip, or clone the repo:
```
git clone <your-repo-url>
cd <repo-folder>
```

**2. Check your Python version.**
```
python --version
```
It must print 3.11 or higher. On Windows, if `python` is not found, try `py --version`. On Mac/Linux use
`python3`.

**3. Create a virtual environment.**
```
python -m venv .venv
```

**4. Activate it.** You should then see `(.venv)` at the start of the prompt.
```
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Windows cmd
.venv\Scripts\activate.bat
# Mac / Linux
source .venv/bin/activate
```
If PowerShell says scripts are disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once,
then activate again.

**5. Install the packages** (takes a few minutes):
```
pip install -r requirements.txt
```

**6. Check the data.** The file `data/raw/hour.csv` must exist. It is included in the project. If it is
missing, see [Dataset](#dataset).

**7. Start the app:**
```
streamlit run app.py
```
If it asks for an email the first time, press Enter to skip. The app opens in your browser at
http://localhost:8501 (open that address yourself if it does not). The first load takes a little while
because it builds the features; nothing is retrained at startup because the saved results are in `artifacts/`.

**8. Check it works.** Select the 12 Dec quick-pick button and the forecasting model. You should see about
5,480 expected rentals, MAE 43.8 and RMSE 74.9.

**9. Stop the app** with Ctrl+C in the terminal.

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | You are not in the project root. `cd` into the folder containing `app.py`. |
| `ModuleNotFoundError` for another package | The environment is not active, or the install did not finish. Activate `.venv` and run step 5 again. |
| `FileNotFoundError ... hour.csv` | Put the hourly file at `data/raw/hour.csv`. |
| `Port 8501 is already in use` | Run `streamlit run app.py --server.port 8502` |
| A newly chosen day takes a few seconds | Normal: it trains the model on data before that day, then caches it. |

## Using the app

1. Pick a day with the date box or a quick-pick button (normal weekday, Christmas Eve, Christmas Day,
   rainy Sunday, a cold windy Saturday), then pick a model in the left bar.
2. Read the top: a headline, four cards (expected rentals, busiest hour, confidence, range) and a coloured
   confidence box with the reasons.
3. The chart shows predicted vs actual rentals with the 80% range. The cards under it give MAE and RMSE
   over the 28 test days. "Your day plan" and the top 3 peak hours table follow.
4. "Why the model expects this" explains the day and each peak hour. "Recommendation for the operator"
   follows it.
5. Other tabs: *What if the weather changes?* (hypothetical weather), *Model comparison* (every approach,
   tuning results, weather value, ranges, biggest misses), and *Are the explanations trustworthy?* (pick a
   cited reason and see whether the forecast moves as claimed).
6. The "Hindsight review" box (collapsed) shows what actually happened. It is kept separate because none of
   it was known at forecast time.

## How it works

- **What the forecast may use.** A forecast for day D is made at the midnight before D. It uses calendar
  facts (hour, weekday, working day, holiday, month, season) and rentals from before that midnight (the same
  hour 1, 2, 7 and 14 days earlier, plus recent averages). It never uses the weather or the rentals of day D.
  The dataset has observed weather, not forecasts, so the deployed model uses none. Models are trained only
  on rows before the forecast day.
- **Explanations.** The inputs are grouped into six plain-language factors (time of day, type of day, time of
  year, same hour last week, same hour in recent days, recent overall demand). A factor is "switched off" by
  replacing it with values from comparable recent days, and the model is asked again. Exact Shapley values
  split the gap between the forecast and a typical day into one share per factor, and the shares add up
  exactly. Sentence templates turn them into text. The baseline uses the same code.
- **Confidence.** LOW on a public holiday. Lower on the day before a holiday, or when a day the model copies
  from was a holiday or more than 50% away from a normal day. The 50% was chosen on the 90 days before the
  test period.
- **Ranges.** Learned from the model's own errors over the 56 days before the test period, then checked on
  the test days.
- **What-if.** A separate weather-aware model trained only on earlier days forecasts the day under imagined
  weather. It never feeds the main forecast.

More detail, validation and limitations are in [WRITEUP.md](WRITEUP.md).

## Checks that protect against leakage and wrong explanations

| Check | Result |
|---|---|
| Features of day D do not change when all demand and weather from D onward is erased (`leakage_check()`) | Passes on all 28 test days. It does flag the weather columns when real weather is included, so the test can catch a leak |
| Shapley shares add up to forecast minus typical day | largest error 2e-13 |
| The explained forecast equals the backtest forecast | difference 0.0 |
| Explanation unchanged when all data from the forecast day onward is erased | difference 0.0 |
| Removing a cited reason moves the forecast the claimed way | LightGBM: 98% of 168 checks, median size ratio 1.04. Baseline: 100% of 81 |
| Low-confidence days have bigger errors | 90 earlier days: LightGBM +19%, baseline +90%. Test days: LightGBM +46% |

## Reproduce the notebooks

```
pip install -r requirements-notebooks.txt
```
Open the notebooks in VS Code (choose the `.venv` kernel) or run `jupyter notebook`, then run them in order,
top to bottom. Notebooks 03 and 04 are the slowest (several minutes each).

| Notebook | What it does and saves |
|---|---|
| 01_eda | looks at the data |
| 02_baseline_and_models | three approaches on the validation window, leakage check |
| 03_tuning | tuning; saves `tuning_results.csv`, `best_config.json` |
| 04_backtest_and_selection | 28-day rolling forecasts, comparison, weather experiment; saves `predictions.parquet`, `comparison.csv`, `weather_gap*.csv` |
| 05_explanations | prints explanations for sample days |
| 06_explanation_validation | checks the explanations; saves `explanation_validation.csv`, `confidence_results.csv` |
| 07_intervals_and_failures | ranges, worst-day analysis; saves `intervals.parquet`, `interval_summary.csv` |

## Project structure

```
app.py                       Streamlit app
src/                         data, features (with leakage_check), models, backtest, evaluation,
                             explain, confidence, intervals, scenarios, recommend
notebooks/                   the seven notebooks above
artifacts/                   saved results the app reads
data/raw/hour.csv            the dataset
requirements.txt             packages for the app
requirements-notebooks.txt   extra packages for the notebooks
WRITEUP.md, decision_log.md  write-up and decisions as they happened
```

## Dataset

UCI Bike Sharing Dataset, hourly file `hour.csv` (17,379 rows, Washington D.C., 2011 to 2012), licensed CC BY 4.0
as listed on https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset. If `hour.csv` is missing, download the
zip from that page and copy `hour.csv` (not `day.csv`) into `data/raw/`.

- The raw file skips 165 hours. I inserted them with 0 rentals (110 fall between midnight and 5 AM) and added
  a `was_missing` flag.
- `casual` and `registered` were dropped because they add up to the target.
- Test period: the last 28 days. Validation period (all tuning and thresholds): the 28 days before it.

## Known limitations

- Only 28 test days and one tuning window, so differences of a few points are noise.
- All models over-forecast, mostly in Christmas week. The worst day, Christmas Eve, is not marked as a holiday
  in the data, and all three models missed it by 138 to 153 rentals per hour.
- The confidence flags look backwards: they cannot warn about the first day of a change, or about the weather
  of the day itself (not known at midnight). For LightGBM the flag is only moderate.
- The 80% ranges covered slightly under 80% of hours.
- Explanations share credit between overlapping factors, and 3 of 168 cited reasons moved the forecast the
  wrong way (likely interactions).
- The data is city-wide, so the recommendations cannot say which station needs bikes.
- The what-if tab uses hypothetical weather and approximate temperatures.

## Credits

Data: Fanaee-T and Gama (2013), via the UCI Machine Learning Repository.
Libraries: pandas, NumPy, scikit-learn, LightGBM, Prophet, Plotly, Streamlit, PyArrow.