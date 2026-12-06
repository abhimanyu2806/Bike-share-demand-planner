# Decision log

## Entry 1: Data loading, missing hours, dropped columns
- hour.csv has 17,379 rows; a complete hourly grid for 2011-01-01 to 2012-12-31 has 17,544,
  so 165 hours are missing.
- 110 of the 165 (67%) fall between 00:00 and 05:00, so most are probably hours with no
  rentals. The other 55 are spread over the rest of the day (1 to 6 per hour of day); the most
  on one date is 2011-08-27 (6 hours).
- Decision: insert the missing hours with cnt = 0, carry the previous hour's weather forward,
  copy day-level columns (season, holiday, working day) from the same day, and add a was_missing
  flag. The flag is only a record; it is not a model input.
- Risk: for the daytime gaps zero may be wrong (the system may have been down). It is 55 hours
  of 17,544, so the effect is small.
- Dropped casual and registered: casual + registered = cnt, so they are the target in disguise.
  Did not use atemp (redundant with temp).
- Test split: the last 28 days (2012-12-04 00:00 to 2012-12-31 23:00, 672 rows). Training and
  tuning use only earlier rows.

## Entry 2: What the data looks like (EDA)
- Working days have two commute peaks (about 8 AM and 5-6 PM). Days off have one broad midday
  hump (about 10 AM to 4 PM, peaking near 370). Weekend nights are busier than weekday nights.
  So hour x day type matters, and the reference days in the explanations are matched on
  working / non-working.
- Monthly averages in 2012 are visibly higher than the same months in 2011, and there is a
  seasonal curve inside each year. Risk noted: tree models cannot extrapolate growth.
- Average rentals by weather category (training rows): clear 205 (11,149 rows), mist/cloudy 175
  (4,266), light rain/snow 105 (1,454), heavy rain/snow 74 (only 3 rows). Category 4 is too rare
  to learn from.
- Holiday rows average 161 vs 190 for other rows, but holidays are rare and the average mixes
  hours and seasons, so I did not use it as an effect size.

## Entry 3: Leakage controls (what an operator knows at midnight)
- The forecast for day D is issued at the midnight before D.
- Allowed: calendar facts (hour, weekday, working day, holiday, month, season) and demand that
  ended before midnight: same hour 1, 2, 7 and 14 days earlier (lag_24/48/168/336), the average
  of the same hour over the previous 4 weeks, the average level of the previous 7 days, and
  yesterday's average.
- Not allowed: any weather or rentals from day D. Weather modes built in: none, proxy
  (yesterday's daily average), oracle (actual weather, diagnostic only) and noisy (actual weather
  plus random error, diagnostic only).
- Wrote leakage_check(): blank all demand and weather from day D onward, rebuild the features,
  and compare day D's features. Result: none and proxy leak nothing; oracle flags temp, hum,
  windspeed and weathersit (so the test really can catch a leak). The chosen configuration
  passed on all 28 test days.
- Every model is retrained only on rows before the forecast day (LightGBM daily in the final
  run, weekly during tuning; Prophet weekly).
- All choices (tuning, the confidence threshold, the range calibration) used only days before
  the test period. One exception, recorded honestly in Entry 13: the "day before a holiday" rule.

## Entry 4: The three approaches, and a first comparison on validation
- Baseline: same hour last week.
- LightGBM: calendar + the lag and level features from Entry 3 (weather mode chosen in Entry 5).
- Prophet: calendar only, with separate daily shapes for working days and days off, yearly
  seasonality and a holiday input; retrained weekly. It cannot use recent demand.
- Validation window = the 28 days before the test (2012-11-06 to 2012-12-03), default settings:
  baseline MAE 82.8 / RMSE 131.0; LightGBM 57.5 / 90.0; Prophet 61.9 / 90.1 (69 s).
- Prophet warns that yearly seasonality is weakly identified: it has about 700 days of history
  (under two years). Harmless, but a limitation.

## Entry 5: Tuning (validation window only; one window, so small gaps are noise)
- Validation MAE by setting (default = window 365, lags 24/48/168, 31 leaves, lr 0.05, ratio
  target, yesterday's weather):
  - history: 60 d 62.6; 120 d 60.2; 240 d 60.5; 365 d 57.5; all history 52.5
  - lags: (24) 58.1; (24,168) 57.3; (24,48,168) 57.5; (24,48,168,336) 55.7
  - num_leaves: 7 61.1; 15 60.1; 31 57.5; 63 57.2
  - learning rate: 0.02 58.7; 0.05 57.5; 0.1 56.3
  - target: raw 52.7; log 56.7; ratio 57.5
  - weather: none 55.5; yesterday's weather 57.5
  - Prophet changepoint scale: 0.01 63.6; 0.05 62.0; 0.2 63.0 (barely matters)
- Chosen: all history, lags 24/48/168/336, 63 leaves, lr 0.1, raw target, no weather.
- Combined best MAE 52.5 vs default 57.5 (-9%). But the single setting "all history" alone
  already gave 52.5, so combining added nothing beyond it.
- Surprise: I expected the ratio target to handle growth better. It did not: raw beat ratio
  on overall MAE (52.7 vs 57.5). Ratio was better only at the peak hours (105 vs 112). I picked
  on overall MAE and have to defend that trade-off.
- The learning-rate result is partly an artifact of keeping the number of trees fixed at 400.
- Yesterday's weather made things worse on validation (57.5 vs 55.5), so no weather was used.
- Out of sample check (report only, not used to choose): on the test days the default settings
  scored MAE 48.3 / RMSE 79.6 / peak MAE 82.9 vs the tuned 43.8 / 74.9 / 79.4.

## Entry 6: Test results (28 days, rolling 24-hour forecasts)
- MAE / RMSE / peak-hour MAE (the 3 busiest hours each day) / run time:
  - baseline 62.7 / 110.0 / 116.9 / under 1 s
  - LightGBM 43.8 / 74.9 / 79.4 / 16 s (daily retraining)
  - Prophet 64.7 / 100.1 / 127.5 / 50 s
- LightGBM vs baseline: MAE -30%, RMSE -32%, peak MAE -32%. Prophet's MAE is 3% worse than the
  baseline (its RMSE is better). All three together take about 66 s, well under 10 minutes.
- Chosen: LightGBM. Accuracy is clearly best, it is fast, and it can be explained factor by
  factor. Prophet is slowest and, using only the calendar, cannot adapt to recent demand. The
  baseline is the simplest but about 30% worse.
- All models over-forecast. Average error: LightGBM about -18 per hour, Prophet -19, baseline -35.
- Surprise: peak-hour hit rate (share of the predicted top-3 hours that were truly top-3) is
  0.70 for LightGBM vs 0.77 for the baseline and Prophet. That is about 6 slots out of 84, so
  noise-level. LightGBM wins on how large the error is, not on which hours are the peaks.

## Entry 7: How much would weather knowledge be worth? (diagnostic only)
- Single run, MAE: none 43.8; yesterday's weather 43.1; oracle (perfect weather) 31.2.
- Averaged over 3 random seeds, with day-level errors of increasing size:
  about 1C error 33.0 (-25% vs none, std 0.1); about 2C 38.2 (-13%, std 1.6);
  about 4C 42.3 (-4%, std 1.8); about 6C 43.9 (0%, std 1.2). Perfect weather: -29%.
- Meaning: weather is worth a lot only if the forecast is accurate to about 2C or better.
  Yesterday's weather and forecasts worse than about 4C give nothing.
- The noise sizes are my assumption, not real forecast errors. The temperature scale is
  ambiguous in the dataset's documentation (Readme: divide by 41; UCI page: (t+8)/47), so "1 unit
  of noise" means 2.0 to 2.35C. The typical day-to-day change in daily temperature (standard
  deviation) is 2.4 to 2.8C by the same two scalings.
- Decision: keep the deployed model weather-free. This was chosen on validation (Entry 5) and
  not changed after seeing test numbers.

## Entry 8: How the explanations work (design decisions)
- Six plain-language factors: time of day, type of day, time of year, same hour last week, same
  hour in recent days, recent overall demand. Exact Shapley values over these 6 factors (64
  combinations): a factor is switched off by replacing its inputs with values from comparable
  recent days (same working / non-working type, no holidays, the 15 most recent days of the
  previous 8 weeks, all before the forecast day).
- Two comparisons: against the same hour on typical days (how much more or less than usual,
  and why) and against an average hour (why this hour is a peak). The shares add up exactly to
  the difference.
- One method for every model. The baseline goes through the same code (its forecast is just
  last week's same hour), so its text changes with the selector. Factors a model never reacts
  to are found by testing it, and the text then says "this model ignores ...".
- Text is built from templates, but every number and the choice of reasons come from the model.
  Numbers are only quoted when they agree with the direction of the push, and a difference under
  5% is described as "close to usual". No feature names appear.
- Because the deployed model has no weather, its explanations cannot cite weather; they say so
  and warn about rain. The what-if tab uses a separate weather-aware model, trained only on days
  before the chosen day, and is labelled hypothetical. A "hindsight" panel shows what actually
  happened (including the weather), clearly separated from anything known at forecast time.

## Entry 9: Prediction ranges (80%)
- Calibrated on rolling forecasts over the 56 days before the test (about 9 Oct to 3 Dec,
  including the Hurricane Sandy aftermath, which widens them). The error measure is
  (actual - forecast) / (forecast + 20).
- Coverage on the test days (target 80%): LightGBM 77.1% (73.8% at the peak hours), with a
  typical width of 133 rentals; baseline 79.6% (78.6% at peaks), with a width of 261, about
  twice as wide. So LightGBM gives similarly reliable ranges that are half as wide.
- Misses lean low: actual below the range in 15.9% of hours vs 7.0% above, consistent with the
  over-forecasting.

## Entry 10: Where the models fail (test days, LightGBM)
- Worst days, average miss and average error per hour (negative = forecast too high):
  Dec 24: 138 (-138); Dec 9: 90 (-85); Dec 22: 88 (-88); Dec 29: 83 (-83); Dec 26: 75 (-75).
  Dec 8 is the one clear under-forecast (+49).
- Dec 24 is the worst for every model (LightGBM -138, Prophet -141, baseline -153 per hour).
  That day had only about 920 rentals vs about 4,800 normally, and the dataset does not mark it
  as a holiday.
- Dec 25 (a marked holiday): LightGBM missed by only 27 per hour; the baseline by 189.
- The over-forecasting is concentrated in the Christmas period and a few weather days, not a
  general drift.

## Entry 11: Confidence flags
- Rules (calendar facts and past demand only): the day is a public holiday (LOW); the next day
  is a public holiday (lower); a day the model copies from (yesterday, two days ago, last week;
  the baseline only last week) was a holiday or more than X% away from a normal day of the
  same type (lower).
- X was chosen on the 90 days before the test, not on the test days. LightGBM flagged days vs
  normal days (MAE): X=0.3 49 days 58.5 vs 54.4 (+7%, too noisy); 0.4 34 days +26%; 0.5 27 days
  63.8 vs 53.6 (+19%); 0.6 26 days +22%. Baseline: +71% at 0.3 and about +90% from 0.4 up.
  Chosen: 0.5, because results barely change from 0.5 to 0.6.
- LightGBM's flag is only moderate; the baseline's is strong.

## Entry 12: Checking that the explanations are faithful (28 test days)
- Contributions + the typical day equal the forecast: largest error 2e-13.
- The explained forecast equals the backtest forecast exactly (difference 0.0).
- No future information: with all data from the forecast day onward erased, the explanation is
  identical (difference 0.0 on Dec 12 and Dec 25).
- Perturbation test: for each reason cited for a peak hour, put the factor back to its typical
  value and re-predict. LightGBM: 168 reasons tested, 98% moved the forecast the claimed way,
  median size ratio 1.04, 86% within 0.5x to 1.5x. Baseline: 81 reasons, 100%, ratio exactly 1.0
  (it is linear, so this works as a sanity check of the method).
- My first version of this test was wrong (82% right direction, 38% right size): it replaced a
  factor by a median value (for the weekday that is the day itself, so the effect was exactly 0)
  and tested every factor, not only the cited ones. Fixed to test the cited reasons against the
  average over the same comparable days.
- 3 of 168 cited reasons went the wrong way (for example: claimed -58, removal gave +20).
  Likely cause: factors interact; the explanation averages over all combinations while the test
  removes one factor alone. In the app, Dec 9 shows "right direction, size differs" (claimed +31,
  removal -57).

## Entry 13: Flags on the test days
- LightGBM: flagged "lower" 8 days, MAE 57.1 vs 39.1 on the 19 normal days (+46%). Baseline:
  4 days, 68.0 vs 56.3 (+21%). Dec 25 was LOW for both.
- Dec 25 LOW was cautious for LightGBM (its miss was only 27) but right for the baseline (189).
  One day, so not a conclusion.
- The five worst days: Dec 24 lower (eve of a holiday; two reference days 63% and 64% below
  normal), Dec 26 lower (yesterday was a holiday; two days ago 83% below), Dec 29 lower (two
  reference days 60% and 64% below), Dec 22 normal, Dec 9 normal.
- Dec 22 is the first day of the dip, and Dec 9 is a weather day. Neither can be flagged from
  information before midnight. The flags catch echoes of something odd that already happened.
- Honest note: I added the "day before a holiday" rule after Dec 24 failed in the test, so its
  test-period result is not independent evidence.

## Entry 14: Perfect-weather check on the worst days, and Dec 22
- Average miss for the actual forecast, then with perfect weather: Dec 24 138 to 90 (-35%);
  Dec 9 90 to 44 (-51%); Dec 22 88 to 32 (-64%); Dec 29 83 to 43 (-49%); Dec 26 75 to 17 (-77%);
  Dec 8 58 to 56 (-3%). Overall MAE falls 29%.
- Dec 24 keeps most of its error, so it looks more like a calendar effect than weather. Dec 8 is
  not helped by weather; cause unknown.
- Dec 22 (a Saturday) was labelled clear with no rain, so my first guess was the holiday-season
  dip. That was wrong. Against the 8 earlier Saturdays it was the coldest (0.27) and windiest
  (0.41; others 0.06 to 0.38) and had the fewest rentals (1,749 vs 2,277 to 7,852, median
  5,191). Nov 24, the Saturday after Thanksgiving, is similar (2,277 rentals, wind 0.38, temp
  0.28). Nine days cannot separate weather from holiday timing, so the careful claim is: most
  likely cold and windy weather that the weather category does not show. Lesson: bad weather
  is not only rain.

## Entry 15: What-if on Dec 9 (rain)
- Base forecast 5,270 rentals; the light-rain scenario 3,736 (-1,534, -29%); the actual day
  about 3,230 (the forecast was 85 per hour too high, 85 x 24 = 2,040 below 5,270).
- The base forecast was about 63% above the actual; the rain scenario about 16% above, so it
  closed about three quarters of the gap.
- Caveats: the scenario assumes rain for all 24 hours while Dec 9 had 11 rainy hours; it is one
  day, so an illustration, not a validation; it comes from a separate model; the temperature
  scale is approximate.
- Confidence for Dec 9 is "normal" on purpose: weather of the day is not known at midnight. The
  weather note, the hindsight panel and this tab show how much it matters. The 80% range also
  missed during the rain hours.

## Entry 16: Problems found while testing the app, and fixes
- The bullet "why this hour is busy" was printed in front of reasons that lower demand; now
  "Compared with an average hour of the day".
- The recommendation missed the evening peak on Dec 12 and recommended peak preparation on a
  very quiet holiday (Dec 25). Fixed: the top 3 hours are always covered, and a day far below a
  typical day gets "no large peak preparation needed".
- The text called a 1% difference "above normal" (233 vs 230 on Dec 9). Now described as "close
  to usual ... still a small push up".
- Known remaining oddity: the numbers quoted for a factor cover one input (for example the 7-day
  average) while the size of the effect covers all inputs of that factor.

## Entry 17: Not done, and next steps
- Not done: a correction based on recent errors, to reduce the over-forecast bias. It would need
  re-tuning on validation data and rerunning everything, and it cannot be judged on test days I
  have already looked at.
- Not done: station-level advice (the data is city-wide only), or real weather forecasts (the
  dataset has none).
- Limits: only 28 test days and one tuning window; Prophet's yearly pattern is weakly identified;
  run times vary between runs (the same Prophet setting took 38 s in one run and 87 s in another).