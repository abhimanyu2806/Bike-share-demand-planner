# Explanation method, validation and limitations

## Method

The operator needs reasons in everyday words, so the model's inputs are grouped into six
plain-language factors: time of day, type of day, time of year, same hour last week, same hour in
recent days, and recent overall demand.

For a chosen day, the tool asks the selected model the same question many times. A factor is
"switched off" by replacing its inputs with the values they had on comparable recent days (same kind
of day, working or day off, from the previous eight weeks, never including the forecast day or later).
Exact Shapley values over the six factors then split the difference between the forecast and a typical
comparable day into one share per factor. The shares add up exactly, so nothing is left unexplained.

This is done twice: against the same hour on typical days (how much more or less than usual, and
why) and against an average hour (why an hour is a peak). Numbers go into sentence templates, so the
wording is fixed but every number and every choice of reason comes from the model. The baseline goes
through the same code, so its explanation changes when the model is switched; factors a model never
reacts to are found by testing it, and the text then says "this model ignores ...". No feature names
appear in the text.

Uncertainty comes from calendar facts and past demand only: a public holiday, the day before a holiday,
or a day the model copies from (yesterday, two days ago, last week) that was a holiday or more than 50%
away from a normal day. The 50% limit was chosen on the 90 days before the test period.

## How I validated it (28 test days)

- Contributions plus the typical day equal the forecast (largest error 2e-13), and the explained
  forecast is exactly the backtest forecast.
- No future information: with all data from the forecast day onward erased, the explanations are identical.
- Perturbation test: for each reason cited for a peak hour, I put the factor back to its typical value
  and asked the model again. For LightGBM, 168 cited reasons were tested: 98% moved the forecast the
  claimed way, the median size ratio was 1.04, and 86% were within half to one and a half times the
  claimed size. For the baseline, all 81 matched exactly, as expected for a model that only copies last
  week; this works as a sanity check of the method. My first version of this test was wrong (82% and
  38%): it used a median value that, for the weekday, was the day itself, so nothing changed. I fixed it.
- Confidence flags: on 90 earlier days, flagged days had about 19% higher error for LightGBM and about
  90% higher for the baseline. On the test days, LightGBM's "lower" days (8) had 46% higher error
  (57.1 vs 39.1).

## Limitations

- Factors overlap. Last week's same hour already contains the time-of-day pattern, so credit is shared
  between factors, and a small share does not mean a factor is unimportant.
- 3 of 168 cited reasons moved the forecast the wrong way (for example "same hour last week" was said
  to lower an 11 AM forecast by 58, but removing it raised it by 20). Likely cause: interactions, since
  the explanation averages over all combinations while the check removes one factor alone.
- The numbers quoted in a sentence cover one input per factor (for example the 7-day average) while the
  size of the effect covers all inputs of that factor, so a sentence can sound odd.
- The confidence flags look backwards. They cannot warn about the first day of a change (22 Dec, the
  start of the holiday dip) or about the weather of the day (9 Dec, rain), which is not known at
  midnight. For LightGBM the flag is only moderate, and its "low" flag on 25 Dec was cautious: the model
  missed by only 27 rentals per hour while the baseline missed by 189. I added the "day before a
  holiday" rule after 24 Dec failed in the test, so its test result is not independent evidence.
- All models over-forecast in the test period, mostly in Christmas week, and the 80% ranges covered 77%
  of hours (74% at peak hours), a little under target.
- Only 28 test days and one tuning window, so differences of a few points are noise.
- The what-if tab uses a separate weather-aware model and shows hypothetical weather only. The temperature
  scale is approximate because the dataset documents two different scalings.

## What surprised me

- Rescaling the target by recent demand, which I expected to handle the 2011 to 2012 growth, did worse
  than the plain target (MAE 57.5 vs 52.7).
- Prophet was slightly worse than "same hour last week" on MAE.
- Yesterday's weather was useless, and a weather forecast only helps when it is accurate to about 2C.
- The worst day, 24 Dec, was not marked as a holiday in the data.
- 22 Dec was labelled "clear" yet was the coldest and windiest of nine Saturdays; perfect weather cuts its
  error from 88 to 32. Bad weather is not only rain.
- My own validation of the explanations was wrong at first. Testing it is how I found out.