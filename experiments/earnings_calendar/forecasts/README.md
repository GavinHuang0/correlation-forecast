# Earnings calendars and stock–sector correlations

**Extending coverage to all 30 companies improved five-session forecasts.**
Using the old report's release session to narrow the projected window did
not improve the date-only forecast. The strongest case for collecting
historical advance notices is on T2 ETF, where simple projections also
worked in the earlier and later samples.

## Forecast results

Gains below are percentage reductions in Fisher-z MSE against each active
route on identical 2024 H1–2026 H1 rows. Brackets give paired 95% intervals.
The date and timed arms each use two features. Both joint models include
stock effects and three current text features.

| Target | Legacy dates, 20 stocks | Dates, 30 stocks | Timed, 30 stocks | Joint with dates | Joint with timing |
|---|---:|---:|---:|---:|---:|
| T1 ETF | +0.023 | +0.104 [−0.043, 0.258] | +0.043 | +0.035 | −0.011 |
| T1 LOO | −0.003 | +0.119 [−0.060, 0.314] | +0.057 | +0.443 | +0.395 |
| T2 ETF | +1.055 | +1.991 [0.389, 3.608] | +1.869 | +2.828 | +2.719 |
| T2 LOO | +0.574 | +1.534 [0.071, 3.071] | +1.496 | +4.378 | +4.346 |

- **Coverage.** Against the legacy projections directly, the expanded
  date-only model gained 0.946% [0.070%, 1.904%] on T2 ETF and 0.965%
  [0.317%, 1.788%] on T2 LOO. Updating only the original 20 names gained
  0.030% and 0.027%. The new model gained 2.892% and 2.615% over the active
  routes when scored just on the ten additional companies. Both five-day
  date-only models won four folds in the full sample.
- **Projection timing.** The timed model gained −0.125% [−0.346%, 0.098%]
  and −0.038% [−0.273%, 0.230%] over the date-only model on T2 ETF and T2
  LOO. Relative to the four-week timing placebo it gained 1.873%
  [0.238%, 3.569%] and 1.371% [−0.110%, 3.025%]. Against a different
  company's timing inputs the gains were 1.178% and 1.080%.
- **Current text.** Adding the text features on top of stocks and timing
  gained 0.086% [−0.017%, 0.211%] on T2 ETF and 0.091% [0.004%, 0.199%]
  on T2 LOO. Adding timing on top of stocks and text gained 1.763% and
  1.440% respectively. Neither projected calendar alone established an
  improvement on the one-day targets.
- **Robustness.** On 2021–2023 the date-only model gained 2.459%
  [0.720%, 3.934%] on T2 ETF and 1.181% [−0.551%, 2.460%] on T2 LOO.
  Restricting the main tests to 2024 H2 onward gave 2.162% and 1.299%.
  Industrials and Financials contributed 1.63 points of the full 1.99%
  ETF gain. The timed joint model gained 2.719% [1.149%, 4.550%] on T2
  ETF and 4.346% [2.672%, 5.883%] on T2 LOO, with four and five fold
  wins. Excluding Energy left 2.170% and 1.575%. On the later four folds
  the corresponding joint gains were 1.028% [−0.870%, 3.124%] and
  3.517% [1.704%, 5.274%].

## Ex-post diagnostics only

The separate [oracle experiment](oracle_ex_post_only.csv) assumes perfect
foreknowledge of upcoming report dates, with or without the actual timing
category. The correction still learns its coefficient from earlier
out-of-sample errors. Each version uses one overlap flag. These diagnostics
cannot establish performance attainable with advance announcements.

| Target | Actual date vs active | Actual date and session vs active | Increment from knowing session [95% interval] |
|---|---:|---:|---:|
| T1 ETF | +0.419 | +0.327 | −0.092 [−0.294, 0.102] |
| T1 LOO | +0.450 | +0.352 | −0.098 [−0.377, 0.160] |
| T2 ETF | +4.322 | +4.883 | +0.587 [0.300, 1.014] |
| T2 LOO | +3.387 | +3.960 | +0.593 [0.264, 1.037] |

Both five-session oracles won all five folds on both targets. The
[alignment check](alignment_ex_post_only.csv) counted an overlap when
either 13- or 52-week projection flagged the forecast window. Against the
actual reaction session, narrowing the five-day projections increased
precision from 52.8% to 57.9% and reduced recall from 87.6% to 83.5%.
These counts refer to overlapping stock-day windows. One release can enter
several windows.

## What each model knew

- **Legacy** repeats the [previous 20-name experiment](../../forecast_review/reports/README.md)
  on all 30 names. Its two report flags are zero on the other ten. The
  updated-20 arm restricts the enlarged archive to the original names.
- **Date only** projects historical report dates by 13 and 52 weeks. Each
  lag gives a binary flag for whether the forecast horizon overlaps either
  the first exchange session on or after the projection or its following
  session. The second possible session allows for an after-close release.
- **Timed** also uses the historical report's own pre-market or post-market
  timing, assuming that timing repeats. A pre-market projection maps to the
  first session on or after the projected date. A post-market projection
  maps to the first session strictly after it. On a non-trading day both
  point to the next open session. Unknown timing keeps both date-only
  possibilities. A forecast is flagged when that session falls in its
  one- or five-session horizon.
- Each source report must be at least 60 days old when a flag fires.
  Forecast inputs exclude actual upcoming dates, release times, reaction
  dates, EPS and surprise values. A pre-market label cannot establish
  that news was available before 09:00 ET. The projections make no such
  assumption. The historical exchange calendar and retrospective event
  archive can reflect later revisions. This tests historical predictability
  and does not certify a point-in-time data feed.
- Timing placebos use 17 and 56 weeks. The wrong-stock control rotates the
  two timed flags to the alphabetically next name within the same sector
  and date. All controls are separately fitted.
- The **joint** model adds the timed flags to stock effects and three
  [current text features](../../forecast_review/news/README.md). It uses
  sum-to-zero stock intercepts within sector, plus sector-centered visible
  direct mentions, earnings language and previews. The joint placebo keeps
  those terms and shifts only the two historical lags.

## Evaluation

Use the saved [active quantitative forecasts](../../../models/active/registry.json)
for each target. Fit ordinary least squares without an intercept or tuning
to earlier out-of-sample Fisher-z errors. Refit once before each test fold
and check that every training outcome matured before the first test date.
The common warm-up drops the first 20 sessions of the news archive beginning
in November 2022. Tests span 2024 H1–2026 H1, with 18,750 rows on 625 T1
dates and 18,150 rows on 605 T2 dates. All 30 names appear each day.
The separate 2021–2023 tests use the unbalanced quantitative sample and
earlier out-of-sample errors beginning in 2020, without news or stock terms.

The [score table](scores.csv) gives matched percentage MSE reductions in
Fisher-z space, raw and transformed RMSE, and individual half-year gains.
The later sample starts in 2024 H2. Date and sector restrictions rescore
the same predictions without refitting. [Sector contributions](sectors.csv)
are percentage points of the pooled gain. Paired 95% intervals use 2,000
draws of ten-session date blocks within folds, seed 1729, retaining all
stocks on each sampled date. These are exploratory pointwise intervals.
The dates have been examined before and multiple comparisons are unadjusted.

## Reproduction

Use the local training environment and [cached inputs](inputs.json).

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.earnings_calendar_experiment
.\.venv-training\Scripts\python.exe -m unittest tests.test_earnings_calendar_experiment -v
~~~

The [runner](../../../scripts/earnings_calendar_experiment.py) writes
row-level predictions to the ignored outputs/earnings_calendar/forecasts
directory. It saves historical projections before computing the separate
ex-post diagnostics. The events hash covers only the four listed columns,
sorted by stock and reported date and serialized to CSV with LF line endings.
Additional timestamp annotations do not enter either calculation.
