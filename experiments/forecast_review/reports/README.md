# Projecting earnings risk from old reports

**The best evidence for a reporting-date signal is on T2 ETF.** Projecting
old report dates by 13 and 52 weeks reduced Fisher-z MSE by 1.055% versus
the active ensemble. It also improved on the current text and stock effects
model by 0.987%. Test these calendar indicators before attributing a gain to
a language model. Keep the active routes unchanged pending a prospective
test with as-of release calendars.

## Results

The [paired comparisons](scores.csv) use 18,750 rows on 625 dates for T1 and
18,150 on 605 dates for T2. Gains are percentage reductions in Fisher-z MSE
relative to the corresponding active quantitative route. The joint model
uses stock effects, two report flags and three current text features.

| Target | Reports only | Stock effects only | Stock effects + reports | Joint [95% interval] | Joint wins |
|---|---:|---:|---:|---:|---:|
| T1 ETF | +0.023 | −0.119 | −0.093 | −0.036 [−0.391, 0.404] | 2/5 |
| T1 LOO | −0.003 | +0.288 | +0.283 | +0.332 [0.015, 0.630] | 2/5 |
| T2 ETF | +1.055 | +0.770 | +1.854 | +1.951 [0.673, 3.322] | 4/5 |
| T2 LOO | +0.574 | +2.757 | +3.334 | +3.446 [2.089, 4.475] | 5/5 |

### What is incremental?

- On **T2 ETF**, the two report flags alone won three of five folds,
  with an interval of [0.029%, 1.927%]. The 13-week flag alone gained
  1.072% [0.136%, 1.968%] and the 52-week flag gained 0.719%
  [−0.275%, 1.537%]. There is little evidence we need both. The reports-only
  gain was 1.552% on the 20 covered stocks and 1.409% [0.409%, 2.437%]
  across all stocks from 2024 H2 onward. The first two full folds lost
  ground, with gains concentrated in 2025 H2 and 2026 H1.
- Adding projected dates to stock effects and current text on T2 ETF
  improved MSE by 0.987% [0.015%, 1.853%]. Against an otherwise identical
  refit with dates shifted four weeks later, the gain was 0.999%
  [0.061%, 1.880%]. Adding current text to stocks and projected reports
  gained just 0.099% [−0.018%, 0.247%].
- On **T2 LOO**, adding reports to stocks and text gained 0.513%
  [−0.568%, 1.546%]. Adding current text to stocks and reports gained
  0.116% [0.029%, 0.231%]. Most of the improvement over LASSO was already
  present in the stock effects. The reports-only intervals for T2 LOO and
  both T1 routes include zero.

### Dependence on dates and sectors

| Joint vs active route | From 2024 H2 [95% interval] | Excluding Energy [95% interval] |
|---|---:|---:|
| T2 ETF | +0.497 [−0.919, 2.017] | +1.178 [0.180, 2.441] |
| T2 LOO | +2.817 [1.388, 4.034] | +0.470 [−0.657, 1.546] |

[Sector contributions](sectors.csv) show that Financials supplied 58% of
the T2 ETF reports-only gain. Excluding Financials leaves +0.537%.
Energy supplied 89% of the joint T2 LOO gain. These estimates depend
strongly on which names are represented.

An [earlier check](earlier.csv) reruns the two flags and the timing placebo
on 2021–2023, using earlier OOS errors from 2020 onward, without stock effects
or text. The unbalanced sample has 16,902 five-session rows on 729 dates.
T2 ETF gained 1.276% [0.0016%, 2.179%] over the ensemble and 1.250%
[−0.195%, 2.254%] over the placebo. It lost to the ensemble in the first
three folds and won in the final three. Financials contributed 1.242
percentage points, while Energy cost 0.366 points. All other targets'
intervals versus the active model crossed zero. These dates were used in
the original model selection.

### How well do the dates align?

The [retrospective diagnostic](ex_post.csv) uses realized report dates only
after producing the forecasts. For the 20 covered stocks, 1,194 of 12,100
five-session windows overlapped the observed report session or following
session. In those windows the T2 ETF ensemble overpredicted z by 0.140 on
average, versus a bias of −0.007 elsewhere. Either projected date flagged
1,594 windows including 1,044 overlaps, giving 65.5% precision and 87.4%
recall. On the shorter horizon precision fell to 52.3%. A single announcement
can affect several overlapping forecast windows. These metrics measure timing
agreement and cannot identify the session of the market reaction.

## Method

Use only the symbol and historical reported date from 840 Alpha Vantage
rows. Six Energy, six Financials, six Semiconductors and two Health Care
stocks have 42 dates each over 2016–June 2026. The remaining ten stocks,
including all Industrials, have zero report indicators. No earnings,
estimates or surprise values enter the model.

1. Project each previous reported date forward by 13 and 52 weeks. Roll to
   the first exchange session on or after the projection. Set one binary
   feature per lag if the one- or five-session forecast window overlaps that
   session or the following session, allowing for releases after the close.
   Every source report must be at least 60 calendar days old at forecast
   time. A timing placebo uses 17 and 56 weeks. The indicators remain
   uncentered so a missing archive cannot directly trigger a correction.
2. Compare these flags alone, with stock effects, with current lexical
   features and with both. The joint model fits all three blocks together.
   [Stock effects](../calendar/README.md) sum to zero within each sector.
   [Current lexical features](../news/README.md) are centered within sector
   and capture target mentions, earnings and previews before 09:00 ET.
   Refitting those coefficients can change forecasts for uncovered names.
3. Use the news audit's common 20-session warm-up from November 2022.
   Fit ordinary least squares without an intercept on earlier out-of-sample
   Fisher-z errors from the registered quantitative routes. Refit before
   each six-month block from 2024 H1 through 2026 H1. Reject training
   outcomes maturing on or after the first forecast and verify the
   exchange calendar reproduces each horizon. Score every arm on identical
   rows. Each interval uses 2,000 paired moving-block draws of ten sessions
   within folds, keeping each date's stocks together, seed 1729.
4. Rescore the same forecasts on the 20 covered names, on the four folds
   from 2024 H2 after the coverage change, and on the 24 non-Energy names.
   These are sensitivity checks. The calendar is reconstructed from
   historical exchange sessions and does not distinguish subsequent
   changes to exchange schedules. Neither historical report vintages nor
   announcement times nor advance schedules are available. A lag protects
   against direct use of this quarter's release but cannot exclude later
   revisions. The archive and inspected dates make the evidence exploratory.
   Intervals are pointwise with no search adjustment.

## Reproduction

From the project root with the [cached inputs](inputs.json), run

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.forecast_reports_audit
.\.venv-training\Scripts\python.exe -m unittest tests.test_forecast_reports_audit -v
~~~

The [runner](../../../scripts/forecast_reports_audit.py) saves row-level
forecasts to the ignored outputs/forecast_review/reports directory.
