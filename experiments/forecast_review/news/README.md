# Can the news correction distinguish a stock from its peers?

**The selected C6 formula loses stock identity.** Each of the 73,087
selected article, date and sector combinations reaches all six stocks. Moving
an article from the target role I to the peer role P leaves C − I − P
unchanged. No C6 input varies across stocks by more than 3.34 × 10⁻¹⁶
within any of 4,585 sector-dates. All six fields are available on 4,270
sector-dates after warm-up. The fitted C6 increment to the XGBoost forecast
is also constant to 10⁻¹². C6 can shift a sector together but cannot adjust
one company relative to another in Fisher-z space.

**Retain a separate company-specific component in the next experiment.**
A three-input rule using target mentions and earnings language shows a small
five-session gain. The evidence weakens on later dates and against stale
news. Keep this rule as a cheap comparator and leave the active routes unchanged.

## What the extractor actually receives

The [archive audit](audit.json) covers 55,197 article IDs from November 2022
through June 2026. The existing selection retains 50,488 and produces
438,522 stock assignments. Counts below distinguish articles from assignments.

- Of 36,900 selected target-idiosyncratic assignments, 17,103 (46.35%) lack
  a direct match under the existing alias/ticker rules applied to the text
  visible to the extractor. The upstream router also uses provider tags and
  the longer source text. The discrepancy measures exposure to missing
  evidence, not a verified rate of false tags. NVDA accounts for 8,622
  target-idiosyncratic assignments (23.37%).
- The router assigns 33,492 of 70,392 direct matches to the common role.
  Such an article can carry both firm and market information. The visible
  rule below accepts direct matches even in a common article. Only 13,165
  of 27,510 stock-days have any visible direct evidence, and 3,335 have
  visible direct evidence with an earnings keyword.
- All original duplication groups have size one. Among selected IDs, just
  69 repeat an exact model text on the same date and 101 repeat a headline.
  Across dates 2,098 texts recur beyond the first copy. These are exact
  matches, so syndicated paraphrases remain unmeasured.
- All recorded publication timestamps precede the 09:00 New York cutoff,
  including daylight saving changes. Of selected IDs, 2,013 arrive within
  the final 30 minutes and 5,489 have shortened descriptions. None of the
  assignments is certified as historically versioned or based on an
  effective-dated entity map. A cutoff check cannot establish first-seen
  availability or exclude later edits.

The [half-year breakdown](coverage.csv) shows a large change in the input
distribution. From 2024 H1 to H2, selected articles per session fell from
79.45 to 32.94, the share of stock-days with I coverage fell from 71.77%
to 35.76%, and the median original description grew from 128 to 274
characters. Source counts also fell from 11,677 to 4,459, so the selection
cap alone cannot explain the change. By 2026 H1 the median reached 447
characters. The archive alone cannot establish why this happened.

## Matched stock-specific forecasts

Each experiment adds only a **within-sector** correction to the applicable
[active quantitative forecast](../../../models/active/registry.json).
Positive values are percentage reductions in pooled Fisher-z MSE versus that
forecast, on identical test rows. The first three columns isolate which
signal enters the correction. The last two columns summarize the three-input
lexical model. [All comparisons](scores.csv) include per-fold gains and
RMSE in both z and correlation space.

| Target and anchor | FLAN I masses | Visible mentions | Mentions + earnings + preview | Paired 95% interval | Folds won |
|---|---:|---:|---:|---:|---:|
| T1 ETF XGBoost | −0.059% | +0.008% | +0.065% | [−0.014%, +0.160%] | 3/5 |
| T1 LOO XGBoost | −0.028% | −0.004% | +0.052% | [−0.013%, +0.130%] | 3/5 |
| T2 ETF ensemble | −0.140% | −0.006% | +0.207% | [+0.021%, +0.442%] | 4/5 |
| T2 LOO LASSO | −0.042% | −0.010% | +0.180% | [+0.046%, +0.366%] | 4/5 |

### What survives the controls?

- **Stock identity matters for these new features.** Against the same
  estimator fitted and scored with the alphabetically next stock's inputs
  within each sector, lexical features improve T2 ETF by 0.233%
  [0.038%, 0.493%] and T2 LOO by 0.217% [0.082%, 0.401%].
- **The value of freshness is uncertain.** Relative to a refitted 20-session
  lag, the corresponding gains are 0.197% [−0.041%, 0.482%] and 0.088%
  [−0.085%, 0.287%]. The stale LOO model itself gains 0.092% versus LASSO.
  Generic coverage or a recurring event calendar could explain some benefit.
- **Timing sensitivity is modest.** Removing the selection cap gives
  +0.203% and +0.181% versus the two T2 anchors. Using that full archive
  with publication at or before 08:30 ET yields +0.196% and +0.171%.
  The buffer drops the final half-hour of each original window, without
  reassigning dropped articles to another day.
- **The result is concentrated.** Restricting scoring to 2024 H2 onward
  leaves +0.082% [−0.060%, 0.267%] and +0.089% [−0.022%, 0.228%].
  Semiconductors account for 69.5% and 55.6% of the respective full-window
  net squared-error savings. Health care worsens in both.
- **The preview interpretation is tentative.** Against visible mentions and
  earnings alone, adding preview language gains 0.048% [−0.001%, 0.097%]
  for T2 ETF and 0.035% [0.005%, 0.070%] for T2 LOO. These regex indicators
  do not verify the company reporting, announcement date, or surprise.
- **Combining with the incumbent overlay remains inconclusive.** For T2 ETF
  the extra lexical correction on top of XGBoost + C6 improves on that overlay
  by 0.187% [−0.016%, 0.435%]. The combined forecast gains 0.243%
  [−1.405%, 2.047%] against the selected ensemble and wins just two folds
  against it. This comparison changes the underlying quant model as well.

## Design and reproduction

The [runner](../../../scripts/forecast_news_audit.py) uses the existing
semantic assignment corpus, selection, v4 joined panel and saved outer-test
quant predictions. It verifies assignment and text identities, recency
weights, date bounds, sector completeness and label maturity. Input file
digests are in the audit. No LLM calls or trading data enter this experiment.

1. For each stock-day sum the existing 12-hour half-life weights separately
   over direct articles, visible direct articles, visible direct articles
   with earnings cues, and the latter subset with preview language. Use
   log(1 + sum) per feature. Earnings cues include earnings, EPS, quarterly
   results and Q1–Q4 results. Preview cues include preview, ahead of, expected
   to, and to report. The tests use the headline plus bounded description.
   The separate FLAN branch takes the three current target-idiosyncratic
   soft masses from v4, untransformed.
2. Subtract each feature's same-day sector mean across all six stocks.
   This keeps the increment orthogonal to a shared sector shift. For the
   controls, rotate the three centered fields within each sector-date or
   shift them by 20 sessions per stock on the complete panel. Exclude the
   first 20 history dates from every fit so all arms share the warm-up.
3. Fit ordinary least squares without an intercept to prior out-of-sample
   errors. There are no tuned parameters. For each fold 09–13, use all
   earlier eligible folds through the preceding half-year and verify the
   latest training label ended before the next test. Test dates span 2024 H1
   through 2026 H1. The 625 T1 and 605 T2 test dates each have 30 stocks.
   T2 uses the already purged quant predictions. In the C6 add-on test, fit
   on the XGBoost residual history. Subtracting a common sector-date term
   leaves the centered OLS slopes unchanged on these balanced dates.
4. Compare forecasts with the v4 paired whole-date bootstrap, 2,000
   replicates of 10-session blocks sampled within folds, seed 1729.
   Intervals are pointwise and exploratory. These dates have been studied
   before. The preview ablation, post-2024-H1 restriction, sector attribution
   and combined overlay are follow-up diagnostics. No selection or multiple
   comparison adjustment is included.

Run from the project root with the local training environment and cached data.
The compact files here are regenerated and row-level forecasts remain under
the ignored outputs/forecast_review/news directory.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.forecast_news_audit
.\.venv-training\Scripts\python.exe -m unittest tests.test_forecast_news_audit -v
~~~

The [lagged earnings experiment](../calendar/README.md) tests a low-cost
calendar proxy and whether persistent stock effects explain the gain.
The next test should compare a verified as-of earnings calendar with a
target-conditioned extractor on the same firm, publication date and evidence.
Score target attribution, whether news is a preview or report, and the event
time before testing incremental forecasts. Include later, versioned dates
and retain the stale and wrong-stock controls.
