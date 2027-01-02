# Correlation forecast review · 30 December 2026

**Test reporting dates and persistent stock errors first. Keep the active
models unchanged.** The current news correction loses the identity of the
company. It helps with average forecast bias over half-years, but the
controls give little reason to attribute that gain to timely news. A
better classifier alone cannot fix the way those scores are combined.

The experiments use saved out-of-sample forecasts from the [four active
routes](../../models/active/README.md). All forecast targets end by June
30, 2026. The trading studies and their forward test remain untouched.

## What improved over the active forecasts?

The primary metric is the percentage reduction in mean squared error
of Fisher-transformed correlation. Positive values are better. T1
forecasts one session and T2 forecasts five. ETF uses a sector fund.
LOO uses the other five stocks in the sector. Every column uses the same
test dates and training start within each row.

| Forecast | Earnings words and mentions | Projected report dates | Stock bias | Stock bias + dates | All three, with 95% interval |
|---|---:|---:|---:|---:|---:|
| T1 ETF | +0.07% | +0.02% | −0.12% | −0.09% | −0.04% [−0.39, +0.40] |
| T1 LOO | +0.05% | −0.003% | +0.29% | +0.28% | +0.33% [+0.01, +0.63] |
| T2 ETF | +0.21% | +1.06% | +0.77% | +1.85% | **+1.95%** [+0.67, +3.32] |
| T2 LOO | +0.18% | +0.57% | +2.76% | +3.33% | **+3.45%** [+2.09, +4.47] |

The [matched report-date trials](reports/scores.csv) label these rows
as full sample with reference base. The stock term estimates each company's prior average
error relative to its sector. The date flags project old report dates
forward by 13 and 52 weeks. The text terms use visible company mentions,
earnings language and previews. These are joint refits of simple linear
corrections to the registered forecasts. Each component's marginal
contribution should be measured by removing that component.

### Which results travel?

* **T2 ETF has a specific failure around earnings.** In the 20 covered
  stocks the ensemble overpredicted Fisher z by 0.140 when a five-session
  window overlapped an observed report day or its following session,
  versus −0.007 otherwise. Actual dates were used only for this
  after-the-fact check. Each forecast used reports at least 60 days old.
  The date-only correction gained 1.06% versus the ensemble, 1.10%
  versus a four-week timing shift and 1.28% versus the ensemble on
  earlier 2021–2023 tests. Financials account for 58% of recent savings.
  Only 20 stocks have dates, including no Industrials. Extending coverage
  and recording when schedules first became known is the next priority.
* **The largest gain depends on Energy.** The combined T2 LOO correction
  improves all five folds. Removing Energy from scoring reduces +3.45%
  to +0.47% [−0.66, +1.55]. For T2 ETF, starting after the mid-2024
  news coverage change reduces +1.95% to +0.50% [−0.92, +2.02].
  Adding text to the stock and report terms contributes only +0.10%
  [−0.02, +0.25] on ETF and +0.12% [+0.03, +0.23] on LOO.
* **Raw correlation needs its own evaluation.** The four routes
  overforecast raw correlation by 0.013 to 0.049 on average. A second-order
  adjustment to the inverse Fisher transform lowers T1 ETF raw MSE
  by 5.72% [4.88, 6.85] and T2 ETF by 4.26% [2.73, 5.85]. It preserves
  within-day ranks, raises mean absolute error on three routes and has
  no effect on the original z forecast. A simpler prior raw offset gets
  close. Test a separate raw conditional mean when squared error matters.

## What went wrong with news?

1. **The forecast formula erases stock identity.** Every selected story
   reaches all six stocks in its sector. Both target and peer mass enter
   C6 with a minus sign. Exchanging the two leaves the contrast unchanged.
   The largest within-sector difference across 4,585 sector-dates is
   3.33 × 10⁻¹⁶. About 46% of T2 ETF squared error varies between
   companies on the same sector-date. A shared adjustment cannot reduce
   that component in Fisher space.
2. **The published comparison is too narrow.** We reproduced all 18,150
   archived XGBoost + C6 predictions exactly. The gain of 1.384% against
   XGBoost shrinks to 0.056% [−1.444, +1.654] against the selected
   ensemble. Delaying the input by 20 sessions still gains 1.379% over
   XGBoost and assigning another sector's features gains 1.770%. In the
   first three folds the adjustment matches a validation-shrunk constant.
   Across all five folds, lower half-year bias accounts for the entire
   net gain. Day-to-day and between-sector losses increase slightly.
   Refitting C6 on the ensemble gains 0.679% against that ensemble,
   but just 0.009% [−0.472, +0.451] versus a score-quality and coverage
   control that still requires the LLM.
3. **The information reaching the extractor changes.** Selected articles
   per session fall from 79 to 33 between 2024 H1 and H2, while median
   description length rises from 128 to 274 characters. Of 36,900 target
   assignments, 46.35% lack a direct alias or ticker match in the
   supplied excerpt. This does not prove bad provider tags. The matching
   information can be absent from the excerpt. Publication times pass
   the cutoff checks, but first-seen times and historical revisions are
   unavailable.
4. **Model agreement and forecast value are separate questions.**
   We tested a free local [Qwen3-4B-Instruct-2507](qwen/README.md).
   Across 228 articles its direct mean macro-F1 was .237 versus .356 for
   FLAN and .366 for Llama. Training a small classifier on its scores
   using only the 72 development articles raised that to .397, with
   inconclusive differences versus both incumbents. On 158 exactly matched
   excerpts the direct four-group F1 was .467 versus .388 for the
   actual FLAN forecast extractor. Its soft scores had higher Brier loss.
   The supervised follow-up never enters historical forecasts. In the
   [post-release forecast test](qwen/README.md#post-release-forecast-test),
   Qwen's stock-specific event counts raised T2 ETF MSE by 0.14% versus
   quant and 0.08% versus FLAN. Both intervals include zero. Qwen was
   0.30% worse than simple earnings and mention cues. No Qwen route
   clearly beat its FLAN counterpart.

## Experiments and evidence

| Question | Test and decision |
|---|---|
| [Do C6 semantics matter?](c6/README.md) | Matched refits, time and entity substitutions, probability permutation, score quality, intercept, calibration and role counts. Keep C6 as a diagnostic. |
| [Can text identify a company?](news/README.md) | Preserve direct mentions and separate previews. Retain these low-cost baselines. Gains weaken after the coverage shift. |
| [Do old earnings stories anticipate dates?](calendar/README.md) | Moving historical article windows forward by 13 or 52 weeks adds little. |
| [Do historical reporting dates work better?](reports/README.md) | Test old dates with stock effects, text and timing placebos. First candidate for the five-session ETF route. |
| [Is the quant output calibrated?](quant/README.md) | Reproduced 13-fold metrics. Broader calendar, market breadth and premarket regressions raised z MSE. Prioritize raw output calibration and check stock effects on a wider universe. |
| [Can a local LLM improve the text signal?](qwen/README.md) | Score paired article views, then rerun stock-specific and sector forecasts on 8,001 post-release articles. |

## Interpretation and validation

The main tests fit corrections to mature, earlier out-of-sample errors.
Five half-year tests cover 2024 H1 to 2026 H1, with 18,750 T1 observations
on 625 dates and 18,150 T2 observations on 605 dates. Training dates
vary between studies, so use the paired contrasts within each study.
The Qwen forecast pilot has a shorter post-release history. Separate
earlier tests include as few as six stocks on some dates.

Intervals are marginal percentiles from 2,000 paired moving-block
resamples. All stocks on each date stay together. The default block has
ten dates and never crosses a test fold. These dates previously informed
model selection. Intervals condition on the fitted models and observed
regimes and do not correct for the many comparisons.

The [cross-run checks](sensitivity.csv) align exact stock, date, fold
and outcome keys and repeat the calculations with seed 724, changing
block lengths to 5, 10, 20 and 40 sessions. The T2 ETF joint gain over
the ensemble stays positive at both endpoints for all four. The
dates-only interval just crosses zero with 20-day blocks. Comparing
the joint model to the archived XGBoost + C6 directly gives +1.90%
[−0.09, +3.73] at ten days. Leaving 2024 H1 out of scoring reverses
that comparison to −0.94%. No replacement has cleared all checks.

For the next prospective comparison, freeze the current routes and
compare stock bias plus reporting dates with and without company-specific
text. Preserve the first-seen article, event time and schedule revision
at each cutoff. Distinguish the firm actually reporting from secondary
mentions, previews from releases and surprises from routine recaps.
Measure incremental loss over dates and stock effects, repeat with
stale and wrong-company text, and publish sector exclusions. Use fresh
forecast-only dates outside the reserved trading test.

### Reproduce locally

Each report above links to its code, compact outputs and data requirements.
The original private inputs, predictions and model weights are excluded
from Git. From the project root with the training environment, run

~~~powershell
$python = '.\.venv-training\Scripts\python.exe'
& $python -m scripts.forecast_quant_audit
& $python -m scripts.forecast_c6_audit
& $python -m scripts.forecast_news_audit
& $python -m scripts.forecast_calendar_audit
& $python -m scripts.forecast_reports_audit
& $python -m scripts.forecast_review_checks
& $python -m unittest discover -s tests -p 'test_forecast*.py' -v
~~~

Follow the [Qwen instructions](qwen/README.md#reproduction) for the
separate GPU extraction and CPU comparison. No run modifies the
forecast registry or trains a trading model.
