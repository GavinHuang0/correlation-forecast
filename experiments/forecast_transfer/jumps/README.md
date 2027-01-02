# Can we anticipate sudden increases in correlation?

**Validate the overnight SPY correction for five-session stock forecasts. Keep the jump warnings experimental.** News volume, article topics and existing FLAN features failed to deliver reliable early warning. The most useful information came from the direction and size of the SPY move before the usual 08:30 releases. It improved five-session stock forecasts even outside jump windows. Most of the severe underprediction during jumps remains.

The [original study](PLAN.md) and [follow-ups](FOLLOWUP.md) use the same historical archive. We left trading paused, the active registry unchanged and the 2027 test sealed.

## What counted as a jump

Our proxy for market-wide correlation is the equal-weighted average across all 435 distinct pairs of the same 30 stocks in five sectors. A jump is an increase of at least **0.15** relative to the last five completed sessions, such as 0.20 to 0.35. At each forecast we pooled 15-minute regular-session return cross-products over the next one or five trading sessions, starting that day, then normalized to correlation. The prior window uses the same estimator. This is a change in these stocks' co-movement. A very high but stable level does not count.

| Walk-forward test from January 2024 through June 2026 | One session | Five sessions |
|---|---:|---:|
| Forecast dates | 625 | 605 |
| Jump dates or window starts | 51 (8.2%) | 26 (4.3%) |
| Episodes | 48 | 9 |
| Jumps in 2025 H1 | 13 | 14 |
| Jumps in 2026 H1 | 4 | 0 |
| Jump examples in the initial training set | 23 | 3 |

We combined consecutive one-day hits and overlapping five-day windows into episodes. The five-day label excludes starts that cross a test half-year boundary. An episode can include gaps between positive forecasts. See [target counts](target_counts.csv), [training dates](fits.csv), [episode timing](episodes.csv) and [daily evidence](daily.csv).

## What was knowable by 09:00 New York time

- The [official calendar archive](calendar/README.md) contains 129 CPI, payroll and PPI releases and 30 Fed policy decisions over the feature history. It also covers selected other BLS releases. We allowed a 15-minute buffer after the recorded release time. Later releases, including afternoon FOMC decisions, normally entered the next forecast. The archive lacks validated first prints and contemporaneous consensus estimates. These tests measure timing and price reaction. A numerical macroeconomic surprise remains untested.
- [Pre-open prices](response/README.md) measure SPY overnight, the control interval from 08:15 to 08:30, and the response from 08:30 to 08:45. The latter ends 15 minutes before the forecast. On major release mornings the median absolute scaled SPY move rose from 0.063 before 08:30 to 0.338 afterwards. These changes could include other news. Stock coverage in the response window varied from 8 to 28.
- [News](news/README.md) covered 36 symbol queries. We retained 56,006 distinct daily headlines before 08:45 after deduplication. We tested volume, source mix, length and after-close activity separately from macro, trade, stress, fresh coverage, risk-off and surprise language. The number of stories dropped from 11,762 in 2024 H1 to 4,476 in H2. We also tested topic shares relative to the past 20 dates, publication through 08:59:59 and the existing FLAN common-event features. Published timestamps proxy availability. First receipt times and text revisions are unverified. FLAN rows are explicitly flagged for exploratory work.
- The final archived calendar lacks historical versions. Same-day afternoon and next-four-session schedule indicators are separate sensitivities with potential lookahead. The core early warning models use only the elapsed release times. The original stock forecasts retain their existing inputs.

## Jump probabilities

The primary model is a regularized logistic regression. Brier score is mean squared error of the jump probability, so lower is better. The reference uses prior 1-, 5- and 21-session correlations, the previous market return and its magnitude, relative volatility, log VIX and its change. The coverage control adds pre-open prices and news activity. The full model adds announcements, their price-response interactions and six news topics to that control.

| Model | One-session Brier | Five-session Brier | One-session hits / alarms | Five-session hits / alarms |
|---|---:|---:|---:|---:|
| Earlier jump frequency | 0.07506 | 0.04182 | 0 / 0 | 0 / 0 |
| Price history | 0.07552 | 0.04184 | 2 / 22 | 0 / 1 |
| Price history + announcements | 0.07550 | 0.04167 | 3 / 35 | 0 / 0 |
| Price history + pre-open prices | 0.07611 | 0.04222 | 3 / 28 | 1 / 4 |
| Coverage control | 0.07948 | 0.04339 | 12 / 85 | 1 / 9 |
| Control + macro | 0.07930 | 0.04319 | 11 / 85 | 1 / 10 |
| Control + news topics | 0.08104 | 0.04595 | 9 / 90 | 1 / 22 |
| Full | 0.08078 | 0.04558 | 9 / 82 | 1 / 26 |

Alarms use a fixed 20% probability threshold. The full model produced 73 and 25 false alarms. At equal retrospective budgets of the top 63 and 61 forecasts, price history caught 9 and 2 jumps, announcements plus price history caught 10 and 4, and the full model caught 6 and 1. The test-period ranking uses hindsight and serves only to compare discrimination.

**News.** Relative to price history, the full model raised Brier loss by 6.96% and 8.92%. The paired 95% date-block intervals for the increases were 3.61–11.87% and 3.80–21.28%. The five-session interval included zero after simultaneous adjustment. News topics alone added 1.97% and 5.90% loss over matched coverage and prices. Switching to normalized topic changes over pre-open prices still added 0.78% and 0.68%. The cached FLAN semantic features raised loss by 0.68% and 1.35% beyond the later publication window and assignment counts. A 20-session delay of the combined macro and topic inputs performed at least as well as fresh inputs.

**Announcements.** One-session jumps occurred on 11 of 86 major release mornings (12.8%) versus 40 of 539 others (7.4%). Five-session jumps occurred on 2 of 86 versus 24 of 519. The 44 mornings with both a major release and an unusually large 08:30 response yielded four one-day and zero five-day jumps. The calendar improved Brier loss by only 0.02% and 0.43% over price history. When the reference included the signed and absolute SPY overnight move, the five-session gain was 0.56% with a simultaneous interval of −0.14% to +1.27%. This last model issued zero five-day alarms at 20%. The one-day Fed schedule stood out with five hits in 20 decisions but requires an advance calendar we cannot verify historically.

**Stability.** The full model lost to price history on all five nonoverlapping five-day offsets. Omitting 2025 H1 raised its relative loss to 7.35% and 19.80%. At a 0.10 cutoff and in a separate 360 cross-sector-pair check, it lost at both horizons. At 0.20 it improved one-session loss 1.27% and worsened five-session loss 0.65%. The initial five-session fit had zero examples at that threshold. Full results are in [metrics and alert counts](market_metrics.csv), [paired intervals](market_scores.csv) and [sensitivity checks](sensitivity.csv).

## Can a relative warning help?

Probabilities drifted in the wrong direction. The full five-session classifier forecast 1.8% on average in 2025 H1 when 11.9% of windows jumped. It forecast 14.1% in 2026 H1 when none did. The price classifier's pooled five-session AUC was 0.497 but its AUC comparing positives and negatives within the same half was 0.713. The full classifier scored 0.480 and 0.689. See [half-year calibration](drift.csv).

We also estimated the future mean correlation with ridge regression and counted how often past training errors would put that estimate above the jump threshold. This uses information from every date and avoids fitting exclusively to a rare binary label. At a fixed 20% threshold the price-only version caught 18 of 51 one-day jumps with 86 false alarms and 8 of 26 five-day jumps with 28 false alarms. The corresponding full version caught 16 and 3. The one-day version with pre-open prices caught 17 with 57 false alarms.

A follow-up raised an alarm if this estimated probability exceeded the 90th percentile of its preceding 63 out-of-sample predictions. We began in July 2024 to allow enough history. The percentile rule can issue more than 10% alerts when forecasts drift.

| Rolling rule | Hits / jumps | False alarms | Caught at first positive forecast | Warned before first one-day jump |
|---|---:|---:|---:|---:|
| One session, price | 10 / 40 | 57 | 9 / 38 | — |
| One session, price + announcements | 12 / 40 | 61 | 11 / 38 | — |
| One session, full | 12 / 40 | 58 | 11 / 38 | — |
| Five sessions, price | 13 / 23 | 70 | 6 / 8 | 4 / 5 |
| Five sessions, price + announcements | 13 / 23 | 71 | 6 / 8 | 4 / 5 |
| Five sessions, full | 13 / 23 | 65 | 6 / 8 | 4 / 5 |

For advance credit, the origin had to be positive, precede the first daily jump in the episode and include that day within its five-session window. Only five of the eight episodes in this shorter sample offered that opportunity. All three five-day rules caught the exact same 13 starts. See [ranking and matched alerts](ranking.csv). The AUC columns there use all test dates, with the within-half measure weighted by the number of positive-negative pairs. The alert columns use July 2024 onward.

**Two simple warnings.** An unusual premarket SPY gap and unusually high combined trade, stress and headline-topic shares coincided on 14 mornings. Both inputs had to exceed their own preceding 20-session 90th percentiles. There were five one-day jumps (35.7% precision but only 9.8% recall), falling to two in 11 alerts outside 2025 H1. Both five-session hits were in April 2025. The rule missed the first forecast of every five-session episode. In contrast, the gap alone caught six five-session starts with 79 false alarms. See the [rule comparisons](warnings.csv).

**April 2025.** On April 1 the next five sessions' correlation rose from 0.313 to 0.724. The full classifier assigned 2.0% probability. It remained below 3% on every April 1–7 forecast covering April 7. Neither the price nor full rolling probability rule fired on those dates. Trade-related article counts rose from 3, 1 and 3 on April 1–3 to 12 and 20 on April 4 and 7. The joint gap and news rule caught those last two daily jumps. The broader overlapping episode had already begun on March 27.

## Forecasting the level and correcting individual stocks

Pre-open prices reduced squared error of the mean pairwise correlation forecast by 3.59% and 4.15% over prior price history. The portion through 08:30 contributed 1.92% and 4.03%. The following 15 minutes added 1.71% and 0.12% relative to the 08:30 model. Adding announcement flags and interactions to the pre-open prices gained another 0.66% and 0.08%. Adding raw news topics to matched coverage and prices cost 1.81% and 5.39%. This is a different objective from assigning a jump probability.

For the individual stocks we used the [previous research models](../residuals/README.md), keeping the protected one-day ETF baseline and the combined model with repeated company bias for the other three. The following numbers are percentage reductions in Fisher-z MSE versus those forecasts. Each adjustment is estimated on prior unprotected mean errors by date. The scores include every forecast from July 2024 through June 2026, totaling 59,160 rows. All 8,744 earnings-protected rows matched the original baseline exactly in every candidate.

| Incremental stock adjustment | One ETF | One peers | Five ETF | Five peers |
|---|---:|---:|---:|---:|
| Through 08:30, including overnight | 0.20 | 0.11 | **0.87** | **0.92** |
| Same block delayed 20 sessions | 0.10 | 0.07 | −0.04 | 0.03 |
| SPY overnight direction and size alone | 0.14 | 0.13 | 0.85 | 0.92 |
| Signed overnight return alone | 0.13 | 0.09 | 0.71 | 0.72 |
| Absolute overnight return alone | 0.01 | 0.03 | 0.11 | 0.17 |
| 08:30–08:45 reaction beyond earlier prices | −0.04 | −0.09 | −0.08 | −0.004 |
| Macro beyond coverage and price controls | −0.01 | 0.09 | 0.05 | 0.25 |
| News topics beyond controls | −0.22 | −0.10 | −0.38 | −0.18 |
| Combined macro and topics beyond controls | −0.21 | −0.01 | −0.41 | −0.08 |
| FLAN semantics beyond late news and assignment counts | −0.17 | −0.30 | −0.32 | −0.43 |

**Why the early price block helped.** Excluding the overnight SPY move left only 0.04% and 0.06% five-session benefit. On the 35 starts following an overnight SPY decline of at least one trailing volatility unit, the early price block reduced ETF and peer MSE by 4.14% and 4.81%. Mean forecast-minus-actual bias moved from −0.126 to −0.102 and −0.147 to −0.120 z. Gains also held outside major release mornings at 0.81% and 0.87%.

**Where it held up.** Five-session gains were positive in all four halves and on four of five staggered offsets. They were 0.68% and 0.71% excluding 2025 H1, 0.55% and 0.60% excluding windows containing April 7, and 0.64% and 0.65% in raw correlation MSE on all dates. The simultaneous 95% intervals within the incremental adjustment family were +0.05% to +1.69% and +0.05% to +1.79%. These intervals do not correct for choosing the earlier research models on this same history. The same early block lowered error 0.84% and 0.91% using the earlier five-session baselines instead.

**How much remains.** On the 23 five-session jump starts, the early block reduced MSE by 3.39% and 3.63%, versus 0.48% and 0.48% on the remaining 462 starts. Mean bias on jumps was still −0.243 and −0.269 z. For one session, the early block made jump-date error **0.98% and 1.89% worse** even though the overall point estimates improved slightly. The one-session intervals include zero.

The incremental macro adjustment improved jump-date errors by 1.23–1.85% across all four targets but hurt on non-jump dates. We tested applying macro, text or joint shifts only during rolling alerts. On top of the early price block, every additional change in overall MSE was below 0.09% in magnitude. No alert gate delivered a clear incremental gain. See [paired stock comparisons](stock_scores.csv), [absolute metrics](stock_metrics.csv) and [subgroups](stock_sensitivity.csv).

## How to interpret the evidence

We would carry two candidates into an independent validation period. Compare the six early price features with the two overnight SPY features for five-session corrections. Track a rolling price-based warning separately and measure whether publication-timestamped releases give earlier warnings at a matched false-alarm budget. For the next macro test, archive the first reported value, its receipt time and the contemporaneous expected value or a forecast frozen beforehand. For news, collect first-seen timestamps and distinguish new announcements from stories describing moves already underway. Do not promote the current alert or retune its threshold on this history.

### Estimation and reproduction

In the tables, `jump`, `small`, `large` and `cross` refer to the direct classifier at the primary, 0.10, 0.20 and cross-sector thresholds. `mean` predicts the future average correlation and `tail` derives a probability from its errors. `pre` ends at 08:30, `reaction` at 08:45, `control` adds news coverage, and `full` adds both topics and announcement features. In stock outputs, `t1` and `t2` denote one and five sessions, `loo` is the stock's five equally weighted sector peers, and `add_pre` is the incremental 08:30 adjustment. Fold 09 is 2024 H1 and fold 13 is 2026 H1. Positive values of `gain` mean less error.

- Fit each half from earlier completed labels, beginning with November 2022 through December 2023 less 20 dates for delayed controls. Use 2024 H1 to start the stock residual fits. All features are standardized on training history, clipped at four standard deviations, with constant columns set to zero. Logistic models use half a positive and half a negative at the training center and a slope penalty of 0.05 times the training count. Mean forecasts use ridge with 0.5 times the count. The tail check uses the empirical in-sample residual distribution, so its absolute probabilities may be overconfident. Its intercept-only counterpart still conditions on the previous five-day level.
- Stock corrections use a ridge penalty equal to the training count. Incremental shifts subtract predictions from a fitted control regression from those of the augmented regression, leaving the prior stock model as the anchor. Separate positive-only warning adjustments shrink previous mean errors on flagged dates using 20 zero-error observations. Subgroup exclusions change scoring only. Five nonoverlapping offsets use the full exchange calendar modulo five.
- All intervals resample 2,000 paired blocks of dates inside each half, retaining all stocks from each date. The main block length is 10 sessions with a 20-session check. Simultaneous bands use the maximum standardized deviation within each named family, horizon and outcome or stock target and scale. These are conditional on the fitted forecasts. With nine five-session episodes, inference on rare jumps remains weak. No dates beyond June 2026 entered training or evaluation.
- Use the existing local archives and earlier forecast transfer outputs. [Target provenance](targets.json), [market files](models.json), [stock files](stock_inputs.json) and [verification](verified.json) record the inputs and checks. Market forecasts and stock adjustments are under the output directory (`outputs/forecast_transfer/jumps`). Run from the project root in PowerShell.

```powershell
foreach ($stage in 'targets','calendar','response','news','models','evidence','stocks','verify') {
    .\.venv-training\Scripts\python.exe -m "scripts.jump_$stage"
    if ($LASTEXITCODE -ne 0) { throw "Jump study failed at $stage" }
}
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_jump*.py'
```
