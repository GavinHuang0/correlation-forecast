# Checks after the initial market forecasts

The first run of the [original plan](PLAN.md) showed worsening Brier scores with the full news features. The full classifier assigned under 3% probability to each of the five April 1–7, 2025 starts. The pre-open block helped the mean forecast more than direct jump classification. We therefore add the following exploratory checks before scoring the individual stock adjustments.

- Reduce the sensitivity to changes in news volume. Use the unweighted share of headlines mentioning each of macro, trade, stress, fresh news and broad title cues with one extra count in the numerator and two in the denominator. Subtract its trailing 20-session average before fitting. Compare against pre-open prices without raw coverage levels.
- Reduce the number of fitted parameters. Measure the absolute change of SPY from yesterday's regular close to 08:45 in trailing volatility units. Compare prices plus this gap, plus release flags, and plus the normalized news changes. Include a prior-day-only calendar and a model using release flags alongside the full pre-open block without raw news counts.
- Inspect simple warnings triggered by a top-decile absolute gap, by a top-decile 08:30 response and by a top-decile average of trade, stress and title shares. Use the preceding 20 dates for each threshold. For clarity, the warning tests the share level against its recent history. The regression features separately subtract the historical average. Check intersections with releases and news. These rules produce warnings only, with no probability interpretation. Compare episodes at their first eligible forecast and the times of the individual one-day rises.
- For individual stocks apply a common shift from a ridge regression of prior daily unprotected Fisher-z residuals. Compare incremental shifts from adding release, text or combined features to matching controls. Include a simple positive adjustment on unusually large gaps using only the earlier mean residual on flagged dates, shrunk toward zero with 20 prior dates. Freeze protected rows. Do not optimize the size of adjustments, alert thresholds or lookbacks.

These are follow-ups motivated by observed errors, using the same historical sample. Treat gains as hypotheses for later validation.

## After inspecting the warning counts

The joint gap and news rule had five hits in 14 one-session warnings and the retrospective Fed schedule had five hits in 20. Add each to a small price model separately, and try a positive shift to existing stock forecasts on those dates using the same 20-date shrinkage. Check how often shifts were zero, separately score without 2025 H1, and retain the warning counts regardless of shift size. The Fed check assumes the decision date was known. Do not use either finding as independent evidence.

## After scoring the shifts

The pre-08:30 block reduced five-session errors on both stock targets. Decompose the incremental shift into the overnight move, control-period absolute SPY return, stock move magnitude and breadth, and the number of observed stocks. Compare each on its own and omitted from the block, plus the full block delayed 20 sessions. Assess vulnerability to the number of stocks observed and to April. As probabilities drift sharply across halves, compare within-half ranking and a warning above the preceding 63 out-of-sample forecasts' 90th percentile using the same July 2024 start for all models.

The overnight pair explained most of the change. Separate its signed and absolute inputs and split the scores by large positive or negative overnight moves of at least one lagged volatility unit. Also check whether results were concentrated on announcement dates.

As a final transfer check, test the same overnight pair in the direct market models. Measure whether adding announcements or normalized news to that small model helps jump prediction. Keep this separate from the original comparisons.

## Using alerts to decide when to adjust stocks

Across all four stock targets the incremental macro correction reduced error on realized jumps but increased error on other dates. As a last check, gate each of the incremental macro, text and joint shifts on the lagged 63-forecast threshold for the corresponding price-only or full continuous-model tail probability. Use the identical rule for both horizons and compare against the unchanged stock reference, the ungated shift and the 08:30 block alone. No threshold tuning. This test reuses the sample that motivated the gate.
