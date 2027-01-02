# Experiment 1F.2 — extending prices to 2013

**Keep the current training window for all four forecasts. Save the 2013 archive for stress tests and a five-session model for market shocks.** Adding three years helped the 59-input five-session peer forecast consistently against its own shorter version. It still only matched the simpler 25-input forecast after calibration. The main new finding is where the wider models work. They reduce five-session error on correlation jumps, at a cost on the much more common non-jump dates.

[Plan](PLAN.md) · [Methods and reproduction](METHOD.md) · [Data audit](prices/README.md) · [Final comparisons](evidence/policies.csv) · [All tests](evidence/scores.csv) · [Verification](verification.json)

## What changed

We recovered **702,989 of 704,160** scheduled quarter-hours across 30 stocks, five funds and SPY from January 2013 through December 2015. The original archive supplies all later observations. We kept its original stock universe, five-peer baskets, target definitions and evaluation rows. Following the existing 500-session warm-up, **the first usable forecast date moved from December 28, 2017 to December 29, 2014** in four industries. This added 17,928 training examples per one-session target and 17,856 per five-session target.

We tested all 59 quantitative inputs. The models retain the original missing-data rules. Fourteen premarket and aftermarket inputs are unavailable before November 2022 and their availability flags stay off. We used archived economic calendars, which lack complete historical revision records. The [price comparison](panel/overlap.csv) covers only January 2016. Mean absolute differences between the two feeds' realized correlation targets ranged from 0.0062 to 0.0208 by sector at one session and 0.0030 to 0.0074 at five. We used the new source for earlier training only.

## Recent forecasts after all adjustments

The primary comparison covers 24 stocks in Energy, Financials, Health Care and Industrials. We report the **percentage reduction in Fisher-z mean squared error** from July 2024 through June 2026. Positive values mean lower error. The first comparison isolates adding history at 59 inputs. The second answers whether the resulting model improves on the current forecast, which uses 59 inputs at one session and 25 at five. The final column extends training while keeping each current model's feature set.

| Forecast | 59 vs shorter 59 [95% interval] | 59 vs current [95% interval] | Current inputs with longer history vs current |
|---|---:|---:|---:|
| One-session ETF | −0.006% [−0.248, +0.217] | −0.006% [−0.248, +0.217] | −0.006% |
| One-session LOO | +0.085% [−0.177, +0.317] | +0.085% [−0.177, +0.317] | +0.085% |
| Five-session ETF | +0.036% [−0.941, +1.164] | −0.403% [−1.998, +1.272] | −0.148% |
| Five-session LOO | **+0.605% [+0.032, +1.253]** | −0.016% [−1.631, +1.765] | −0.771% |

Five-session LOO improved against its own 59-input reference in all four half-years and all five non-overlapping starting offsets. Its 20-session block interval widened to [−0.029%, +1.312%]. Its raw-correlation MSE improved by only 0.125% against that reference and worsened by 0.274% against the current 25-input forecast. The shorter 59-input model began 0.624% behind the current model on Fisher z. The extra training largely closed that gap.

**All 30 original stocks**, with the six semiconductor outputs fixed at their current values in every comparison, gave the following [results](evidence/policies.csv). The test contained 501 one-session dates and 485 five-session dates. All 8,744 protected earnings forecasts across the four targets remained identical.

| Forecast | 59 vs shorter 59 | 59 vs current | Current inputs with longer history vs current |
|---|---:|---:|---:|
| One-session ETF | −0.004% | −0.004% | −0.004% |
| One-session LOO | +0.064% | +0.064% | +0.064% |
| Five-session ETF | +0.026% | −0.298% | −0.110% |
| Five-session LOO | +0.444% | −0.012% | −0.565% |

## Where the five-session forecasts improved

For the 24 stocks, the longer 59-input models beat the current 25-input models on **23 jump dates in eight episodes**. A jump means realized market-wide average pair correlation rose by at least 0.15 relative to the prior five sessions. These labels are known only after the forecast. They cannot select a model in real time.

| Five-session test | ETF | LOO |
|---|---:|---:|
| All 23 jump dates | +5.551% | +6.737% |
| Excluding March 24–April 11, 2025, leaving 16 jump dates | +7.380% | +10.859% |
| Leaving out each episode in turn, range | +4.90% to +7.38% | +6.13% to +10.86% |
| Other 462 dates | −1.301% | −1.073% |

The shorter 59-input models already gained 2.954% and 5.214% on jump dates, respectively. Extending history at 59 inputs gained an additional 2.676% and 1.607% against those shorter models. The point estimates suggest a role for **both** feature breadth and extra history. Only eight episodes underlie these findings.

Before any corrections, longer 59-input predictions beat the shorter 25-input predictions by 1.413% for ETF and 1.688% for LOO. After applying earnings protection and calibration to both sides, the relative effects were −0.109% and −0.079%. Skipping the later adjustments would be costly. With earnings protection alone, the longer models trailed the fully adjusted current forecasts by 3.712% and 4.360%. See [stage comparisons](jump/attribution.csv) and [comparisons against the final benchmark](jump/paired.csv).

## Semiconductors

SOXX accounted for **1,078 of 1,171 missing quarter-hours**. Only 75 complete semiconductor basket sessions were available in 2013. No bars were filled or replaced. After rolling feature checks, the first strict training labels were June 9, 2016, adding 2,352 examples per forecast. The earlier prices contributed to feature history. An additional LOO test accepted complete peer features when the ETF features were missing, adding 1,788 one-session and 1,428 five-session examples starting January 5 and 9, 2015 respectively.

We scored just the six semiconductor stocks below. Every comparison uses 59 inputs on both sides. The pooled model allows other industries' histories to affect semiconductor forecasts. The middle column isolates the extra contribution from adding eligible semiconductor records after adding the other industries.

| Forecast | Extend four industries vs original | Add strict semiconductor rows vs four | Extend all five vs original |
|---|---:|---:|---:|
| One-session ETF | +0.367% | −0.137% | +0.230% |
| One-session LOO | +0.337% | +0.150% | +0.487% |
| Five-session ETF | −0.796% | −0.213% | −1.011% |
| Five-session LOO | −0.130% | +0.337% | +0.208% |

The incremental strict effects all have 95% intervals spanning zero. The relaxed LOO variant made things worse relative to strict training by 0.212% at one session and 0.311% at five. For the current 25-input five-session models, extending all five industries raised semiconductor error by 0.549% for ETF and 1.465% for LOO. The relaxed variant raised LOO error by 2.010% against the current forecast. Keep semiconductor history unchanged. The shorter 59-input five-session models alone gained 2.477% and 2.105% over 25 inputs on these six stocks, with wide intervals. This is a separate feature-selection question.

## Sensitivity to training length and market conditions

* **Depth.** Before holding semiconductor outputs fixed, the five-session 59-input LOO history gains on the other 24 stocks were +0.325%, +0.440% and +0.605% as the first label moved back to December 2016, January 2016 and December 2014. The last step contributed +0.166% [−0.028%, +0.326%]. The corresponding ETF gains were +0.021%, −0.330% and +0.037%.
* **Penalty selection.** Keeping each original five-session Lasso penalty fixed reduced the 25-input LOO loss from 0.771% to 0.036%. Re-estimating the penalty on the older samples accounts for much of this sensitivity. The ETF loss was similar either way.
* **Other checks.** Removing older LOO rows with incomplete core or regular-session lag inputs gave similar results. Extending the two 25-input smooth risk-weighted models from 1D raised ETF and LOO error by 0.436% and 0.780% against their matching shorter versions. See [additional fits](checks/scores.csv).
* **Historical stress.** On the same 24 stocks over 13 half-years from 2020 to June 2026, extra history reduced unadjusted 59-input error by 7.599%, 2.817%, 9.198% and 4.309% in the order of the first table. Removing 2020 shrank these to 0.136%, 0.262%, 0.266% and 0.528%. The original training sample was especially short when the pandemic began. These tests use the matched one-session search and precede calibration. They have gaps in 2021–22 and reuse development periods.

## Next experiment

Proceed to overnight shocks with the current models as controls. Test a modest blend toward the five-session 59-input forecasts using only information available at forecast time, such as prior volatility and overnight market and sector moves. Compare the short and long histories with identical signals. Evaluate ordinary-day costs, separate episodes, earnings protection and both error scales. The current evidence gives little reason to buy older data or to change the primary models. Trading stays paused and the reserved 2027 evaluation remains untouched.
