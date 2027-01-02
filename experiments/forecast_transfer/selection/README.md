# Quantitative benchmark selection, 4A–4D

**Use the four frozen v1 forecasts for the next news comparison.** Equal-weight combinations worked best under our ETF selection rules. Both peer forecasts use risk-weighted training with a daily 252-session calibration and a refitted overnight adjustment. The largest remaining problem is underprediction when many stocks suddenly move together.

[Selected scores](chosen.csv) · [Frozen manifest](frozen/v1/manifest.json) · [Selection plan](PLAN.md) · [Methods and reuse](METHOD.md) · [Robustness](robustness/README.md) · [Verification](verification.json)

## What changed

The table gives **percentage reductions in mean squared Fisher-z error**. Each comparison uses exactly the same stocks and dates as its reference. A positive number indicates lower error. The total gain is calculated directly from the original registered quantitative forecasts, excluding any news adjustment. The incremental gain uses the [previous 2C choices](../scorecard/through_2c.md). It is a different denominator.

| Forecast | Frozen specification | vs 2C [95% interval] | vs registered [95% interval] | Raw correlation MSE gain vs 2C |
|---|---|---:|---:|---:|
| One-session ETF | Three equal weights | +0.188% [+0.054, +0.305] | +4.144% [+3.096, +5.177] | +0.127% |
| One-session LOO | Risk models and reduced SPY path | +0.472% [−0.026, +1.071] | +5.139% [+3.585, +6.600] | +0.587% |
| Five-session ETF | Four equal weights | +0.566% [+0.084, +0.964] | +14.471% [+11.279, +17.693] | +0.605% |
| Five-session LOO | Risk models and reduced SPY path | +0.440% [−0.212, +1.260] | +17.158% [+13.521, +20.718] | +0.379% |

LOO uses the equally weighted returns of the other five stocks in the industry. ETF uses the industry fund. The 30-stock panel contains 501 one-session dates and 485 five-session starts from July 2024 through June 2026. Intervals are paired 10-session moving-block intervals. Both ETF comparisons with 2C also have positive pointwise lower bounds at 20 sessions. **After accounting for the set of comparisons against 2C, all four intervals include zero.** We reused development dates for model selection. The much larger gains over the original registered forecasts are more convincing than the ordering of close contenders.

## 4A. Compare the earlier models

We reproduced all 216 saved comparisons on the previous shortlist. We also added hard risk weighting alone, smooth weighting with short calibration, daily 252-session calibration alone and a longer-history control with semiconductor outputs protected. Among 17 prior specifications, the best mean errors came from four different approaches.

| Forecast | Best archived model by mean error | Gain vs registered | Prior 2C choice | Frozen v1 |
|---|---|---:|---:|---:|
| One ETF | Risk and recency, separate calibration speeds | 4.226% | 3.964% | 4.144% |
| One LOO | Hard risk choice, daily 252-session calibration | 4.905% | 4.689% | 5.139% |
| Five ETF | Hard risk choice, daily 63-session calibration | 14.319% | 13.985% | 14.471% |
| Five LOO | Overnight adjustment and fixed 50% history blend | 16.857% | 16.792% | 17.158% |

For one-session ETF, the archived mean-error leader raised jump-date error by 2.981% versus 2C. That tradeoff ruled it out under the plan. The [screen](screen.csv) retains every candidate and every reason for exclusion, including those with lower overall errors than the frozen choices.

## 4B. Test combinations

We compared 42 specifications per forecast including the previous choice under its original name. The comparisons covered 17 archived specifications, nine combinations of risk models and overnight corrections, eight fixed blends or changes to the SPY signals, two approaches to updating weights and six announcement tests.

### What the frozen models do

* **One ETF, mix_three.** Average three Fisher-z forecasts. The first is the existing overnight forecast. The second replaces its market adjustment with the reduced SPY path and uses a 25% longer-history model weight where available. The third is the hard risk choice, daily calibration with a 252-session half-life and half of a newly fitted market, industry and stock overnight adjustment.
* **Five ETF, mix_four.** Average the existing lag-driven 2C blend, the reduced SPY path with 25% longer-history weight, and two risk-weighted forecasts with the refitted half-strength overnight adjustment. Their daily calibration half-lives are 252 and 63 sessions.
* **Both LOO forecasts, hy_path252.** Train separate lower- and higher-risk models. Select one per stock from lagged VIX, stock volatility and peer correlation. Update calibration daily with a 252-session half-life. Refit the full-strength overnight correction on that model's earlier errors, keeping the SPY path, sector and stock terms and omitting the market breadth block. The one-session and five-session estimates are trained separately.

The 75% pooled and 25% industry weights operate inside the base models. The 25% longer-history weight in the ETF combinations is a separate choice. The six semiconductor stocks keep the original history. All four forecasts retain the earnings adjustment.

### Other contenders

| Alternative, incremental Fisher-z MSE gain vs 2C | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Reduced SPY path with lag-driven history blend | +0.045% | +0.055% | +0.202% | +0.252% |
| Risk weighting, 252-session calibration, original overnight adjustment | +0.164% | +0.421% | +0.284% | +0.173% |
| Same, overnight adjustment refit on own errors | +0.168% | +0.415% | +0.279% | +0.177% |
| Same, reduced path at full weight | +0.223% | +0.472% | +0.499% | +0.440% |
| Equal parts 2C and 63-session risk forecast with refitted correction | +0.415% | +0.307% | +0.624% | +0.388% |
| Three-way equal blend | +0.188% | +0.263% | +0.319% | +0.246% |
| Four-way equal blend | +0.361% | +0.352% | +0.566% | +0.386% |
| Select the best of four on earlier completed halves | +0.241% | +0.413% | +0.229% | +0.043% |
| Estimate four weights on earlier completed halves | +0.314% | +0.330% | +0.272% | +0.392% |

Refitting the overnight correction alone had little effect. Changing its inputs and weight together helped the peer models. A [separate decomposition](hybrid/README.md) shows how much came from dropping breadth and how much came from using the full correction. The selected ETF blends improved on their strongest individual components by only 0.020% and 0.003%. Average correlations among their component errors were 0.998 and 0.996. Diversification helped most with consistency.

The best one-session ETF combination by overall error, an even split between 2C and the risk/recency model with refitted overnight corrections, gained 0.485% overall but lost 1.017% on jumps. The leading five-session ETF combination gained 0.624% overall but lost 0.469% on jumps. The fixed decision rule excluded both. The adaptive alternatives only had three weight updates.

[Paired comparisons](scores.csv) · [Absolute error and bias](metrics.csv) · [Mixtures vs members](diversification.csv) · [Adaptive weights](weights.csv) · [After initialization](later.csv)

### Announcement checks against the frozen models

After locking v1 we refit the announcement adjustments on each chosen forecast's prior errors. These are **additional percentage reductions relative to v1**. The price correction uses all 85 eligible report mornings without requiring survey coverage. The PPI signal changes only the 23 eligible producer-price dates.

| Additional correction | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| PPI surprises | +0.038% | +0.025% | +0.034% | +0.033% |
| Release calendar and prices | −0.023% | −0.073% | +0.028% | +0.086% |
| Both | +0.010% | −0.054% | +0.060% | +0.117% |

Both five-session combinations improved in every half. Every simultaneous interval against v1 spans zero. PPI was selected after inspecting the same dates in experiment 3. Keep these as [secondary checks](report_tests/scores.csv), outside the frozen benchmark.

## 4C. Stress testing

All four choices improved overall after separately removing any one stock, sector, half-year, date or jump episode. They improved in 4, 5, 5 and 3 of five industries and on 19, 23, 22 and 17 of the 30 stocks respectively. All 8,744 protected forecasts were identical to 2C. Five-session LOO regressed in Financials and Energy.

| Comparison vs 2C | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Fisher-z MSE gain, ordinary dates | +0.169% | +0.383% | +0.643% | +0.199% |
| Fisher-z MSE gain, jump dates | +0.373% | +1.343% | +0.042% | +2.013% |
| Raw correlation MSE gain, jump dates | +0.325% | −1.697% | −1.236% | −0.444% |
| Fisher-z MSE gain, all windows outside spring 2025 shock | +0.167% | +0.227% | +0.462% | +0.010% |
| Fisher-z MSE gain, jumps outside spring 2025 shock | +0.165% | −0.978% | −2.695% | −1.753% |

A jump is a rise of at least 0.15 in the mean of the 435 pair correlations versus the preceding five sessions. There were 40 one-session jump dates and 23 five-session starts spanning only eight five-session episodes. Removing outcomes touching March 24–April 11, 2025 changes the picture materially. On jump dates the new five-session forecasts still underpredict raw correlation by an average of 0.081 for ETF and 0.097 for LOO.

**Keep the prior 2C predictions as a second reference for news tests.** For five-session LOO also retain path_lag as a robustness check. It gained 0.252% overall and 0.132% outside the spring shock, with improvements across all five industries and all five offsets. See [4C details](robustness/README.md).

## 4D. What the freeze covers

The [versioned manifest](frozen/v1/manifest.json) pins four historical reference series and their recipes. The [loader](../../../scripts/selection_benchmark.py) validates file digests and complete join keys. Forecast files omit outcomes and future jump indicators. The 09:00 Eastern historical cutoff includes some inherited inputs ending at 09:00. The new overnight adjustments use data through 08:45. Actual delivery at the forecast instant remains unverified. No production model, trading state or reserved 2027 evaluation was changed.

Use v1 for paired news comparisons with identical dates, stocks and protected earnings windows. Score both Fisher z and raw correlation, separately on jump and non-jump dates, and show results with the spring shock removed. This gives a direct test of whether news can reduce a persistent weakness in the quantitative forecasts.
