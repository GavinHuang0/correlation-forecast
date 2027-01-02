# Experiment 1A — how much training data helps?

**Keep the expanding training window and the 75% pooled / 25% industry blend as the research reference.** Five-session forecasts benefit materially from extending one to three years of history to the full sample. The difference between five years and all history is small and uncertain for the blend. Fully independent models are more sensitive to the number of stocks and years. We have little evidence that adding a seventh stock would help the blend.

**Next step.** A limited training-only expansion could test the remaining industry-size question. Keep six of the current stocks per industry as evaluation targets and compare six with, for example, ten training names on the same dates. Freeze the original peer baskets for existing stocks. Score the change both before and after calibration. Require a repeatable gain versus the current blended forecast, including on raw correlations, before rebuilding the entire archive. A 2005 backfill can wait for a reliable source and a historical eligibility rule.

## Training history

Each number below is the **percentage change in mean squared error in Fisher z** when limiting the base model's training history, relative to the same model using all available history. Positive values mean more error. All models in this table use all six stocks in each industry and the 25% industry blend, followed by the existing corrections. Intervals are pointwise 95% estimates from paired blocks of ten forecast dates.

| Forecast | 1 year | 2 years | 3 years | 5 years [95% interval] | All-history RMSE |
|---|---:|---:|---:|---:|---:|
| One session, ETF | +0.91% | +0.73% | +0.48% | −0.05% [−0.43, +0.52] | 0.3557 |
| One session, LOO | +2.36% | +1.34% | +0.43% | −0.04% [−0.35, +0.40] | 0.3643 |
| Five sessions, ETF | +6.99% | +2.54% | +1.04% | −0.14% [−0.60, +0.17] | 0.2139 |
| Five sessions, LOO | +9.26% | +5.16% | +1.40% | −0.30% [−1.14, +0.21] | 0.2263 |

- **Five sessions.** Full history beat both one and three years in every half-year and at each of five nonoverlapping starting offsets, for both targets. The intervals for these comparisons still excluded zero after allowing for the four window comparisons within each target. Excluding 2025 H1, one year raised ETF and LOO error by 8.11% and 9.62%. The five-year results reversed slightly on raw-correlation MSE, with increases of 0.20% and 0.15% versus full history. There is little basis to shorten the window.
- **One session.** Full history beat one year in only two of four halves. Omitting 2025 H1, one year actually lowered ETF and LOO error by 0.15% and 0.04%. In contrast, on the 40 dates when average market correlation jumped by at least 0.15, the one-year errors rose 7.90% and 11.45%. On the other 461 dates they rose 0.21% and 1.43%. These are descriptive splits based on realized outcomes. They do not indicate that we can identify jumps ahead of time.
- **Regime coverage.** On the 23 five-session jump origins, the five-year blend had slightly lower errors than full history for ETF and LOO, by 1.05% and 1.34%. Overlapping origins can represent one episode. These data cannot tell us whether adding 2008 would help. The short and long training samples also differ in feature availability and data quality.

### Why independent models struggle

Each cell gives the **extra error from shortening history**, relative to all history for that same model. The last column gives the **reduction** from blending versus using a purely independent base model, both with all history and all corrections.

| Forecast | 1 year, pooled | 1 year, separate | 5 years, separate | Blend gain vs separate |
|---|---:|---:|---:|---:|
| One ETF | +0.74% | +4.36% | −0.01% | +0.09% |
| One LOO | +2.16% | +6.16% | +0.10% | +0.07% |
| Five ETF | +8.80% | +11.75% | +2.46% | +0.21% |
| Five LOO | +10.33% | +22.85% | +2.21% | +1.38% |

The first three blend-versus-separate intervals include zero. For five-session LOO the gain is **1.38% [0.47, 2.25]** and holds in all four halves. At full width, independent five-session LOO base fits beat pooled by 2.56% before calibration. They lose 1.11% after the corrections. A limited number of stocks is one factor. The downstream adjustments also change which model wins. Any expansion should check the entire forecasting process.

## Stocks per industry

These tables report **percentage reductions in Fisher-z MSE** from increasing the number of stocks with training labels. Positive values mean lower error. To isolate the value of extra peers, we score the same stock-dates, averaging losses only over draws where that stock has training labels. All-history fits use all dates available at each forecast boundary.

### Current model families, before corrections

| Forecast | Pooled 2→6 | Blend 2→6 | Separate 2→6 | Separate 4→6 |
|---|---:|---:|---:|---:|
| One ETF | +0.25% | +0.08% | +0.41% | +0.25% |
| One LOO | +0.07% | +0.05% | +1.05% | +0.25% |
| Five ETF | −0.04% | −0.13% | +1.19% | +0.33% |
| Five LOO | +0.68% | +0.38% | +1.26% | +0.26% |

All four 2→6 blend intervals span zero. For the separate fits, the 2→6 intervals exclude zero for one LOO and five ETF. Only one LOO does so at 4→6. The 4→6 change in the five ETF blend was slightly negative at −0.24% [−0.44, −0.06]. This [check with the current estimators](width/README.md) uses six balanced rotations at two and four names. The intervals are conditional on these combinations. The 2→6 gains do not measure improvements relative to today's six-stock reference.

### Controlled ridge experiment, before corrections

The full [crossed grid](grid.csv) covers all 25 combinations of history and stock count for pooled, blended and separate fits on each of the four targets. Ridge lets us repeat many more combinations with identical model and feature definitions. In the last column the number of labels is fixed at five. We compare predictions when the forecast stock itself was among the five versus when its labels were omitted.

| Forecast | Blend 2→6 | Blend 5→6 | Separate 2→6 | Separate 5→6 | Blend, own labels included vs omitted |
|---|---:|---:|---:|---:|---:|
| One ETF | −0.01% | −0.02% | +0.45% | +0.02% | +0.10% |
| One LOO | −0.04% | −0.03% | +0.31% | −0.03% | +0.13% |
| Five ETF | +0.30% | +0.01% | +1.64% | −0.01% | +0.19% |
| Five LOO | +0.26% | +0.14% | +1.15% | +0.15% | +0.53% |

Adding a sixth name changes blended and separate MSE by at most 0.15% here. The small improvement for five LOO is uncertain. The 5→6 drop in one LOO blend performance is just 0.03%, though consistent. The missing-label comparison shows why mixing previously trained and omitted stocks can overstate the benefit of additional peers. An omitted stock still supplies prices to sector features and other stocks' targets.

The two dimensions interact. For instance, raising the stock count from two to six improved independent five ETF ridge by 4.92% with one year, 3.02% with three years and 1.64% with all history. Five LOO was less stable, including a 6.59% deterioration with three years. With six stocks, the one-year ridge blend lost 8.63% and 9.01% versus all history for five ETF and five LOO. The stronger result for time versus stock count therefore also appears within one estimator.

## What was held fixed

- [Experiment plan](PLAN.md) and [earlier industry comparison](../industry/README.md). Same 30 stocks in five industries, each stock's sector ETF and the equal-weighted leave-one-out (LOO) basket of all its other five peers. Changing training labels never changes a target. We used only project data for the fits. Trading stayed paused, the registered forecasts were unchanged and the 2027 holdout remained sealed.
- Four chronological test halves from July 2024 to June 2026. Each ETF and LOO target has 501 one-session or 485 five-session forecast origins across all 30 names, giving **59,160 stock forecasts** per complete comparison. Five-session outcomes stay within each half. These dates have been used for development. They are not a fresh confirmation sample.
- The windows are calendar years ending before each test half. Each includes the preceding six months of validation. We select settings in that period, then refit on the eligible training and validation rows. No outcome crosses a partition boundary. Earlier prices remain available for lagged features. All history starts with eligible labels on 28 December 2017, about 6½–8 calendar years by test time. Earlier years have gaps and extended-hours inputs begin in November 2022.
- [History fits](native/README.md) use a one-session Elastic Net / XGBoost blend with 59 inputs and five-session Lasso with 25. One-session fits use a common shallow tree configuration with validation-based stopping and blending, so the all-history reference differs from the prior unrestricted search. Compared with the earlier independently tuned 25% blend, the new all-history errors rose 0.09% and 0.04% for one ETF and one LOO. Both changes are uncertain. The five-session all-history forecasts reproduce the earlier models. One discarded penalty encountered a convergence warning on a sparse early validation fold. The longer retry confirmed the same winner.
- [Corrections](../../../scripts/learning_replay.py) use each model's own prior errors over the same available calibration history. Only the base training span changes. All variants retain the same **8,744 earnings-protected forecasts**. The full-history comparison does not measure the effect of cutting off lagged prices, earnings history or calibration data. Varying stock count was tested at the base stage only.
- [Ridge fits](../../../scripts/learning_grid.py) use 25 transformed predictors, training-only mean imputation, standardization and validation-selected penalties. Each of two through five names uses 60 [balanced draws](grid/assignments.csv) covering every subset within each industry equally often, paired randomly across industries. Six uses one draw. Each stock-date carries equal weight. Repeated assignments provide different training samples, not independent test periods.
- [Uncertainty](../../../scripts/learning_evidence.py) uses 2,000 paired resamples of ten consecutive forecast dates within half-years, keeping stocks together. Twenty-date intervals and joint bands over the four shorter windows or narrower samples are also reported. These are conditional on the fitted forecasts, dates and combinations. No adjustment covers every exploratory comparison. The [jump definition](../../../scripts/jump_targets.py) compares the mean of 435 pairwise correlations over the forecast horizon with its value over the prior five sessions.

## Extending prices to 2005

The [separate source audit](source/README.md) found a publicly accessible minute archive. Five instruments aligned well with local SIP returns in January 2016. In January 2005 the predecessor to SOXX had all 26 intervals on 12 of 20 sessions. Reuse permission and the full historical price construction remain unverified. AVGO, MPC and ABBV also lack continuous public trading histories back to 2005. No external data entered the experiment.

## Results and reproduction

[History and absolute errors](history.csv) · [Ridge grid](grid.csv) · [Paired comparisons](comparisons.csv) · [Sectors, jumps and offsets](segments.csv) · [Width scores](width/scores.csv) · [Verification](verification.json)

In the CSVs, `t1` is one session and `t2` is five. `z` is Fisher z and `rho` is raw correlation. `in`, `out` and `overall` distinguish inclusion of a stock's training labels. `excess_vs_all` in the history file uses all-history MSE as denominator. The comparisons file uses `gain = 100 × (1 − model MSE / reference MSE)`. To express a history comparison or its interval endpoints as excess error for the shorter sample, use `100 × gain / (100 − gain)` where the model is all history. The `industry_tuned` reference uses the earlier independently tuned 25% blend.

Run from the project root with the existing training, history, industry and adjustment archives. The [verification script](../../../scripts/learning_verify.py) checks input and prediction hashes, the stock-weighted loss identities, preserved earnings rows and 48 fold scores from direct scikit-learn refits of the shortest and longest histories at widths two and six.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.learning_grid
.\.venv-training\Scripts\python.exe -m scripts.learning_native
.\.venv-training\Scripts\python.exe -m scripts.learning_replay
.\.venv-training\Scripts\python.exe -m scripts.learning_width
.\.venv-training\Scripts\python.exe -m scripts.learning_evidence
.\.venv-training\Scripts\python.exe -m scripts.learning_verify
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p "test_learning*.py"
```
