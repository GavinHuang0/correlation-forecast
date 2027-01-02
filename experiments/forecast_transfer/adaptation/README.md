# Experiments 1D–1F — how much of the past to keep

**Keep the full training history. Test daily calibration and market-condition weighting alongside the current forecasts. Defer paid data.** The clearest improvement in the complete forecasting process was for five-session ETF when the model blended forecasts according to lagged risk. The strongest historical result was for five-session LOO before calibration. Neither improvement solves the underprediction during sudden correlation increases.

We used the original 30 companies and their unchanged five-peer and ETF targets. The complete models cover July 2024 through June 2026. The historical stress test starts in January 2020. The older-price pilot is a separate test on 12 companies in two industries. No trades, purchases or model registrations were made. The reserved 2027 evaluation remains untouched.

[Plan](PLAN.md) · [Methods and reproduction](METHOD.md) · [Stress tests](stress/README.md) · [Older-price pilot](pilot/README.md) · [Data sources and pricing](sources/README.md) · [Checks](verification.json)

## 1D — training weights and calibration

All tables use **percentage reductions in Fisher-z mean squared error**. Positive values mean lower error. The following rows compare with the existing tuned 75% pooled / 25% industry forecast, after all corrections. The base training comparisons use a fixed shallow-tree search for one-session predictions, whereas the earlier tuned benchmark used a broader search. The first row shows that difference. The [complete table](evidence/scores.csv) also compares the training methods against an identical search.

| Experiment | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Matched expanding control | −0.087% | −0.040% | 0.000% | 0.000% |
| Rolling three years | −0.570% | −0.469% | −1.044% | −1.403% |
| Rolling five years | −0.042% | −0.001% | +0.143% | +0.295% |
| Base training half-life of 126 sessions | −1.031% | −1.098% | −4.375% | −5.213% |
| Base training half-life of 252 sessions | −0.713% | −0.451% | −1.675% | −2.653% |
| Daily calibration, 63-session half-life | +0.308% | −0.157% | +0.494% | +0.138% |
| Daily calibration, 252-session half-life | +0.102% | +0.074% | +0.220% | +0.211% |
| Smooth risk weighting | +0.025% | +0.331% | **+0.305%** | +0.171% |
| Hard risk threshold | +0.045% | +0.349% | +0.274% | +0.242% |
| Hard threshold and daily 252-session calibration | +0.156% | +0.440% | +0.541% | +0.501% |

### 1D.1 — retaining training examples

At five sessions every exponential decay from six months to four years raised error. Even a 25% floor on the one-year decay increased ETF and LOO errors by 0.627% and 0.490%. Giving full weight to high-VIX examples while discounting ordinary history helped ETF slightly but hurt LOO. A simple average of three-year and expanding forecasts failed to beat the tuned model on any target.

The five-year rolling models had slightly better five-session Fisher-z results. Both gains reversed on raw correlation error and outside the first half of 2025. Keep expanding history as the control.

### 1D.2 — updating estimates of bias

Daily updates recalculated stock-level errors as soon as each target finished. Earnings effects were estimated on earlier halves and every protected forecast was preserved. The 21-session update increased error on every target. Updating with a 252-session half-life improved all four by 0.074% to 0.220%, though each interval includes zero. Compared with **freezing the same 252-session estimate** for a half-year, daily updates gained 0.299%, 0.068%, 0.427% and 0.207% in table order.

We also tried separate market, sector and stock half-lives, faster updating after large errors and shrinkage toward longer histories. Faster market adaptation sometimes hurt during jumps. For example, 21-session market, 63-session sector and 252-session stock adjustments raised one-session ETF jump error by 2.92% and five-session ETF jump error by 1.97%.

An [earlier, simplified replay](earlier/scores.csv) used 2020 to accumulate forecast errors. From January 2021 through June 2024, daily updates with a 252-session half-life reduced error versus the same estimates frozen for each half by 1.555%, 1.095%, 0.822% and 0.552%. The five-session LOO interval included zero. These are mechanistic comparisons without the later calendar, premarket and residual adjustments.

### 1D.3 — weighting by market conditions

We trained two models that emphasize different risk levels. Forecast-time weights depend on lagged VIX, stock volatility and five-session peer correlation. The smooth version blends the two forecasts. The hard version selects one of them.

**Five-session ETF** is the cleanest candidate for further testing. Smooth weighting reduced final error by **0.305%** with a pointwise 95% interval of [0.083%, 0.527%]. It improved three of four halves, all five non-overlapping starting offsets, raw correlation MSE by 0.141%, and error excluding 2025 H1 by 0.174%. Gains persisted in the 20-date resampling check. These intervals do not control the entire research program.

In [five-session checks with the same fitted models](gate/scores.csv), smooth weighting beat a constant equal blend before calibration by 0.304% for ETF and 0.213% for LOO over 2020–2026. After calibration in the recent sample, using lagged VIX alone or using a 20-session-old risk score was hard to distinguish from the smooth rule. The value of each individual signal remains uncertain.

### Combining the changes

The hard threshold with a daily 252-session update looked promising across the four tasks. We added this combination after the initial screening. Its pointwise intervals all include zero.

| Forecast | Gain [95% interval] | Raw correlation gain | Without 2025 H1 | Jump gain | Halves won |
|---|---:|---:|---:|---:|---:|
| One ETF | +0.156% [−0.207, +0.443] | −0.025% | −0.093% | +0.801% | 3/4 |
| One LOO | +0.440% [−0.055, +1.033] | +0.481% | +0.180% | +1.425% | 3/4 |
| Five ETF | +0.541% [−0.172, +1.189] | +0.385% | +0.662% | +1.169% | 4/4 |
| Five LOO | +0.501% [−0.108, +1.223] | +0.307% | +0.300% | +2.282% | 3/4 |

Both five-session gains were positive at all five non-overlapping starting offsets. The ETF version with a faster 63-session update gained 0.834% overall, but only 0.044% on jumps and lost one half. We prefer the 252-session candidate for a follow-up. One ETF should stay on its current specification. [Absolute metrics](evidence/metrics.csv) and [subgroup checks](evidence/segments.csv) include all candidates and references.

## 1E — what happened during stress

The [13-half historical study](stress/README.md) uses 172,176 eligible stock forecasts across the four targets per base configuration. Calendar and downstream corrections cannot be reconstructed on the same basis throughout. We also tested a 25-input ridge model and a three-lag model with denser coverage. Several March 2020 market-wide jump labels are unavailable, and four sectors have sparse rows in 2021 and early 2022. The report separates missing market observations, fully balanced dates and available stock-level forecasts.

* Smooth weighting improved five-session LOO base error by **0.566%** [0.362%, 0.787%] across 11 of 13 halves, all five industries and all five starting offsets. Gains averaged 1.148% on jump origins and 0.450% in quiet markets. Forecast minus realized correlation on jumps moved only from −0.0925 to −0.0921. A large bias remains.
* Removing the first half of 2020 from subsequent training increased five-session jump error by **1.440% for ETF and 1.723% for LOO**. Removing the first half of 2019 instead improved those jump scores. This check removed labels and retained feature histories. It supports preserving crisis examples already in the archive. It does not establish the value of an older crisis from another era.
* The one-session models behaved very differently in February–March 2020. Smooth weighting improved ETF by 9.19% but increased LOO error by 19.72%. A single regime rule for both one-session tasks could be costly in another abrupt shock.

## 1F — free historical data and the purchase decision

A [private pilot](pilot/README.md) aggregated public minute bars for all six original Financials and six Industrials stocks plus XLF and XLI. We obtained all expected 15-minute intervals for 2015 and August–December 2008, and checked a January 2016 overlap. Source differences include an individual return discrepancy of about 115 basis points. Keep the extracted bars in the separate research archive.

Using a reduced model with one-, five- and 21-session lagged correlations, the six-month refits changed only the earlier training examples. All evaluation prices came from the original archive.

| History added to the 2016-onward control | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| 2015 | +0.063% | +0.031% | +0.336% | +0.195% |
| August–December 2008 | −0.025% | −0.052% | −0.012% | −0.134% |
| Both blocks | +0.035% | −0.022% | +0.300% | +0.055% |

The primary 2024 H2–2026 H1 gains for 2015 all have intervals spanning zero and all reversed on jump dates. Across the longer 2020–2026 evaluation, 2015 improved five-session LOO by 0.246% [0.086%, 0.410%]. The early sample is encouraging enough to retain the free archive. **No paid acquisition is justified by these results.** We did not create a continuous 2005 archive or retrain the full model on the older prices.

The [source comparison](sources/README.md) covers the public archive, Alpha Vantage, Dukascopy and paid alternatives. In five sampled months from 2013 to 2015, four industries supported 79–82 of 84 possible within-month five-session windows. Semiconductors supported only 30, largely due to missing SOXX intervals. A future free extension should preserve valid sector dates independently. If pursuing a paid archive, first verify sample prices, ticker histories and how the vendor handles missing trades and early closes.

## Decision and checks

Keep the tuned research baselines and carry smooth five-session weighting and the 252-session update into experiment 2 on overnight shocks. Compare each incremental shock feature against both the incumbent and a fixed adaptation candidate. Check jump bias and ordinary-day losses separately. Do not use realized jump classifications as live inputs.

[Verification](verification.json) covered 54 file hashes, 3,480 base fit records, 1,032 comparisons and 47 complete forecast variants on 59,160 rows each, including 8,744 unchanged earnings rows. Separate verification is documented for [stress](stress/METHOD.md) and the [older-price study](pilot/METHOD.md). The tests reuse retrospective data. Prospective evidence is needed before promoting a candidate.
