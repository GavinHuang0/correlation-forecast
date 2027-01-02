# 1E — historical stress tests, January 2020 through June 2026

**Keep the long history for now.** Rapid decay hurt all four base forecasts. A smooth blend of models trained to emphasize different market conditions helped five-session LOO across 11 of 13 test halves, all five industries and all five nonoverlapping starting offsets. A rolling five-year fit also merits a further check for five-session ETF. These results precede the earnings and past-error adjustments, which can change the ranking.

We measured all 13 walk-forward halves for the original 30 stocks and the same peer and fund targets. The current model families made 44,058 eligible one-session forecasts and 42,030 five-session forecasts **per target**. We kept all eligible historical observations and also scored days when all 30 stocks were available. This retrospective study reuses development periods. The 2027 evaluation remains untouched.

## What improved and where

Gains are percentage reductions in Fisher-z MSE versus each forecast's expanding, uniformly weighted base training procedure. Positive is better. The first three rows shorten the history or discount old observations. Smooth combines high- and low-risk models using lagged conditions. Joint adds time decay with a 25% weight floor.

| Training rule | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Three years | −0.685% | −0.852% | −1.001% | −0.643% |
| Five years | +0.190% | −0.024% | **+0.358%** | +0.241% |
| 126-session half-life | −2.182% | −4.669% | −2.165% | −1.945% |
| Smooth risk weighting | +1.023% | −0.844% | +0.256% | **+0.566%** |
| Joint risk and time weighting | +2.046% | −0.777% | −0.135% | +0.346% |

* **Five-session LOO.** The smooth improvement was +0.566% with a paired 95% interval of [0.362%, 0.787%] and a simultaneous interval across the training rules of [0.261%, 0.872%]. Raw correlation MSE fell 0.513%. Gains were 0.538% on balanced dates, 0.583% excluding 2025 H1 and 0.450% in quiet markets. The worst half lost 0.160%. The gain was 0.728% before July 2024 and 0.285% afterward.
* **Five-session ETF.** Five years gained 0.358% [0.182%, 0.610%] on Fisher z and 0.797% on raw correlation. It won six of the seven halves in which the data windows actually differed. Over the first six halves both models effectively used the same history. The gain on jump dates alone was only 0.080%.
* **One-session ETF and LOO.** Joint weighting improved ETF by 20.55% in February–March 2020 while worsening LOO by 18.78%. Excluding 2020 its aggregate gains fell to +0.150% for ETF and flipped to +0.183% for LOO. Smooth weighting won ten one-session LOO halves but lost 10.18% in its worst half, 2020 H1. These large swings deserve more weight than a count of wins alone.

[All paired comparisons and intervals](native/scores.csv) · [Error, bias and subgroup scores](native/segments.csv) · [Coverage](native/coverage.csv)

### Comparing periods under smooth risk weighting

| Period or observed state | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| February–March 2020 | +9.19% | −19.72% | +0.89% | +1.72% |
| April–June 2020 | +5.86% | −5.64% | −4.41% | +2.26% |
| 2022 | +0.26% | +0.46% | +1.90% | +1.01% |
| March 2023 | +0.16% | +0.62% | −0.16% | −0.19% |
| 2025 H1 | +0.46% | +1.09% | +0.71% | +0.45% |
| Jump | −0.70% | +0.56% | +0.30% | +1.15% |
| Quiet | +0.16% | +0.10% | +0.20% | +0.45% |

The highest expanding-model MSE for both one-session targets occurred in 2020 H1, and for both five-session targets in 2025 H1. One-session models include features with changing availability over time. We separately ran [25-input ridge](ridge/scores.csv) with a common feature set. Its 126-session decay raised errors by 0.46%, 0.35%, 2.47% and 2.14% in table order. The [three-lag ridge](lag/scores.csv) on the denser historical panel improved slightly with that same decay. Sensitivity to old information depends on the model and the available predictors.

## Jumps, persistent high correlation and recovery

We observed 148 one-session jump dates in 126 clusters and 82 five-session jump origins in 29 clusters. A jump requires average pair correlation to rise at least 0.15 from the previous five sessions. For five LOO, smooth risk weighting gained 1.148% during jumps [0.198%, 1.678% under an exploratory whole-cluster resample]. Removing each cluster in turn yielded gains of 0.850% to 1.281%. Its average raw jump bias barely changed, from −0.0925 to −0.0921. Most underprediction remains. The [episode table](native/episodes.csv) preserves the variation across clusters.

The table reports **mean raw correlation error**, forecast minus actual, for the expanding base. Negative values indicate underprediction.

| State | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| All eligible | +0.044 | +0.043 | +0.016 | +0.016 |
| Jump | −0.040 | −0.056 | −0.074 | −0.092 |
| Persistently high | +0.019 | +0.016 | −0.041 | −0.043 |
| Quiet | +0.051 | +0.051 | +0.027 | +0.028 |
| 1–5 sessions after jump window | +0.046 | +0.045 | +0.018 | +0.019 |
| 6–10 sessions afterward | +0.055 | +0.059 | +0.036 | +0.039 |
| 11–20 sessions afterward | +0.060 | +0.059 | +0.024 | +0.022 |

Underprediction flips to mild overprediction by the first five post-jump sessions. Five-session MSE on jumps is roughly 2.5 times the quiet-market value. Persistent high correlation is rare under the 0.50 threshold, with only 17 one-session dates and seven five-session origins. Recovery groups exclude new jumps and unobservable market windows. These are retrospective descriptions, and the groups contain overlapping forecasts.

## Does prior crisis exposure matter?

We independently retuned all four current model families without the labels from 2020 H1, retaining all subsequent predictors. We also omitted 2019 H1 as a comparison. The evaluation covers 2021 through June 2026 so validation is the same across fits. Positive gains still mean lower MSE for the shortened training sample.

| Removed labels and evaluation subset | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| 2019 H1, all dates | −0.245% | −0.274% | +0.200% | −0.032% |
| 2020 H1, all dates | −0.587% | −0.515% | −0.144% | −0.108% |
| 2020 H1, jumps only | −1.236% | +0.204% | −1.440% | −1.723% |
| 2020 H1, quiet only | −0.087% | −0.323% | +0.277% | −0.025% |

The five-session overall intervals span zero, and the corresponding raw MSE changes favor omission by 0.080% and 0.069%. On jumps, the adverse five-session effects persist across all single-cluster exclusions. The [25-feature control](ridge/episodes.csv) and [three-lag control](lag/episodes.csv) show similar jump costs from removing 2020 H1, respectively 1.30% and 2.07% for ETF, 1.74% and 1.87% for LOO. One-session evidence is less consistent across models. This justifies a limited earlier-history pilot. It cannot establish the value of acquiring older prices, which would come from a different market era.

## Where the historical comparison is weakest

* The long-feature panel becomes sparse in 2021 and 2022. In 2022 H1 it supplies only 14 fully balanced one-session and 10 five-session dates, despite near-full semiconductor coverage. The [denser three-lag control](lag/coverage.csv) recovers 118 and 98 balanced dates respectively. Comparisons requiring all 30 companies are reported separately.
* Missing regular bars on March 9, 12, 16 and 23, 2020 affect both outcome and prior windows. We could classify jumps for only 25 of 41 one-session and 21 of 41 five-session February–March origins. This limits conclusions about extreme shocks. Period scores retain every eligible individual forecast, including dates with incomplete market classification.
* No forecasts in this study receive earnings or prior-error calibration. Check any proposed changes against the complete 1D results before adoption. Primary bands account for dependent dates within each half. They cannot remove the effect of repeated research on this survivor cohort.

[Plan](PLAN.md) · [Methods and reproduction](METHOD.md) · [Verification of 295 hashes, 6,576 fit records and 816 comparisons](verification.json)
