# 5H.1–5H.3. Does unusual news coverage improve correlation forecasts?

**Keep all four v1 forecasts. Defer both price interactions (5H.4) and market-regime adjustments (5H.5).** Measuring unusual coverage helped relative to using the same counts at face value. The resulting models still lost to v1. Adding the current morning's full set of features to the previous morning's raised Fisher-z error for all four forecasts with either direct mentions or Qwen weights.

[Plan recorded before scoring](PLAN.md) · [Methods and reproduction](METHOD.md) · [Breadth definitions](BREADTH.md) · [All paired scores](scores.csv) · [Checks](verification.json)

## Results on the same 30 stocks

Values are **percentage reductions in mean squared error**. Positive means better. A gain of 0.01 means a 0.01% reduction in error. Unless indicated, the reference is [frozen v1](../../selection/frozen/v1/manifest.json) and the scale is Fisher z. ETF compares each company with its industry fund. LOO compares it with the other five stocks in its industry.

| Experiment and current morning inputs | 1 ETF | 1 LOO | 5 ETF | 5 LOO |
|---|---:|---:|---:|---:|
| 5H.1 · Direct coverage levels | −0.0304 | −0.0349 | −0.1002 | −0.1285 |
| 5H.1 · Direct unusual coverage | −0.0094 | −0.0227 | −0.0748 | −0.0925 |
| 5H.1 · Hybrid unusual coverage | −0.0303 | −0.0409 | −0.0949 | −0.0797 |
| 5H.2 · Direct breadth | −0.0243 | −0.0340 | −0.1343 | −0.1489 |
| 5H.2 · Hybrid breadth | +0.0106 | −0.0121 | −0.1220 | −0.1476 |
| 5H.2 · Both sets, direct | −0.0177 | −0.0436 | −0.1872 | −0.2304 |
| Both sets, Qwen 0.6B | +0.0021 | −0.0258 | −0.1462 | −0.1883 |
| Both sets, Qwen 4B | −0.0160 | −0.0586 | −0.2145 | −0.2123 |
| **Both sets, Qwen hybrid** | **+0.0014** | **−0.0356** | **−0.1940** | **−0.2128** |

**5H.1.** We subtracted each series' prior 63-session average log activity. Separating common activity, industry and stock deviations, and market coverage this way reduced error relative to their unadjusted levels for all four direct and hybrid comparisons. Dividing by historical volatility gave up some of that benefit in all eight cases.

**5H.2.** The [seven breadth measures](BREADTH.md) describe which companies and industries appear together or separately. The median morning named 10 of 30 stocks. Only 223 of 501 mornings included a report spanning industries. Adding breadth to unusual coverage hurt both five-session forecasts with either weighting scheme. The hybrid's market-wide adjustment accounted for 0.1513 and 0.1527 percentage points of the respective five-session losses, about 78% and 72% of the total. This [decomposition](attribution.csv) identifies the part shared across stocks. Any input can contribute to that part.

### 5H.3. How much did today's news add?

| Both sets of features | 1 ETF | 1 LOO | 5 ETF | 5 LOO |
|---|---:|---:|---:|---:|
| Prior morning, direct vs v1 | −0.0379 | −0.0012 | −0.1664 | −0.1735 |
| Both mornings, direct vs v1 | −0.0556 | −0.0407 | −0.3202 | −0.3649 |
| **Both vs prior only, direct** | **−0.0177** | **−0.0395** | **−0.1536** | **−0.1912** |
| Prior morning, hybrid vs v1 | −0.0482 | −0.0266 | −0.1940 | −0.1800 |
| Both mornings, hybrid vs v1 | −0.0488 | −0.0583 | −0.3625 | −0.3635 |
| **Both vs prior only, hybrid** | **−0.0005** | **−0.0317** | **−0.1682** | **−0.1832** |

The bold rows use yesterday's model as the denominator. Each model was refitted, so they test whether adding current information improves the forecast. The point estimates all went the wrong way. The tiny one-session ETF difference is indistinguishable from zero.

The current direct and hybrid models each beat just **2 of 50** [random earlier-date assignments](placebo_summary.csv) on each five-session target. With the correct morning and stock labels rotated within industry, the hybrid beat 4, 3, 2 and 2 of five rotations respectively. These rotations preserve common and industry information. Removing later stories at 08:45 or 08:00, using only exact deduplication or restoring excluded articles for direct counts did not yield a consistent advantage.

## Confidence and sensitivity

| Current hybrid, both sets | 1 ETF | 1 LOO | 5 ETF | 5 LOO |
|---|---:|---:|---:|---:|
| Pointwise 95% interval | [−0.0977, +0.0641] | [−0.1255, +0.0333] | [−0.3753, −0.0550] | [−0.3979, −0.0616] |
| Raw correlation gain | +0.0030 | −0.0001 | −0.1431 | −0.1475 |
| Active dates only | +0.0019 | −0.0471 | −0.2639 | −0.2870 |
| Exclude spring 2025 from training and scoring | −0.0376 | −0.0712 | −0.1379 | −0.1177 |
| April–June 2026 | −0.0959 | −0.1304 | −0.3785 | −0.3991 |
| Ordinary rows, outside earnings and jumps | +0.0004 | −0.0259 | −0.1135 | −0.1319 |
| Jump starts | +0.0122 | −0.1604 | −0.9012 | −0.9429 |
| Jump starts excluding spring from scoring only | −0.0539 | −0.1037 | −0.5300 | −0.5280 |

The full sample includes 59,160 stock–target observations in July 2024–June 2026. All 8,744 earnings-protected predictions stayed fixed. The additional history requirement for unusual coverage leaves only three active half-years and changes the warm-up relative to 5G. No design won on Fisher z in all three active halves for any target. Across 165 designs including controls and four targets, none had a positive lower bound on the primary 10-session pointwise interval versus v1. None showed a gain on either scale after simultaneous adjustment within the v1 family. The five-session hybrid losses exclude zero pointwise, but their simultaneous intervals include zero.

### Two signals checked after inspecting the scores

* **Industry coverage relative to other industries.** Using just this measure from both mornings gave +0.0149%, +0.0227%, +0.0483% and +0.0397% on Fisher z. Every primary interval crossed zero. Raw correlation gains were −0.0103%, −0.0197%, +0.0106% and +0.0124%. Adding today to yesterday hurt raw error on all four. Omitting Financials from fitting and scoring reduced the five-session Fisher-z gains to −0.0163% and +0.0005%. The previous morning alone gave +0.0337% and +0.0320% at five sessions and survived the spring refit. Its 20-session intervals were positive, but its primary 10-session intervals included zero. Assigning each industry another industry's coverage by rotating once did even better on both five-session targets. Keep the lagged variant as a hypothesis for independent validation only.
* **Qwen 4B peer and issuer breadth over both mornings.** One-session ETF raw error fell 0.0552% with a pointwise interval of [+0.0081%, +0.0947%]. The simultaneous interval was [−0.0192%, +0.1296%]. The Fisher-z gain was +0.0124% [−0.0599%, +0.0680%]. Three of five incorrect stock assignments beat the raw result.

See the [industry omissions](omissions.csv) and [rotated inputs](rotations.csv). These diagnostics were chosen after seeing the results and use the same data.

## Decisions

**5H.4 — defer news and overnight price interactions.** Neither main feature set in combination supplied a dependable gain over yesterday. The most promising narrow result is largely delayed and sensitive to industry assignment. A useful next test would record original versions, first receipt and revisions for independently dated disclosures. Freeze a direct lagged industry measure and check it on fresh mornings alongside v1 and incorrect industry assignments. Reopen price interactions only for a current measure that adds value beyond its lag and survives those controls on both error scales.

**5H.5 — defer regime-dependent adjustments.** Forty one-session jump starts represent 38 episodes and 23 five-session starts represent eight. Warm-up left 26 and five episodes respectively where the forecasts could change. The current hybrid improved 16/26 and 14/26 one-session episodes, and just 2/5 and 0/5 five-session episodes. At one session, fitting without spring gave small positive results on remaining jumps, but yesterday alone beat the current hybrid on both targets there. At five sessions the current hybrid lost even after removing spring from fitting and evaluation. Future evaluation needs several independent shocks and a trigger observable before the forecast. Realized jump labels are only available afterward. [Episode summaries](episode_summary.csv) · [Individual episodes](episodes.csv)

The archive cannot establish what version was received before 09:00. The retrospective Qwen classifiers used later labels. These are development results. No price interactions or regime models were fitted. Trading remains paused, the active registry is unchanged and the 2027 holdout remains sealed.
