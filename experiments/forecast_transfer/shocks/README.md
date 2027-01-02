# Experiments 2A–2C — overnight moves and correlation jumps

**Carry the overnight adjustment forward for all four targets. At five sessions, also test blending in the longer 59-input forecast using a warning based on prior market conditions.** The overnight information helps predict correlation levels. Its additional value in deciding when to blend is uncertain. A fixed 25% allocation deserves to stay in the comparison. At one session the blend adds very little.

The results cover 30 stocks from July 2024 through June 2026, including 501 one-session dates and 485 five-session starts. The reference is the current partially pooled forecast from [1F.2](../extension/README.md) after all existing corrections. LOO measures correlation with the stock's other five industry peers. ETF measures correlation with the industry fund. Positive gains are percentage reductions in Fisher-z mean squared error. The bracketed ranges are paired pointwise 95% intervals.

[Plan](PLAN.md) · [Methods and reproduction](METHOD.md) · [Overnight inputs](features/README.md) · [Jump models](detection/README.md) · [Independent checks](audit/README.md)

## Results across all 30 stocks

All 30 receive the overnight correction wherever 2A is used. The blend changes only the 24 non-semiconductor forecasts because of the known SOXX coverage problems in the earlier archive. The final two columns add the 2A adjustment to the blended forecast.

| Forecast | 2A overnight | 2C blend using 2B alone | Both, primary warning | Both, lag-only warning |
|---|---:|---:|---:|---:|
| One-session ETF | +0.180% | −0.004% | +0.177% | +0.172% |
| One-session LOO | +0.213% | +0.019% | +0.231% | +0.234% |
| Five-session ETF | +0.200% | +0.211% | +0.395% | **+0.447%** |
| Five-session LOO | +0.252% | +0.259% | +0.495% | **+0.566%** |

The lag-only variant uses prior market conditions to set the blend weight, while keeping the separate overnight correction. The final two columns are follow-up comparisons. The forecasts share test dates, so their gains cannot be added directly. All 8,744 earnings-protected forecasts stayed fixed. The two-year study reuses development periods. No model or trading changes were made, and the 2027 evaluation remains reserved.

## 2A — where overnight information helps

Our primary correction uses half of the estimated market, industry-relative and stock-relative shifts. The new signals use prices through 08:45 Eastern. The original models retain their previous cutoff conventions. A delayed control uses the same signals from 20 sessions earlier. A stricter version requires a price in the final available 15-minute bar.

| Forecast | Primary gain [95% interval] | Raw correlation gain | Jump dates | Non-jump dates | Exact 08:45 bar | Delayed control |
|---|---:|---:|---:|---:|---:|---:|
| One-session ETF | +0.180% [+0.046, +0.401] | +0.257% | +0.410% | +0.156% | +0.171% | −0.112% |
| One-session LOO | +0.213% [+0.035, +0.497] | +0.278% | +0.575% | +0.176% | +0.200% | −0.088% |
| Five-session ETF | +0.200% [−0.047, +0.469] | +0.145% | +1.246% | +0.043% | +0.163% | −0.134% |
| Five-session LOO | +0.252% [+0.033, +0.500] | +0.218% | +1.268% | +0.093% | +0.232% | −0.085% |

* **Market shocks dominate.** On mornings when SPY fell by at least one trailing daily volatility unit, overnight adjustments improved the forecasts by 0.628%, 0.806%, 1.127% and 1.218% in table order. The extra breadth block by itself lost on all four. Industry-relative shifts helped modestly, while company-specific shifts added almost nothing at one session.
* **Avoid double-counting SPY.** The existing five-session adjustment through 08:30 already reduces error by 0.884% for ETF and 0.934% for LOO versus removing it. Adding the 08:45 gap and its magnitude gained another 0.349% and 0.370%. Simply repeating the 08:30 gap inside the ridge regression gained 0.224% and 0.245% because it changes the effective penalty. The later price beat that control by 0.125% for each target, with both intervals spanning zero.
* **Check the mix of signals.** An exploratory version using the SPY path and relative sector and company signals without the extra breadth block gained 0.232%, 0.248%, 0.413% and 0.517%. Its larger five-session gains merit confirmation. The planned half-strength model was more consistent than applying the entire broad adjustment on ordinary dates.
* **Industry differences persist.** Five-session ETF lost 0.245% in Health Care. One-session ETF and LOO lost 0.068% and 0.038% in Energy. The six semiconductors gained 0.363%, 0.248%, 0.374% and 0.322% from overnight corrections using their existing training history.

[Paired results](adjust/scores.csv) · [Subgroups and bias](adjust/segments.csv) · [Episode omissions](adjust/episodes.csv) · [Training dates](adjust/fits.csv) · [Coefficients](adjust/slopes.csv)

## 2B — anticipating jumps

The outcome is a rise of at least 0.15 in realized mean correlation across 435 stock pairs compared with the previous five sessions. The primary warning combines a long-history model using earlier prices and volatility with a recent model that also sees overnight data. Each uses a binary classifier and a continuous correlation forecast. Alerts require the score to exceed the 90th percentile of its preceding 63 predictions.

| Horizon | Rank AUC | Hits | False alarms | Precision | Episodes detected | Predicted vs observed jump rate |
|---|---:|---:|---:|---:|---:|---:|
| One session | 0.676 | 11/40 | 56 | 16.4% | 9/38 | 13.05% vs 7.98% |
| Five sessions | 0.750 | 12/23 | 60 | 16.7% | 6/8 | 8.29% vs 4.74% |

The five-session model warned before the first daily jump in four of five episodes where that was possible. It missed **all seven positive starts** in the March 27–April 11, 2025 episode. Adding overnight information to an otherwise matched warning reduced Brier error by 0.221% and 0.851%. Both intervals included zero. A rolling probability correction improved calibration but still missed the spring episode. The evidence supports using relative rankings for research. The absolute probabilities are unreliable.

[Model details and calibration tests](detection/README.md) · [Alert counts](detection/metrics.csv) · [Episode dates](detection/episodes.csv)

## 2C — when to use the longer history

On each morning the primary blend gives the extended model zero weight up to the 70th percentile of the last 63 warning scores, increasing linearly to 50% at the top. Five-session weight averaged 9.90% overall, 27.08% on eventual jump starts and 9.04% on remaining starts. Realized jumps never enter the weight. The following [comparison](blend/scores.csv) covers the **24 stocks whose forecasts can change**, before adding 2A.

| Five-session weighting rule | ETF | LOO | ETF excluding 2025 H1 | LOO excluding 2025 H1 |
|---|---:|---:|---:|---:|
| Fixed 7.5% | +0.143% | +0.170% | +0.074% | +0.126% |
| Fixed 25% | +0.367% | +0.459% | +0.109% | +0.278% |
| Fixed 50% | +0.423% | +0.609% | −0.173% | +0.149% |
| 50% on alerts only | +0.107% | +0.219% | +0.079% | +0.144% |
| Primary ranking, original 59-input history | +0.223% | +0.294% | +0.191% | +0.243% |
| Primary ranking, extended 59-input history | +0.285% | +0.354% | +0.219% | +0.268% |
| Long-history lag-only ranking, extended model | +0.352% | +0.443% | +0.257% | +0.342% |

The primary extended blend improved five-session ETF by 0.285% [+0.069%, +0.478%] and LOO by 0.354% [+0.101%, +0.644%]. Both improved in every half. Gains were 1.372% and 1.699% on jump dates and 0.121% and 0.143% on other dates. At one session it gained −0.006% and +0.025% with wide uncertainty relative to those effects.

**The gains have several sources.** Using the same ranking, extending the 59-input training history contributed just 0.062% and 0.059% versus the shorter model. Both 10-session block intervals include zero. Comparing the primary timing rule with a constant 10% weight gained 0.101% [−0.079%, +0.259%] and 0.133% [−0.055%, +0.324%]. The mixed forecasts look promising, but the relative contributions from more data and timing are uncertain. A 20-prediction delay lost most of the benefit.

[Weights](blend/weights.csv) · [Subgroups](blend/segments.csv) · [Matched timing checks](checks/scores.csv)

## Follow-up — combining the signals

Here all 30 stocks receive 2A. The blend still only changes the 24 stocks with reliable extended training. The two dynamic versions below improved both five-session targets in all four halves and all five staggered offsets.

| Five-session forecast | Gain [95% interval] | Raw gain | Jump dates | Non-jump dates | Excluding 2025 H1 |
|---|---:|---:|---:|---:|---:|
| ETF, primary ranking | +0.395% [+0.062, +0.733] | +0.279% | +2.244% | +0.117% | +0.259% |
| LOO, primary ranking | +0.495% [+0.159, +0.828] | +0.329% | +2.473% | +0.185% | +0.333% |
| ETF, lag-only ranking | +0.447% [+0.081, +0.845] | +0.324% | +2.475% | +0.142% | +0.290% |
| LOO, lag-only ranking | +0.566% [+0.204, +0.941] | +0.383% | +2.626% | +0.243% | +0.393% |

The lag-only ranking gave slightly larger gains, with no clear statistical separation from the primary ranking. Adding 2A to a fixed 25% blend gained 0.442% and 0.561%. A fixed 50% gave larger average gains but regressed on ETF when 2025 H1 was removed. With the lag-only ranking, Health Care ETF still lost 0.090%. The largest problem also remains. On jump dates the mean Fisher-z errors moved only from −0.244 to −0.239 for ETF and from −0.271 to −0.262 for LOO.

**Next step.** Carry the overnight correction, the five-session lag-only blend and the fixed 25% alternative into the macroeconomic surprise study. Test whether actual first releases relative to prior expectations explain the remaining underprediction beyond the prices already observed by 08:45. Reserve any promotion decision for independent dates.

[Combined comparisons](checks/scores.csv) · [Industry, offset and bias checks](checks/segments.csv) · [Omitted episodes](checks/episodes.csv) · [Verification](audit/verification.json)
