# Remaining correlation errors and correction experiments

**Prioritize validation of the five-session corrections.** Squared error fell 2.47% for ETF forecasts and 2.14% for peer forecasts in the four comparable half-years. The one-session peer result was smaller, and the one-session ETF result was inconclusive. An independent adjustment to the raw correlation output helped one-session squared error but raised absolute error.

We started with the [previous protected ETF models](../protected/README.md) and the equally weighted direct peer models. The forecasts are for each stock against its sector ETF or against the other five stocks in its sector. We left all 10,920 forecast rows covered by extended earnings protection unchanged across all 34 Fisher-z candidates. No model was promoted. Trading stayed paused and the reserved 2027 test remained unused.

## Where the errors concentrate

The [full profile](profile.csv) covers January 2024 through June 2026 and 73,800 stock forecasts. Bias is forecast minus realization. Positive bias means overprediction. The primary metric uses Fisher z. Raw correlations appear in a separate set of rows.

| Baseline diagnostic | One ETF | One peers | Five ETF | Five peers |
|---|---:|---:|---:|---:|
| Overall z RMSE | 0.352 | 0.362 | 0.213 | 0.224 |
| Overall z bias | +0.012 | +0.013 | +0.001 | −0.006 |
| Semiconductor share of squared error | 22.8% | 24.2% | 25.1% | 26.4% |
| Qualcomm z RMSE | 0.410 | 0.419 | 0.265 | 0.274 |
| Prior VIX below 15, z RMSE | 0.348 | 0.356 | 0.196 | 0.202 |
| Prior VIX at least 25, z RMSE | 0.360 | 0.369 | 0.255 | 0.265 |
| After a market decline of at least 1%, z bias | −0.022 | −0.036 | −0.063 | −0.074 |
| After a VIX rise of at least 2 points, z bias | +0.018 | +0.020 | −0.052 | −0.063 |

**Stocks and sectors.** Qualcomm (QCOM) had the highest z RMSE on every target. Semiconductors had the highest sector RMSE, with 20% of the rows. Exxon Mobil (XOM) and Union Pacific (UNP) had persistent positive ETF bias at both horizons. Their five-session mean errors were +0.058 and +0.053 z. Both exceeded zero even with simultaneous intervals over 30 names. Nevertheless, a separate constant error correction for every stock fitted with hindsight could remove only 0.42–0.91% of total squared error. Much of the variation is time-dependent.

**Volatility and market direction.** One-session errors changed little with the stock's own recent volatility. At five sessions the most concentrated problems occurred in common market moves. Among the 47 starts after the average stock in our universe fell at least 1% during regular hours, both five-session forecasts underpredicted substantially. On the 37 starts after a VIX drop of at least two points, they overpredicted by +0.038 and +0.043 z. When five-day cross-stock correlation was in its top historical fifth, RMSE reached 0.261 and 0.269. Stock volatility relative to the sector fund also mattered. Five-session ETF RMSE was 0.241 in its bottom historical fifth and 0.199 in its top fifth.

**An extreme episode.** Five starts covering April 7, 2025 accounted for 7.11% and 7.04% of all five-session z squared error. Each benchmark underpredicted 149 of the 150 stock forecasts. Only two of these starts had prior VIX of at least 25. Removing those two from that group dropped its RMSE to 0.207 and 0.215. The five overlapping starts are one episode. See the [common-error analysis](common/README.md) for dependence across sectors and staggered dates.

**Metric matters.** Industrials had the highest raw-correlation RMSE at both horizons for both benchmarks. High VIX raised five-session z error while raw error was lower than on quiet days. Fisher z magnifies misses near the ends of the correlation range. The same April episode accounted for only about 2% of raw squared error.

## Which corrections worked

We used 2024 H1 as the initial calibration period. The paired comparison covers 2024 H2 through 2026 H1 with 501 one-session dates and 485 five-session dates per stock. It includes protected rows. Values below are percentage reductions in pooled Fisher-z MSE relative to the preceding research model. Negative values mean higher error.

| Experiment | One ETF | One peers | Five ETF | Five peers |
|---|---:|---:|---:|---:|
| Shrunk market, sector and stock offsets | −0.39 | −0.22 | −1.12 | −0.65 |
| Forecast relative to stock history | 0.27 | −0.12 | 1.19 | −0.19 |
| Volatility and market inputs alone | −0.86 | −0.68 | 0.38 | 0.73 |
| Market inputs with level and interactions | −0.42 | −0.34 | 1.61 | 1.33 |
| [Premarket breadth and relative moves](breadth/README.md) | −0.03 | 0.29 | −0.15 | −0.02 |
| [63-session error updates](updates/README.md) | 0.18 | 0.27 | −0.10 | −0.16 |
| Previous completed error, common persistence and local reversal | −0.11 | −0.31 | 0.84 | 1.00 |
| Five-predictor calibration | 0.06 | −0.11 | 1.91 | 1.27 |
| Horizon-specific combination | 0.16 | 0.34 | 2.34 | 1.92 |
| **Combination plus repeated company bias** | **0.11** | **0.43** | **2.47** | **2.14** |

The [plan](PLAN.md) separates the initial comparisons from [follow-ups](FOLLOWUP.md) motivated by observed results. All rules use identical parameters for the 30 stocks. We did not change the protection window, select individual tickers for correction, or optimize the weights.

### Five sessions

1. Estimate a ridge correction from five inputs. Use the current forecast relative to its own earlier stock mean, previous log VIX, VIX change, and the signed and absolute average regular-session log return of our 30 stocks. In all eight five-session fits, the first coefficient was negative. Extreme forecasts tended to move too far from a company's prior level.
2. Use the most recent fully observed five-session forecast that ended the previous trading day. Let the common error persist slightly and reverse part of each stock's deviation from it. With forecast minus realized error, the adjustment is 10% of the local deviation less 10% of the market mean error. Skip the term if purging removed the necessary prior forecast. Overlapping one-day-lag errors are unavailable and were excluded.
3. Add 75% of each correction to the baseline. Apply the repeated-bias check below. On a protected row return the original baseline.

### One session

The combination uses a [63-session update](updates/README.md) to market, sector and stock errors plus a [pre-open gap correction](gap/README.md) estimated on mature prior observations with similarly large gaps. A delay of 20 sessions preserved most of the peer update's gain. Applying the gap shifts to other eligible stocks on the same sector-date gave similar results, so the evidence for a company-specific gap effect is weak. We would retain the existing ETF forecast and test the peer update with and without the gap correction.

### Repeated company bias

At each half-year boundary measure the stock's error relative to its sector in two 55-origin blocks separated to prevent overlap in outcomes. If both estimates have the same sign and each uses at least 30 observations, remove half the smaller absolute bias in the indicated direction. The [audit tables](repeated/t2_etf.csv) give both estimates for each company. Protected rows do not affect the estimate. This uses each candidate's previous errors, including its earlier warm-up forecasts.

This check moved Qualcomm's five-session results from losses of 1.80% and 1.68% to gains of 0.74% and 1.57%. By itself the incremental gain over the combination was 0.13% for ETFs and 0.22% for peers, with both intervals spanning zero. Keep the simpler combination as a comparator.

## Stability and outstanding weaknesses

| Combination plus bias check | Fisher-z MSE gain, paired 95% interval | Half-years won | Stocks improved | Raw MSE gain from the same predictions |
|---|---:|---:|---:|---:|
| One session, ETF | 0.11% [−0.16%, 0.28%] | 2/4 | 13/30 | 0.46% |
| One session, peers | 0.43% [0.17%, 0.68%] | 3/4 | 20/30 | 1.15% |
| Five sessions, ETF | 2.47% [0.92%, 4.12%] | 4/4 | 25/30 | 2.23% |
| Five sessions, peers | 2.14% [0.68%, 3.55%] | 4/4 | 25/30 | 3.05% |

- The five-session candidates improved every sector in aggregate. At the individual stock level, peer forecasts deteriorated most for Goldman Sachs (4.52%) and Citi (3.51%). ETF forecasts worsened most for Merck (2.50%). Average five-session signed bias moved from +0.0005 to −0.0034 for ETFs and from −0.0073 to −0.0125 for peers. Lower squared error coexists with greater average underprediction.
- Excluding any one sector left five-session gains of 1.95–3.21% and 1.70–2.61%. Each of the five staggered non-overlapping schedules improved, by 1.95–2.89% and 1.70–2.95% respectively. Excluding 2025 H1 from scoring left 1.56% and 2.42%.
- The new candidates increased squared error by 2.27% and 2.48% on the April 7 episode. Excluding it from scoring left gains of 2.91% and 2.56%. In a separate [sensitivity refit](omit_april7.csv) of the simpler combination, we removed those outcomes from the new slope fits, disabled reversal where the prior error used those dates and omitted the affected starts from scoring. Gains remained 2.57% and 2.13%. The original underlying models and observed market features were unchanged.
- The intervals above are pointwise. After adjusting for all 34 Fisher candidates within each target, the five-session intervals widen to [−0.02%, 4.96%] and [−0.07%, 4.36%]. The one-session peer interval is [0.05%, 0.81%]. These checks cannot cover repeated development choices on the same dates. Keep these as research candidates pending new observations.

## A separate opportunity for raw correlation forecasts

Simply inverting the Fisher forecast can overestimate the mean raw correlation. The [raw-output study](raw/README.md) used earlier residual variance to adjust the inverse transformation while leaving the z predictions unchanged. On the original one-session baselines, raw MSE fell 3.07% for ETFs and 3.92% for peers. Raw MAE increased from 0.1415 to 0.1445 and 0.1576 to 0.1599. Five-session improvements were uncertain. These are separate estimates for a squared-error objective. Do not add them to the gains above.

## Reproduction and definitions

- [Profile](profile.csv) groups dates by prior VIX, its change, mean stock return and prior relative ranks. Stock volatility is the square root of average realized variance over the last five completed sessions. Relative volatility compares it to the sector ETF. Co-movement uses past five-session mean distinct-pair correlation. Ranks use the prior 252 completed observations per ticker, including the most recent available observation. The gap and archived Fed calendar fields in this profile are descriptive. The premarket experiment independently reconstructed returns through 08:45 New York time.
- [Scores](scores.csv) use 100 × (1 − candidate SSE / baseline SSE). `later` is the four-half comparison, `all` includes warm-up and `open` is the later comparison outside protection. The `search` family compares each model to the research reference. The `paired` family compares variants. [Metrics](metrics.csv) include bias, MAE and RMSE. [Sensitivity](sensitivity.csv) reports stock, sector, forecast level, market conditions, contributions and exclusions for the later four halves. The displayed combination with the repeated check is `repeated_combined`.
- [Model fits](coefficients.csv) and [five-predictor fits](compact_fits.csv) use prior complete halves only, training-only scaling, clipping at four standard deviations and ridge penalty equal to the training row count. The daily updates access only responses ending strictly before each start. [Input and prediction hashes](audit.json) record the local sources. The summary uses 2,000 paired contiguous ten-date block resamples within halves, keeping each day's stocks together, with twenty-date sensitivity. Simultaneous intervals use the maximum centered standardized deviation within comparison family, target, scale and sample.
- From the project root with the [previous archive](../protected/README.md), local 15-minute data and training environment, run the following. Per-stock predictions stay under `outputs/forecast_transfer/residuals`.

```powershell
$python = '.\.venv-training\Scripts\python.exe'
foreach ($stage in 'profile','common','models','breadth','gap','updates','raw','evidence') {
    & $python -m "scripts.residual_$stage"
    if ($LASTEXITCODE -ne 0) { throw "Failed $stage" }
}
& $python -m unittest discover -s tests -p 'test_residual*.py'
```
