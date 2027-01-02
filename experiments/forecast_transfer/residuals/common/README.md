# Where the residuals move together

**The largest five-session misses cluster in overlapping windows.** All five worst five-session forecast dates for both benchmarks included April 7, 2025. On each benchmark, 149 of the 150 stock forecasts in those windows underestimated the realized correlation. Together the five dates accounted for 7.11% of total ETF squared error and 7.04% for peers on the Fisher scale, versus 2.19% and 2.13% on the raw correlation scale. Each set of five overlapping windows represents a single episode.

We used the [protected ETF forecasts](../../protected/README.md) and equal-weight calibration for the peer targets. The [date table](dates.csv) covers 625 one-session and 605 five-session starts from January 2024 through June 2026, each containing all 30 stocks. Bias is forecast minus realized outcome. Dates selected by their realized error are diagnostic only.

## Breaking down squared error

| Forecast | Cross-sector | Additional within-sector | Stock remainder | Worst 5% of dates |
|---|---:|---:|---:|---:|
| One session, ETF | 8.6% | 27.3% | 64.1% | 11.1% |
| One session, peers | 9.2% | 33.4% | 57.5% | 11.1% |
| Five sessions, ETF | 19.1% | 25.4% | 55.6% | 17.0% |
| Five sessions, peers | 18.5% | 31.8% | 49.7% | 16.2% |

The first three columns sum to 100% of Fisher-z MSE up to rounding. For each date we average the product of signed errors for stocks in different sectors. The additional sector term is the same-sector average product across distinct stocks minus the cross-sector average. The remainder is mean squared error less the same-sector product. Excluding self-pairs avoids mistaking individual noise averaged over six stocks for a common sector move. These are descriptive second moments. They can be negative. Overlapping peer baskets, shared benchmark returns and common biases can all contribute. The percentages do not measure the fraction of error that a forecaster can remove.

Even a retrospective stock intercept estimated on all five evaluation halves would remove only 0.42–0.91% of error. The average product of each stock's mean error across distinct half-years ranged from −0.14% to +0.10% of MSE. Persistent stock bias explains little of the large stock remainder.

## Volatility and scale

[Subsets](summary.csv) use prior VIX, available before the forecast cutoff. Five-session Fisher-z RMSE with VIX at least 25 was 0.255 ETF and 0.265 peers on 38 dates, versus 0.196 and 0.202 below 15. Excluding just the two high-VIX origins covering April 7 lowered high-VIX RMSE to 0.207 and 0.215. Omitting 2025 H1 reduced the high-VIX sample to 20 starts. Across all dates the five-session cross-sector share fell to 9.6% and 9.2% when that half was omitted.

Raw correlation RMSE on those 38 high-VIX dates was lower than on quiet days, 0.104 versus 0.116 for ETFs and 0.118 versus 0.133 for peers. The Fisher transform magnifies misses at correlations near one. The raw and transformed forecasts therefore suggest different priorities.

## Signals available after a forecast matures

[Persistence](persistence.csv) measures pooled correlations of the 30-stock mean error, the five sector means relative to that mean, and individual errors relative to their sector. The table uses the most recent fully observed, non-overlapping target within the same fitted half-year.

| Forecast | Lag in sessions | Market mean | Sector deviation | Stock deviation |
|---|---:|---:|---:|---:|
| One session, ETF | 1 | 0.060 | −0.028 | −0.022 |
| One session, peers | 1 | 0.043 | −0.009 | −0.029 |
| Five sessions, ETF | 5 | 0.117 | −0.096 | −0.074 |
| Five sessions, peers | 5 | 0.082 | −0.114 | −0.134 |

The five-session market correlations fell to 0.010 and −0.012 when 2025 H1 was omitted. The sector and stock deviations retained negative correlations, suggesting a test of mild reversal. Same-sector departures had 95% intervals of [−0.165, −0.043] and [−0.182, −0.071], and stock departures [−0.090, −0.043] and [−0.151, −0.104]. Adjacent five-session forecasts overlap for four days, inducing correlations as high as 0.84 with outcomes unavailable at the next forecast. The file marks such pairs as immature.

Intervals use 2,000 draws of 20-date blocks within halves with all stocks together. For lag estimates we construct pairs on their original exchange dates before resampling. These are pointwise exploratory checks conditional on the forecasts. The five non-overlapping schedules in the summary use official trading-session indices modulo five.

Run from the repository root with the protected forecasts available.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.residual_common
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_residual_common.py'
```
