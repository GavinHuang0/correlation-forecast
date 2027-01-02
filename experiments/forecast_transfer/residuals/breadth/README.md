# Premarket breadth and relative volatility shocks

The largest apparent gain was for one-session peer forecasts. The joint correction improved their Fisher-z mean squared error by 0.29% on the four halves after 2024 H1, including unchanged protected forecasts. Results for the other targets were weak. Treat these as exploratory results from the existing archive.

| Feature set | One ETF | One peers | Five ETF | Five peers |
|---|---:|---:|---:|---:|
| Joint | −0.029% | +0.290% | −0.149% | −0.022% |
| Market only | +0.006% | +0.238% | −0.088% | −0.080% |
| Local only | −0.091% | −0.005% | −0.249% | −0.147% |
| Joint delayed by 20 sessions | −0.612% | −0.481% | −0.557% | −0.267% |

## Where did the one-session peer gain come from?

On [unprotected dates](conditions.csv) the joint fit gained 0.33% with a paired pointwise 95% interval of [−0.40%, 1.09%]. Market alignment alone gave little guidance. On the 149 dates where average sign magnitude across the 30-stock universe reached 0.6, the change was +0.27% versus +0.35% on the remaining 352 dates.

A follow-up split found larger overpredictions on **402 unprotected starts** where the stock's volatility-scaled premarket move differed from the average of its available peers by at least one unit. The one-session peer baseline bias there was +0.0701 Fisher z. The joint fit reduced it to +0.0252 and decreased error by 3.47% [0.87%, 6.59%] in this subset. The subset contributed 0.119 percentage points to the overall 0.290% gain. It improved in each of the four halves and omitting any single sector left a gain of 2.60% to 4.59%.

This split followed examination of aggregate results. The intervals use 2,000 paired ten-date block draws within each half. All stocks remain together and days with no qualifying rows retain zero loss in the resampling grid. These intervals exclude model search uncertainty. The [gap follow-up](../gap/README.md) asks whether specifically targeting the individual stock is useful once the sector and date are held constant.

## Information set and estimation

The [implementation](../../../../scripts/residual_breadth.py) checked compressed source files against their original hashes and reconciled bar starts in UTC and New York time. It matched the modeling panel's 09:00 premarket returns exactly. The new features use the last available 15-minute close **by 08:45 New York**, allowing 15 minutes ahead of the forecast cutoff. Prior closes use each exchange session's official final bar, including shortened days. The [audit](audit.json) covers 645 sessions including the 20-day delay warm-up. Of 18,750 stock-days from January 2024 through June 2026, 1,409 had no 08:45 mark. At least 21 stocks had marks on each date.

For each stock compute the log change from the prior close to that premarket mark, divide by the square root of its [mean realized variance across 21 previous sessions](../../components/history/README.md) and cap to ±5.

- Market features are the absolute average sign, log one plus absolute mean move and log one plus cross-sectional standard deviation. These use every available stock of the 30.
- Local features subtract the corresponding market summaries from those of the other five sector stocks. An additional input is log one plus the absolute difference between this stock and the average of its available peers. Peer statistics require at least two other stocks.
- The delayed control shifts the whole feature set by 20 exchange dates before filtering targets. Instruments with missing data contribute no value to the cross-sectional averages. Missing standardized predictors are filled with zero.

The benchmark is the extended protected ETF rule or uniform peer calibration. The first half of 2024 initializes the sample. At each later half, the [fit](training.csv) uses unprotected rows in earlier halves only, with every label ending before the new half. It centers realized minus predicted Fisher z, standardizes predictors on these training rows, caps to ±5 standard deviations, and fits ridge without an intercept using a penalty of 0.1 times the training count. Only unprotected forecasts receive the resulting correction.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.residual_breadth
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_residual_breadth.py'
```
