# 5G. Does the extra Fiscal.ai coverage improve forecasts?

**Do not merge the feeds into a single mention flag for forecasting.** The [5F pilot](../../providers/alpaca/README.md) found 427 additional stock-days with a named company in 41 mornings. Applying the existing Massive mention effect to those additional names slightly worsened both error measures for all four forecasts. The short overlap leaves considerable uncertainty about the value of other Fiscal.ai features.

[Scores and intervals](scores.csv) · [Coverage](coverage.csv) · [Loss attribution](attribution.csv) · [Monthly results](months.csv) · [Training dates](training.csv)

## Matched May–June 2026 results

Each entry is the percentage reduction in mean squared error. A negative value indicates higher error. The first two numeric columns compare each model to the [frozen v1 forecast](../../../selection/README.md). The remaining columns isolate the effect of adding Fiscal.ai to the Massive model. Fisher z is the primary scale.

| Forecast | Massive vs v1, z | Combined vs v1, z | Added feed, z | Paired 95% interval, z | Added feed, raw correlation |
|---|---:|---:|---:|---:|---:|
| One session ETF | +0.0049% | −0.0099% | −0.0148% | −0.0293% to +0.0082% | −0.0618% |
| One session LOO | +0.0004% | −0.0015% | −0.0019% | −0.0089% to +0.0045% | −0.0152% |
| Five sessions ETF | +0.0639% | +0.0144% | −0.0495% | −0.1007% to +0.0442% | −0.1159% |
| Five sessions LOO | +0.0625% | +0.0261% | −0.0364% | −0.1025% to +0.0343% | −0.0745% |

We kept all 30 stocks on each of 41 one-session mornings and 37 five-session starts, including no-news observations. The last four June starts lack a full five-session window within the evaluation period. Coverage increased from 550 to 977 of 1,230 and from 498 to 887 of 1,110. Earnings protections left only 405 and 356 rows respectively where the predictions could change.

The comparisons use 2,000 paired ten-session block resamples with all stocks on a date kept together. The table shows pointwise intervals conditional on the forecasts. All four Fisher-z intervals include zero. Both one-session raw-correlation intervals are below zero. There are only about four blocks of data, and five-session outcomes overlap. These are exploratory comparisons. Seven of the eight [target and month comparisons](months.csv) were unfavorable for the extra feed on the z scale.

## What explains the deterioration?

Every fitted coefficient increased the forecast when a name appeared. Among the newly covered observations the Massive forecasts were already too high on average, by 0.0084 to 0.0210 Fisher z depending on the target. The extra coverage raised those forecasts by another 0.00045 to 0.00170 on average.

To separate this change in the overall level from stock selection, the [loss breakdown](attribution.csv) splits each change into the daily mean shift across unprotected stocks and the deviation from that mean. The two contributions to squared error add exactly because the deviations sum to zero within each day. At five sessions, the within-day terms account for 0.0426 of the 0.0495 percentage point loss for ETF and 0.0303 of the 0.0364 loss for LOO. A simple change to the average level would leave most of the five-session loss. A longer prospective sample should distinguish direct issuer events from incidental mentions before estimating a source-specific effect.

## Method and limits

The [pilot](../../../../../scripts/news5g_fiscal.py) reuses the [5G chronological fitter](../../../../../scripts/news5g_eval.py) with a single binary feature. Every month it estimates an adjustment from earlier [5C](../../routing/README.md) Massive company mentions and unprotected v1 forecast residuals whose windows ended before the first test date. The ridge penalty equals the number of training rows. The adjustment uses half the fitted centered residual shift, capped at ±0.10 Fisher z, with zero change on protected dates. The [May and June fits](training.csv) had 444–480 completed training dates.

For each prediction we either keep the Massive flag or switch it on if either feed names the stock. Both arms use exactly the same coefficients and scaling, including in June. Fiscal.ai history is too short to estimate a reliable separate effect. We used the original 5C visibility indicator to reproduce the 5F baseline. No 5D labels or 5E classifiers enter the pilot.

Doubling the correction roughly doubled the losses. On the Fisher-z scale, adding Fiscal.ai to the full-strength Massive model increased mean squared error by 0.0300%, 0.0039%, 0.1005% and 0.0734% in table order.

The incremental losses stayed negative on both scales under all four sensitivity checks. The issuer-aware duplicate check added 437 one-session stock-days and stricter duplicate removal added 341. Delaying only Fiscal.ai by one hour, while retaining Massive through the original 09:00 cutoff and the same morning's duplicate exclusions, added 415. Removing the four surviving earnings reports known to lag issuer publication by over 72 hours removed one Fiscal.ai stock-day, which Massive already covered. The combined flag remained unchanged. The [timing checks](screens.csv) cannot verify other stale stories or first receipt.

## Reproduction

With the 5F caches and frozen selection panels available, run the following commands from the repository root. The [audit](audit.json) records hashes of inputs, code, local predictions and tables.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.news5g_fiscal
.\.venv-training\Scripts\python.exe -m unittest tests.test_news5g_fiscal
~~~
