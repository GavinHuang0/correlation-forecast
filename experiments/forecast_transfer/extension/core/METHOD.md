# Extending the 22 core features and both correlation targets

The [calendar script](../../../../scripts/extend_core_calendar.py) requests the exchange sessions for 2013–2015 using the project's read-only Alpaca calendar client. The three years supply 756 sessions with eight scheduled 13:00 closes. We join them to the original 2,637 sessions from 2016 through June 2026. The first observation anchors the next overnight return. After 500 complete calendar positions of feature history, the earliest possible forecast date is December 29, 2014. Before the prior archive's first date of December 28, 2017, there are at most 756 additional forecast origins per stock.

## Additional training coverage

The main industry counts apply to each benchmark. The peer-only row gives the incremental stock-day observations available for LOO training beyond the semiconductor main sample. Every original peer basket stays fixed.

| Industry | Earliest one-session origin | Earliest five-session origin | One-session labels | Five-session labels |
|---|---|---|---:|---:|
| Energy | 2014-12-29 | 2014-12-29 | 4,536 | 4,536 |
| Financials | 2014-12-29 | 2014-12-29 | 4,536 | 4,536 |
| Industrials | 2014-12-29 | 2014-12-29 | 4,536 | 4,536 |
| Health Care | 2014-12-29 | 2014-12-29 | 4,320 | 4,248 |
| Semiconductors, main | 2016-06-09 | 2016-06-09 | 2,352 | 2,352 |
| Semiconductors, additional peer-only | 2015-01-05 | 2015-01-09 | 1,788 | 1,428 |

SOXX coverage restricts both target availability and the rolling feature history. For the semiconductor one-session forecast, the target and persistence checks exclude 204 of 4,536 potential new observations. Missing ETF features exclude a further 1,980 despite complete sector state. Of those, 1,788 have all 22 peer core features. The five-session counts are 588 lost to target and persistence checks, 1,596 more to ETF features and 1,428 recoverable for LOO. For the main semiconductor sample, the 2013–2015 prices contribute to feature history but no forecast labels from those years qualify.

The original training procedure can handle missing individual predictors. Among eligible Health Care rows, 443 one-session and 419 five-session examples lack at least one LOO core feature. Among the additional peer-only semiconductor rows, 636 one-session and 300 five-session examples lack at least one of the three regular-session lags. No missing target or required persistence value is used.

## Construction

The [builder](../../../../scripts/extend_core.py) works within each original sector using six stocks and one fund. Each stock retains its five original peers. We join the [earlier regular-session bars](../prices/) to the unchanged SIP archive. January 4, 2016's close-to-open return is [checked independently](bridge.csv) against each symbol's raw public-archive first open divided by the preceding closing price, adjusted for an ex-date distribution. The adjustment is recovered from the archived adjusted-to-unadjusted daily price factors. No levels across the two vendors are compared directly as returns.

Each day uses the opening bar's open-to-close log return, then log returns from consecutive 15-minute closes. Missing bins break continuity. For the pre-2016 bars, a missing official closing or opening interval also suppresses that overnight return. The existing rules govern all later SIP dates. No other sector's coverage can disqualify a stock.

* [Full-day features](../../../../scripts/build_bollerslev_core_features.py) use the overnight gap plus regular-session returns. A full-day pair needs a valid overnight, at least 15 aligned returns and at least 80% of its scheduled intervals. All six stock pairs per benchmark use 1-, 5- and 21-session trailing correlations, and 500-position exponentially weighted correlations with centers of mass 1, 5, 21 and 63. Repeat these seven calculations on downside returns. Each exponential estimate requires the current observation, 490 valid days and at least 99% of the complete weight. Eight additional features average the already normalized exponential estimates for all 15 unordered stock pairs, requiring all 15. The stock and sector components total 22 predictors.
* [Regular-session labels](../../../../scripts/correlation_training/build_targets.py) require all six stocks and the ETF on the identical full regular-session grid, including the shorter official schedule on early closes. Each LOO interval averages the other five stocks' simple returns with equal weights, then converts back to log return. Five-session correlation uses the sum of covariances divided by the square root of the product of summed variances. Each target finishes within its chronological partition. Missing labels remain missing.
* [Lagged histories](../../../../scripts/transfer_history.py) use only completed sessions before the forecast. The principal regressions use 1-, 5- and 21-session regular-hours correlations alongside the 22 full-day features. We retain the other historical lags for parity with the original archive.

## Eligibility

The main table, `dense.parquet`, follows the original v2 design. It requires complete ETF pair and sector features. Model-specific fitting requires both a valid label and a valid persistence benchmark for that horizon. Individual missing predictors follow the original training procedure. In particular, LOO inputs can have gaps even on valid ETF dates.

A disjoint sensitivity table, `semiconductor_loo.parquet`, contains only additional semiconductor dates before the earlier archive with all 22 LOO features and incomplete ETF features. This is an extra training option only for the peer models. We preserve the same strict common target and lag rules, including the SOXX requirement. The sensitivity isolates support lost specifically to the ETF feature requirement.

[Eligibility](eligibility.csv) assigns each potential new stock-date to the first applicable exclusion in the order of missing target, missing persistence, missing sector state and missing ETF pair. Extra peer support is a subset of that final exclusion. [Coverage](coverage.csv) shows actual usable rows, completeness and dates by sector, year, target and eligibility type. Counts are based on forecast start dates. Outcomes completed just after the December 2017 boundary remain valid because the training sample continues through 2019 or later.

## Validation

The [overlap replay](controls.csv) recomputes the original forecasts' inputs and labels from December 28, 2017 through March 2018, using additional trading days through April 12 solely for outcome completion. Require equality of stock-date keys, missingness and all numerical fields within 10⁻¹⁰. The [independent array implementation](../../../../scripts/extend_core_verify.py) reconstructs stock, ETF and peer returns directly from bar files at selected dates before and after the vendor boundary. It recomputes all 36 distinct full-day features, six model lags and four raw correlation labels. See the [stock-level check](direct.csv) and [file hashes](audit.json).

The 1,890 overlap rows matched on all 96 numeric fields to within 7.5 × 10⁻¹⁴. Independent checks across 270 stock-dates matched 11,956 numeric values to within 1.8 × 10⁻¹⁴ and agreed on the 464 missing values. At the feed boundary, the maximum overnight discrepancy was below 0.005 basis points across 35 securities, including JPM's ex-dividend date. The [tests](../../../../tests/test_extend_core.py) cover official sessions, early closes, missing bars, rolling support, temporal cutoffs, separate semiconductor eligibility and adjustments.

## Reproduction

Run the calendar step before the price backfill. The offline control requires only the official calendars and original project archive. The last two steps require completed annual price files and archived source adjustment factors.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.extend_core_calendar
.\.venv-training\Scripts\python.exe -m scripts.extend_core --control
.\.venv-training\Scripts\python.exe -m unittest tests.test_extend_core
.\.venv-training\Scripts\python.exe -m scripts.extend_core --jobs 5
.\.venv-training\Scripts\python.exe -m scripts.extend_core_verify
~~~
