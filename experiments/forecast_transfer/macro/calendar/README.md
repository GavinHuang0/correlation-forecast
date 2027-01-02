# 3A — free US consensus archives

**Two downloadable calendar archives cover 352 surveyed US figures from January 2022 through June 2026. Every reported actual matched an official release.** Consensus values are historical estimates as shown by the providers. Neither file demonstrates exactly when each expectation was available, or whether the provider revised it after the release. Use these estimates as a retrospective cross-check and distinguish them from dated pre-release documentation.

## Sources and timing

* The primary [Investing.com calendar archive](https://huggingface.co/datasets/thomas819/eurusd-dax-calendar-data/blob/bd0d806d09be1380fbac69cbbf3dac6119745168/calendar.csv) contains separate actual, forecast and previous columns. [Investing.com](https://www.investing.com/economic-calendar) describes forecast as a pre-release consensus of economists. The archive is pinned to a revision from August 2026. The numeric estimate does not come with a survey collection timestamp, a respondent list or the exact statistic used.
* The [Forex Factory archive on Kaggle](https://www.kaggle.com/datasets/seyyedalimajedi/forexfactory-news-csv) is version 1 from October 2026. It also separates the forecast, previous and reported values. The archives could share information sources. Their agreement checks consistency but cannot prove that two independent surveys supplied the medians.
* The official [BLS release ledger](../bls/prints.csv) and dated Federal Reserve policy statements provided the dates, New York times and actual outcomes for the [verification](verification.csv). We used the existing official US calendar to align the event dates. The vendor time fields have different clocks, so neither is used to decide eligibility. The 316 BLS figures were released at 08:30 Eastern. All 36 scheduled FOMC decisions were issued at 14:00 and belong only in a subsequent morning forecast.

## Coverage and reconciliation

| Series | Rows | Actuals matching official values in both feeds | Forecasts agreeing across feeds |
|---|---:|---:|---:|
| CPI month over month | 52 | 52 | 50 |
| Core CPI month over month | 52 | 52 | 49 |
| PPI month over month | 53 | 53 | 50 |
| Core PPI month over month | 53 | 53 | 51 |
| Nonfarm payroll change | 53 | 53 | 31 |
| Unemployment rate | 53 | 53 | 52 |
| Fed funds upper bound | 36 | 36 | 36 |
| **Total** | **352** | **352** | **319** |

* In the July 2024–June 2026 evaluation period, 149 of 152 expectations agree. December 6, 2024 payrolls and unemployment, and January 14, 2025 core PPI are the three differences. Across the full sample, only the April 7, 2023 payroll comparison flips from strictly above expectation to strictly below it. Four others change between a miss and an exact match.
* The [December 18, 2025 BLS release](https://www.bls.gov/news.release/archives/cpi_12182025.htm) reported a two-month CPI move in the absence of an October observation. Neither headline nor core has a comparable monthly release. Both remain absent. The December 16, 2025 payroll and January 14, 2026 PPI publications also contained October catch-up figures. [These extra rows](unsurveyed.csv) have no corresponding expectations and stay outside the release matrix. We retained the surveyed November figures on those dates.
* The Fed series uses the upper end of the target range. Both feeds showed a miss only on [June 15, 2022](https://www.federalreserve.gov/newsevents/pressreleases/monetary20220615a.htm) and [September 18, 2024](https://www.federalreserve.gov/newsevents/pressreleases/monetary20240918a.htm). Only one nonzero move falls in the four evaluation halves. This is weak support for measuring the impact of policy through the target surprise alone. It does not measure statement or rate-path surprises.
* All fields are in percentage points except payroll changes, which are in thousands of jobs. The [merged ledger](consensus.csv) has one row per announcement date and indicator. The unprefixed fields come from [Investing.com](investing.csv), while ff_ denotes [Forex Factory](forex.csv). Previous values can contain revisions and differ in 52 rows. They are excluded from the surprises. Vintage verification is false for each retrospective record, even for rows with identical expectations.

## Reproduction

Use the project training environment. Both public downloads are cached under outputs/forecast_transfer/macro/calendar/raw and pinned by SHA-256. The [parser](../../../../scripts/macro_calendar.py) checks US release dates, units, monthly reference periods, duplicates and catch-up records. The [verification program](../../../../scripts/macro_calendar_verify.py) parses the dated FOMC statements and compares both archives against the official prints, including the BLS file from the related study. The fetch options read the network only for missing files.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.macro_calendar --fetch
.\.venv-training\Scripts\python.exe -m scripts.macro_calendar_verify --fetch
.\.venv-training\Scripts\python.exe -m unittest tests.test_macro_calendar
~~~

[Input and normalization hashes](audit.json) · [Official release hashes](verification.json) · [Per-series counts](coverage.csv)
