# Pre-open response to releases at 08:30 ET

The shared daily input for both horizons is `outputs/forecast_transfer/jumps/response.parquet`. It has one row for each of 917 exchange sessions from November 1, 2022 through June 30, 2026. Rebuild with `python -m scripts.jump_response` from the project root. Run `python -m unittest tests.test_jump_response` to check time alignment, missing prices and signs.

## Information available before 09:00

The adjusted SIP archive uses 15-minute bars labeled by start time. The script checks manifests, file digests, UTC timestamps against Eastern dates and local start times, and uniqueness. It takes the final recorded close of the bars starting at 08:00, 08:15 and 08:30 ET. The latest included bar ends at 08:45. The 08:45 start is excluded.

- `pre_` measures the log change between the bars ending at 08:15 and 08:30.
- `resp_` measures the log change between the bars ending at 08:30 and 08:45, including the first trades following an 08:30 announcement.
- `spy_overnight` measures the log change from the preceding regular close through 08:30, scaled by trailing SPY volatility. `abs_overnight` takes its magnitude. The control overlaps the `pre_` window.
- `resp_minus_pre` subtracts the control window's absolute scaled SPY move from the response window's absolute scaled SPY move.

Each instrument's scale is the square root of the mean daily sum of squared 15-minute regular-session log returns over the **previous 21 completed exchange sessions**. SPY uses the official regular grid, including shortened sessions. Stocks use the lagged stock variance component `etf_var21` from `scripts.component_history`. SPY and stock scales represent a full session, even though each response window lasts 15 minutes.

## Features in both windows

| Suffix | Definition |
| --- | --- |
| `spy`, `abs_spy`, `down` | Signed scaled SPY change, its magnitude and positive magnitude of any decline |
| `n`, `sector_n` | Counts with both prices, out of 30 stocks and five sector ETFs |
| `breadth`, `sectors` | Absolute mean of return signs among observed stocks or sector ETFs, with unchanged prices counting as zero |
| `align` | Fraction of observed stocks with the same nonzero return sign as SPY |
| `size`, `dispersion` | Absolute mean and population standard deviation of signed scaled stock moves after clipping each at ±5 |

Both bars must contain an observed close. Missing pairs are excluded without carrying prices forward. Stock coverage ranges from 9 to 29 in the control and 8 to 28 in the response, with medians of 17 and 16. The measured stock subset can change between windows. The last trade can precede the exact bar end. Thin trading and selection of active stocks may therefore affect the breadth estimates. All stock and SPY summaries are present on every date. Sector breadth is missing on one control date and two response dates. The files `pairs.csv`, `coverage.csv` and `audit.json` contain daily counts, feature ranges by year and provenance.

## Check against the release calendar

Medians over the full sample after joining `calendar.parquet` on `forecast_date` and grouping by `release_major_today` and `release_bls_today`. These indicators restrict attribution to the actual 08:30 release date, excluding announcements rolled from market holidays.

| Same-day 08:30 ET category | Dates | Absolute SPY before | Absolute SPY after | Stocks aligned with SPY after |
| --- | ---: | ---: | ---: | ---: |
| CPI, employment situation or PPI | 127 | 0.063 | 0.338 | 78.9% |
| Other recorded BLS release | 44 | 0.066 | 0.115 | 61.7% |
| No recorded BLS release | 746 | 0.061 | 0.084 | 60.0% |

These describe observed price changes. Other news and concurrent releases can contribute. Inferring an economic surprise relative to expectations would require historical consensus data. Forecast gains must be assessed separately on subsequent regular-session outcomes.
