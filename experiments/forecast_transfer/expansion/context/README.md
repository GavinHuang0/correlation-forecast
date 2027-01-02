# One-session inputs for the additional stocks

The [builder](../../../../scripts/expansion_context.py) constructs 34 context fields in the [v2 schema](../../../../scripts/correlation_training/build_modeling_panel.py). Each added name receives the dates of its original sector in the modeling panel. Fields are stored before any model transforms. The one-session estimates combine them with 25 correlation inputs. Five-session estimates use the correlation inputs alone.

## What changes with training membership

- **Thirteen stock-level inputs.** The calculation uses the [existing aggregation functions](../../../../scripts/build_additional_quant_features.py) on all 2,637 official trading sessions before selecting the sector dates. Lagged regular volatility and relative volume require a complete previous session. Relative volume compares that session with the preceding 20 sessions, requiring ten observations. A missing session does not shift these lags.
- The premarket window includes 15-minute bars starting at 04:00 through 08:45 New York time. The overnight return uses the prior official session's regular close and the last observed premarket close. The aftermarket window begins at the official close, including early closes, and excludes bars starting at or after 20:00. Its features enter only on the next official session. The price supplement begins 1 November 2022. Absent observations remain missing, with separate flags for premarket and prior aftermarket availability.
- **Twenty-one shared inputs.** The fixed v2 panel supplies ETF, macroeconomic and calendar values plus lagged return dispersion among the six original stocks. The builder checks that the six stocks agree on every shared value for each industry and date before reusing it. This keeps these predictors identical when adding new training labels.
- All values across [9,750 control observations](controls.csv) of AMD, JPM, XOM, JNJ and CAT reproduced the original panel, including its missingness, to a tolerance of 1e−12. The controls span all five industries.

## Coverage and price checks

The new [training stock context](features.csv) contains 39,000 rows on 2,136 distinct dates across the five industries. The calendar (`data/prices/alpaca/calendar/2016-01-01_2026-06-30.json`) spans 2,637 regular sessions, including dates used for feature warm-up. Coverage below counts a stock-date if any bar is present in that window. Individual 15-minute grids can still have gaps.

| Window | Bars | Observed stock-dates | Possible stock-dates |
|---|---:|---:|---:|
| Regular | 1,366,171 | 52,740 | 52,740 |
| Premarket | 92,075 | 15,496 | 18,340 |
| Aftermarket | 105,412 | 18,340 | 18,340 |

On the original sector dates, 38,989 rows had both lagged volatility and relative regular-session volume. The other 11 had missing observations. There were 15,496 available premarket forecasts and 18,320 rows with a previous aftermarket session. The last 20 aftermarket observations cannot enter a feature until the following session. This run includes the corrected BK history, with both regular-session lags and prior aftermarket inputs on all 27 dates from 21 May to 30 June 2026.

The [price audit](prices.csv) checks the annual price chunks against manifest hashes and row counts, exchange timestamps, regular and extended windows, time grids, duplicate bars, positive prices, OHLC ordering and nonnegative volume. The [large-move log](large_moves.csv) lists absolute changes above 20% within a bar (high versus low), between successive observed closes within the same session, or between the previous official regular close and the next session's opening price. These are diagnostic flags. No observed returns are winsorized or discarded because of them. An extended session can have as little as one observed bar. Missing bars do not imply zero trading.

The [large-move log](large_moves.csv) contains eight flags, all in the regular session. Five were overnight price moves (OXY three times, HAL and FDX once each). Three were intrabar ranges (SCHW, VLO and LLY). The [opening reversal check](opening_reversals.csv) separately compares each 09:30 opening price to the previous session's last observed close and to the 09:30 bar close. It flags an opening price more than 10% above both closes or more than 10% below both closes. The check spans all 50 stocks and all five industry ETFs. It flagged HAL and OXY on 10 March 2020, then MS, UNP, UPS, XOM, VLO and LLY on 24 January 2023. No ETF met the threshold. These are in-sample price concerns for the final evaluation window. Such moves affect return and correlation calculations and warrant investigation before interpreting small improvements. The check cannot establish whether a trade was valid.

## Reproduction

The [feature coverage](features.csv) gives nonmissing counts on the fixed dates before stock-specific target eligibility. The [input manifest](features.json) includes hashes of the local sources and result (`outputs/forecast_transfer/expansion/context.parquet`). From the project root, run the following after the separate price archive has been downloaded.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.expansion_context --controls
.\.venv-training\Scripts\python.exe -m scripts.expansion_context --quality
.\.venv-training\Scripts\python.exe -m scripts.expansion_context --openings
.\.venv-training\Scripts\python.exe -m scripts.expansion_context
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_expansion_context.py'
```
