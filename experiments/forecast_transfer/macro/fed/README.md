# FOMC surprises from short-rate futures

The [San Francisco Fed U.S. Monetary Policy Event-Study Database](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/) provided free, complete market-based surprises for **30 of 30 scheduled policy decisions** between November 2022 and June 2026. All 30 statement dates and first eligible forecast dates agree with the [existing Federal Reserve calendar](../../jumps/calendar/ledger.csv). Sixteen of those decisions fall in July 2024–June 2026. The [ledger](ledger.csv) includes another 77 earlier scheduled meetings back to January 2013 for estimating historical scales. Seven unscheduled events are excluded.

## Measuring surprises

The [source workbook](https://www.frbsf.org/wp-content/uploads/USMPD.xlsx) was updated December 10, 2026. Its underlying observations are changes in futures-implied rates over narrow windows around the announcement, with LSEG Tick History as the main source. The [methodology paper](https://www.frbsf.org/wp-content/uploads/wp2025-30.pdf) explains event-window construction. We use these changes to measure repricing of the expected rate path. They can reflect new information in the statement, the press conference and other news. They do not provide a contemporaneous survey median or the actual policy rate announcement. No equity returns enter these measures.

All rate changes in the ledger are in **basis points**. A positive sign means higher expected rates. The source's percentage-point fields are multiplied by 100.

| Ledger field | Definition |
|---|---|
| release_date, release_et | Statement date and time in New York |
| window_end_et, forecast_date | End of full measurement window and first eligible stock forecast date |
| mp1_bp, mp2_bp | USMPD statement-window surprises for the current and next meetings, inferred from federal funds futures |
| path_bp | Fixed arithmetic mean of the first four quarterly futures rate changes over the full monetary event |
| statement_bp, press_bp | Same arithmetic mean measured over the separate statement and press conference windows |
| ed1_bp through ed4_bp | Individual full-window contract changes, using Eurodollar contracts through 2021 and SOFR from 2022 |

The fixed weights avoid estimating principal components or residual regressions on later meetings. This is our own transparent summary of the four futures movements. It differs from the San Francisco Fed's published principal-component index. The extended history spans a change of instrument and economic conditions. Use only earlier meetings when scaling these surprises.

## Evidence and timing

In the 30 recent meetings the statement window ran from 13:50 to 14:20 Eastern, and the press conference window from 14:20 to 15:30. Across all 30 the two quarterly rate averages sum to the full event measure within 10⁻⁸ basis points. Each measurement must finish at least 15 minutes before the forecast, with equality excluded. All enter at 09:00 on a **subsequent trading day**. For example, the June 18, 2025 meeting first enters on June 20, after the Juneteenth closure. For older meetings without a press conference the full window equals the statement window. Missing press-conference observations remain empty.

The 30 path changes ranged from −15.56 to +17.50 basis points, with a sample standard deviation of 7.50. The immediate target surprise had a standard deviation of 2.36. On September 18, 2024 the current target surprise was −11.875 basis points, the statement path shift was −11.625, and the press conference reversed 5.750, leaving a full path shift of −5.875.

**Availability caveat.** The underlying futures quotes could have been observed by the following session. The San Francisco Fed compiles this research data retrospectively. The archive cannot establish what an individual subscriber received at that time or reproduce an earlier workbook vintage. Treat this as a historical reconstruction. A live implementation would require timely short-rate data.

## Reproduction

Run from the project root after the 1F.2 calendar and earlier jump calendar have been built. The [builder](../../../../scripts/macro_fed.py) fetches the workbook only if the cached file is absent. The upstream workbook can change, so verify the digest against the [audit](audit.json) for this vintage. The [tests](../../../../tests/test_macro_fed.py) cover units, missing contracts, forecast timing, holidays and ledger consistency.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.macro_fed
.\.venv-training\Scripts\python.exe -m unittest tests.test_macro_fed
~~~
