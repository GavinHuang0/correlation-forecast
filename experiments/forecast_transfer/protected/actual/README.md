# Checking forecast-time earnings flags against reported results

**These realized dates are for evaluation only.** The [scoring code](../../../../scripts/protected_actual.py) appends masks to saved predictions. The calibration models use only the [as-of calendar](../../calibration/README.md), which can include projections, filings and notices available by the forecast cutoff.

The event archive (`data/external/earnings_calendar/events.csv`) covers ten reports per company from January 2024 through June 2026. All 300 reports have a release session. For each premarket report we use the first exchange session on or after its date. For a post-close report we use the first session strictly afterward. These dates match the previous [retrospective timing study](../../../earnings_calendar/sessions/README.md) on every forecast. The [clock audit](../../../earnings_calendar/README.md) has publication minutes for 298 of the 300 reports. The missing minutes for Goldman Sachs and Citi do not affect the session classification.

## Matched forecast counts

Counts apply separately to ETF and peer forecasts. Each five-session report can appear at up to five forecast starts. The [alignment table](alignment.csv) gives precision, recall and counts for each target.

| Horizon and window | Realized rows | Flagged at cutoff | Correct | Missed | Extra flags |
|---|---:|---:|---:|---:|---:|
| One session, own reaction | 300 | 360 | 300 | 0 | 60 |
| One session, first two starts afterward | 600 | 600 | 600 | 0 | 0 |
| One session, any other sector member | 1,215 | 1,321 | 1,215 | 0 | 106 |
| Five sessions, own reaction | 1,494 | 1,659 | 1,482 | 12 | 177 |
| Five sessions, first start afterward | 297 | 297 | 297 | 0 | 0 |
| Five sessions, any other sector member | 4,357 | 4,367 | 4,234 | 123 | 133 |

Peer windows include any of the other five stocks in the sector, including cases with simultaneous own earnings. Their forecast-time flag uses the joint model's count of scheduled or filing-based peer signals. The own post window uses the previous one-session notices. All offsets count exchange sessions, including sessions without a forecast start in the five-session test.

The [report ledger](coverage.csv) reconciles six excluded five-session origins near the June boundaries for Micron, three in 2024, two in 2025 and one in 2026. The first post-reaction start for each of those reports is also excluded because its five-session outcome would extend into July. All scored outcomes end by June 30, 2026. The previous quarter provides history at the left boundary. Any missing issuer-quarter, unknown session or out-of-range target fails the audit.

The [12 missed starts](missed.csv) span ten reports by AMGN, CVX, DE, EOG and MRK. None had a nearby notice in the as-of calendar at that cutoff. Ten had a flagged peer in the same sector. These misses explain why retaining the baseline on every flagged own event and post window still leaves a small amount of five-session earnings exposure.

Run the audit from the project root using the local [frozen inputs](inputs.json).

```powershell
.\.venv-training\Scripts\python.exe -m scripts.protected_actual
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_protected_actual.py'
```
