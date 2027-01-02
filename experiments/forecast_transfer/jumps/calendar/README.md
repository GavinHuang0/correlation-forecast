# Macroeconomic announcement dates at the forecast cutoff

The daily data (`outputs/forecast_transfer/jumps/calendar.parquet`) have one row per exchange session from November 1, 2022 through June 30, 2026. All 917 dates use a 09:00 New York forecast cutoff. October 2022 supplies the initial event history.

**These signals measure announcement timing.** The official calendar (`data/external/official-quant/macro_release_calendar.csv`) was collected on July 24, 2026. The archive provides scheduled release times and dates as subsequently recorded. It lacks a history of schedule announcements, calendar revisions, actual first-publication timestamps, and delivery times. The same-day tests assume a report appeared by its recorded time plus a 15-minute buffer. The prior-day checks reduce sensitivity to that assumption. No local first-print values or contemporaneous consensus estimates were available for these releases, so an economic surprise cannot be measured directly.

## What enters a forecast

The main indicators use the **first exchange session with 09:00 strictly after the recorded time plus 15 minutes**. For example, an 08:30 CPI report is available at 08:45 under the timing assumption. A 10:00 job openings report and an afternoon Fed decision first enter on the next session. Each indicator is binary except for `cal_recent`.

| Columns | Meaning |
| --- | --- |
| `cal_cpi`, `cal_jobs`, `cal_ppi` | Monthly consumer prices, Employment Situation, and producer prices newly available since the preceding forecast. |
| `cal_major` | At least one of these three. |
| `cal_other` | Another selected BLS report, including job openings, employment costs, productivity and costs, or the annual veterans employment report. |
| `cal_fed_prev` | Most recent interval contains an FOMC policy decision. The calendar parser assigns 14:00 to meeting end dates. |
| `cal_recent` | Number of the three preceding forecast dates flagged by either `cal_major` or `cal_fed_prev`, counting each date once. |
| `lag_major`, `lag_fed` | First exchange date whose local midnight follows eligibility. This excludes every release on the current day. The two Fed features coincide. |
| `release_major_today`, `release_bls_today` | An eligible 08:30 release on this same date, for the three monthly series or any selected BLS series. Used with the contemporaneous price response. |

**Advance schedule sensitivities** assume the final calendar was already known. Schedule revisions could introduce lookahead in these variants. Keep them separate from timing-based conclusions. `sched_fed` and `sched_late` identify a same-date Fed decision and a 10:00 BLS release, respectively. `sched_major_next4` and `sched_fed_next4` cover dates after the forecast date through the fourth subsequent exchange session, including intervening holidays. Use these columns only where `sched_complete5` is one. The final four sessions have incomplete forward calendar coverage.

## Calendar checks and exceptions

- The [builder](../../../../scripts/jump_calendar.py) verifies the local files against the official data manifest, reparses the raw sources, checks every selected BLS table row, and compares the parsed entries with the calendar. [Input and output hashes](audit.json) identify this run.
- [Monthly coverage](monthly.csv) shows 43 reports per major series across 44 reference months. October 2025 has no separate release recorded for any of the three. September CPI appears on October 24, payrolls on November 20, and PPI on November 25. November and December PPI both appeared in January 2026. January 2026 payrolls and CPI appear on February 11 and 13. The builder uses the archived dates and leaves missing releases empty. It never fills from usual monthly patterns.
- Of 129 major releases, 127 fell on exchange sessions. Payrolls on April 7, 2023 and April 3, 2026 fell on Good Friday and first enter on the following Mondays. Neither Monday is a same-day release for a price response.
- The Fed archive (`data/external/official-quant/raw/federal_reserve/fomc_current.html`) links implementation notes for 30 decisions. The generic parser also included an August 22, 2025 notation vote on longer-run strategy. That item lacks a policy implementation note and is excluded. Annual Employment Situation of Veterans reports enter only the secondary BLS category.
- The BEA records first appear in January 2025. All 52 BEA releases stay outside the signals because missing history could masquerade as a regime change. The [event ledger](ledger.csv) retains them and the excluded Fed vote with hypothetical eligibility dates for audit. Its last BLS release, June 30 at 10:00, has no eligible forecast within the sample.
- [Yearly totals](coverage.csv) sum indicator values over forecast dates. Multiple releases at the same cutoff can produce a single indicator. For `cal_recent`, these totals sum counts.

Run from the repository root with the training environment.

```powershell
.venv-training\Scripts\python.exe -m scripts.jump_calendar
.venv-training\Scripts\python.exe -m unittest tests.test_jump_calendar -v
```
