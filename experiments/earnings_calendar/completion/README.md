# All 300 earnings dates in the test period have advance evidence

The [release-session follow-up](../sessions/README.md) supplied the last 30
sessions and tested their incremental value against the calendar below.

We recovered dated company announcements for the last **21 reports across
eight stocks**. They were published 13 to 82 calendar days in advance, with a
median of 28 days. The dates matched all 21 subsequent releases. The forecast
improvement from these additions was small and depended heavily on
ConocoPhillips. The full calendar remains worth testing on fresh dates.

## What changed

The completed schedule (`data/external/earnings_calendar/completed_with_timing.csv`)
retains all 498 earlier records and adds 21 issuer notices and two timing
updates. It preserves multiple versions of some schedules. The
[previous 279-date study](../expansion/README.md) remains the comparison.
Only the ten release quarters from January 2024 through June 2026 have complete
date coverage. The 2016–2026 archive of realized results is separate.

| Stock | New dates | Days of notice | Five-session windows found before | Found now |
|---|---:|---:|---:|---:|
| AbbVie | 4 | 22–29 | 4/20 | 20/20 |
| AMD | 2 | 13–29 | 10/10 | 10/10 |
| Boeing | 1 | 21 | 1/5 | 5/5 |
| Caterpillar | 3 | 14 | 15/15 | 15/15 |
| ConocoPhillips | 6 | 30–51 | 27/30 | 30/30 |
| Gilead | 3 | 14–21 | 12/15 | 15/15 |
| Morgan Stanley | 1 | 82 | 5/5 | 5/5 |
| Micron | 1 | 28 | 5/5 | 5/5 |
| **Total** | **21** | **13–82** | **79/105** | **105/105** |

The window counts include all calendar signals, including overnight filings
and the 13- and 52-week fallback projections. A window counts if the forecast
covers the first regular trading session affected by a report. These windows
overlap. The [per-report audit](new_reports_ex_post_only.csv) includes both the
date and session evidence, the two availability cutoffs and the measured hits.

The company sources specified a release session in 19 cases. For the other
two, [Boeing](https://investors.boeing.com/investors/news/press-release-details/2024/Boeing-to-Release-Third-Quarter-Results-on-October-23/default.aspx)
and [Micron](https://www.nasdaq.com/press-release/micron-technology-report-fiscal-second-quarter-results-march-20-2025-2025-02-20)
gave release dates. Subsequent dated previews identified
[Boeing before the open](https://www.zacks.com/stock/news/2352629/should-you-buy-hold-or-sell-boeing-stock-ahead-of-q3-earnings-release)
and [Micron after the close](https://www.zacks.com/stock/news/2431736/micron-stock-before-q2-earnings-a-smart-buy-or-risky-investment).
The forecast accepts a timing update only after both sources are available
and give the same date. No conference-call time was treated as a release time.
Four issuer notices included planned clock times, three for Caterpillar and
one for Morgan Stanley.

Every new item has a source link and a description in the [health care](health.csv),
[industrial](industry.csv), [ConocoPhillips](cop.csv) or [finance and semiconductor](finance_tech.csv)
files. Some dates appeared in unrelated headlines, including
[AMD's October 2025 partnership announcement](https://www.sec.gov/Archives/edgar/data/2488/000119312525230895/d28189dex991.htm).

Across all 30 stocks, 300 of 300 dates and 270 release sessions are covered.
The remaining 30 date-only records are MPC (10), BA (9), MU (9) and EOG (2).
The [full audit](all_stocks_ex_post_only.csv) shows the final version and actual outcomes.
Use only the versioned schedule to forecast. Outcome files ending in
`_ex_post_only.csv` are for evaluation.

## What changed in the forecasts

The first two columns of estimates are reductions in mean squared error of
Fisher-transformed correlations relative to the active models. The third
compares the completed and prior calendars directly. ETF is the sector fund.
LOO is the benchmark formed from the other five stocks in the sector.

| Target | 279 dates vs active | 300 dates vs active | 300 vs 279, paired 95% interval | Half-years won vs 279 |
|---|---:|---:|---:|---:|
| One session, ETF | 0.282% | 0.315% | 0.033% [−0.024, 0.125] | 2/5 |
| One session, LOO | 0.298% | 0.350% | 0.052% [−0.018, 0.162] | 2/5 |
| Five sessions, ETF | 4.213% | **4.456%** | 0.253% [−0.086, 0.758] | 4/5 |
| Five sessions, LOO | 3.475% | **3.654%** | 0.185% [−0.085, 0.550] | 3/5 |

**The incremental gains are uncertain.** All four intervals for the last
21 dates include zero. The full five-session calendar beat the active models
in all five half-years for both benchmarks. The paired intervals against the
active models were 2.64% to 6.81% for ETF and 1.86% to 5.95% for LOO.

- **Detection improved.** The [alignment audit](alignment_ex_post_only.csv)
  shows 1,482 of 1,494 actual five-session windows identified across all 30
  stocks, up from 1,456. False positives fell from 234 to 198. Precision rose
  from 86.2% to 88.2% and recall from 97.5% to 99.2%. Notices alone identified
  1,436 windows. Some earlier previews arrived too late for the first forecasts.
- **Concentration matters.** We reran the forecasts after observing the
  [sector results](sectors.csv), keeping every stock in the test. Withholding
  the six new COP notices reduced the gains over 279 dates to 0.036% for ETF
  and 0.043% for LOO. Withholding only the [February 8, 2024 notice](https://www.conocophillips.com/news-media/story/conocophillips-to-hold-fourth-quarter-earnings-conference-call-on-thursday-feb-8/)
  left 0.111% and 0.096%. The notice removed false earnings flags from five
  forecasts starting January 26 through February 1. The fallback projections
  had placed the earnings reaction too early.
- **Timing updates contributed little.** Using only the new issuer evidence
  yielded five-session gains of 0.253% and 0.189% over the prior calendar.
  Delaying all new evidence seven days had little effect. Moving the 21 dates
  four weeks later worsened performance relative to their published dates.
- **News text added little after the controls.** Including stock effects
  with the calendar gave 5.21% and 6.35% reductions against active forecasts.
  The three existing lexical features added only 0.005% and 0.008% relative
  to those controls. Both intervals included zero.

See the [full scores](scores.csv) for each comparison, half-year, and stock
subset. The `eight` subset includes all scored dates for the eight companies.
The `ex_cop` subset omits COP when scoring. The `without_cop` model instead
withholds the six new notices and retains all stocks in the full comparison.

## Timing, validation and reproduction

The [runner](../../../scripts/earnings_notice_completion.py) finds the 21 empty
stock-quarters from the frozen schedule alone. New notices enter at midnight
New York time following publication. Each forecast uses the latest version
per stock and release calendar quarter available strictly before 09:00 ET.
An unknown session permits both reaction days. The remaining
[forecast rules](../asof/README.md) are unchanged.

The runner checks that the exported schedule reproduces the in-memory flags,
and that the prior signals and forecasts match the saved run. It recalibrates
the residual corrections using only mature earlier labels on the same 73,800
forecast rows. Paired intervals use 2,000 draws of ten-session blocks within
each of five half-years, keeping all stocks together. This test period has
been examined previously. Intervals are unadjusted for multiple comparisons.
The dates were recovered retrospectively from surviving public material.
Missing revisions and later edits remain possible. A live feed's coverage
could differ.

Run with the [previous study's local caches](../expansion/README.md#reproduce-offline).
The [manifest](inputs.json) fingerprints the sources, comparison data and completed
schedule. Per-row predictions (`outputs/earnings_calendar/completion/predictions.parquet`)
remain local. No active model or trading configuration was changed.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.earnings_notice_completion
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_earnings*.py'
~~~
