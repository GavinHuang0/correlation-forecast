# Advance earnings dates for the remaining nine companies

The [follow-up study](../completion/README.md) filled all 21 remaining date
gaps and tested those additions against the calendar described here.

**All 90 test-period reports have a dated advance schedule or preview.** For
88, a source also placed the release before the open or after the close.
Across 30 stocks, the expanded schedule reduced five-session error in every
half-year against the previous calendar. Keep it as a candidate for a fresh
test. The one-session forecasts showed no clear improvement.

## What the archive contains

The main schedule (`data/external/earnings_calendar/expanded_notices.csv`)
has 477 records. It preserves the 351 original notices and adds one date for
each of 126 company-quarters from January 2023 through June 2026. The
schedule with additional timing (`data/external/earnings_calendar/expanded_with_timing.csv`)
has 498 records including revisions and timing updates. To reconstruct a
forecast, keep the last entry available strictly before 09:00 New York time
per stock and release calendar quarter. Preserve file order for ties.
Use the [runner](../../../scripts/earnings_notice_expansion.py) for the complete
cutoff and fallback rules.

In the January 2024 through June 2026 test, the nine companies broke down as follows.
Counts refer to reports. A session identifies premarket versus after close.

| Company | Issuer dates | Preview dates | Sessions from date source | With supplemental timing | Median days of notice |
|---|---:|---:|---:|---:|---:|
| Chevron (CVX) | 0 | 10 | 8 | 10 | 3 |
| Deere (DE) | 0 | 10 | 6 | 10 | 4.5 |
| EOG Resources (EOG) | 0 | 10 | 7 | 8 | 5 |
| Johnson & Johnson (JNJ) | 10 | 0 | 10 | 10 | 42 |
| Lockheed Martin (LMT) | 10 | 0 | 10 | 10 | 21.5 |
| Merck (MRK) | 2 | 8 | 7 | 10 | 3.5 |
| Pfizer (PFE) | 10 | 0 | 0 | 10 | 42 |
| SLB | 10 | 0 | 10 | 10 | 26 |
| Union Pacific (UNP) | 10 | 0 | 10 | 10 | 28 |
| **Total** | **52** | **38** | **68** | **88** | |

All 90 dates and all 88 specified sessions matched the release history.
The [nine-stock audit](quarters_ex_post_only.csv) includes the original links,
planned times where stated, and separately the publication times. For 30 reports,
[Johnson & Johnson](https://www.investor.jnj.com/investor-news/news-details/2025/Johnson--Johnson-to-Host-Investor-Conference-Call-on-First-Quarter-Results/default.aspx),
SLB and [Union Pacific](https://www.up.com/press-releases/financial/1q24-earnings-date-nr-240328)
provided a clock time in advance. The times can be approximate. All 90
reports have a publication minute in the separate results archive. Syndicated
copies may lag the first public release.

The two unknown advance sessions are EOG on [May 2, 2024](https://www.prnewswire.com/news-releases/eog-resources-reports-first-quarter-2024-results-302134960.html)
and [February 24, 2026](https://www.prnewswire.com/news-releases/eog-resources-reports-fourth-quarter-and-full-year-2025-results-announces-2026-capital-plan-302696182.html).
Both wires ultimately carried a 16:15 ET timestamp. The [February weekly preview](https://haikhuu.com/reports/weekly-preview-02232026)
gave only a PM designation. Neither realized clock was used to narrow the forecast.

The [30-stock audit](all_stocks_ex_post_only.csv) covers all 300 reports.
It shows 249 with an advance date and session, 30 with only a date and 21
without a dated schedule. The 21 gaps are in ABBV, AMD, BA, CAT, COP, GILD,
MS and MU. These outcome audits are for evaluation only. The longer
[2016–2026 release history](../README.md) is unchanged.

## Evidence and timing rules

We collected free public sources by hand. Each row in the [energy](energy.csv),
[health care](health.csv), [industrial](industry.csv), [additional](additional.csv)
and [timing](timing.csv) files records the publication date, link and interpretation.

- A dated release plan takes priority once the company publishes it. For example,
  [Merck's acquisition announcement](https://www.merck.com/news/merck-completes-acquisition-of-eyebio/)
  gave the date of its next results. A dated third-party forecast such as
  [this Deere preview](https://www.nasdaq.com/articles/deere-gears-report-q1-earnings-what-expect-stock)
  can fill a gap. Median lead time was 28.5 calendar days for issuer dates
  and only three for previews, so some previews missed early forecast cutoffs.
- [Call invitations](https://www.prnewswire.com/news-releases/deere-to-announce-second-quarter-2025-financial-results-302443004.html)
  without an explicit release schedule never enter the model. A statement
  that results will appear in the morning leaves the opening-bell cutoff
  unresolved. Unknown sessions allow both possible reaction days.
- We make new evidence available at the start of the next New York day.
  Supplemental timing can narrow a window only once both sources are available
  and agree on the scheduled date. The issuer's original date remains intact.
  The earlier 21-company archive keeps its [existing rules](../asof/README.md).
- Across the 126 new quarters, 73 dates came from issuers and 53 from previews.
  Of these, 125 matched. The February 2023 EOG preview predicted February 24
  on February 23, the actual release date. We retained the error. Under the
  availability rule it first entered the archive on February 24.
- This is a retrospective reconstruction. Surviving pages can favor accurate
  schedules, earlier revisions may be missing, and edits after publication are
  possible. These data cannot establish that a live feed would have achieved
  the same accuracy or coverage.

## Forecast comparison

Numbers are relative reductions in mean squared error of Fisher-transformed
correlations. Higher is better. ETF uses the sector fund and LOO uses the other
five stocks in the sector. The first four columns of estimates compare each
calendar with the active forecasts. The last column directly pairs the most
complete calendar with the original 21-company calendar.

| Target | Original calendar | Add issuer dates | Also allow previews | Add timing updates | Timing updates and dates vs original calendar, 95% interval |
|---|---:|---:|---:|---:|---:|
| One session, ETF | 0.287% | 0.294% | 0.288% | 0.282% | −0.006% [−0.053, 0.036] |
| One session, LOO | 0.301% | 0.294% | 0.300% | 0.298% | −0.003% [−0.068, 0.050] |
| Five sessions, ETF | 3.708% | 3.943% | 4.184% | 4.213% | **0.524% [0.284, 0.925]** |
| Five sessions, LOO | 2.988% | 3.315% | 3.474% | 3.475% | **0.502% [0.260, 0.872]** |

- For the nine newly covered stocks alone, five-session error fell 1.75% for
  ETF and 1.65% for LOO against the original calendar. Each won five of five
  half-years. The full set of flags identified 440 of 450 earnings windows,
  up from 391. False positives fell from 201 to 87. The
  [alignment audit](alignment_ex_post_only.csv) separates notices from the
  complete signal including overnight filings and historical projections.
- Adding previews to issuer dates reduced five-session error by 0.251%
  [0.065, 0.497] for ETF and 0.165% [−0.017, 0.395] for LOO. Waiting seven
  extra days for the new evidence cost about 0.18% and 0.10%. Moving the new
  dates four weeks later cost about 2.61% and 2.58%, measured as the gain
  from using the actual advance schedules over those controls.
- Adding timing updates alone yielded 0.030% [−0.040, 0.112] for ETF and
  0.0005% [−0.045, 0.047] for LOO. The strongest evidence supports collecting
  dates early. Once the main calendar and stock effects were included, the
  existing three lexical features added only 0.002% and 0.007%. Both
  intervals included zero.

The [scores](scores.csv) include all paired comparisons, targets, folds and
subsets. The [sector breakdown](sectors.csv) uses the primary expansion.
The runner replays the same 73,800 saved forecast rows and refits the
residual corrections using earlier mature labels. It verifies the previous
predictions and notice flags before scoring. Intervals use 2,000 paired
resamples of ten-session blocks within the five half-years, keeping all
stocks together. These exploratory intervals are unadjusted for multiple
comparisons. No active model, trading run or reserved holdout was changed.

## Reproduce offline

Start from the [original study caches](../README.md#forecast-rules-and-reproduction)
including the previous predictions. The [input hashes](inputs.json) identify
the source files and derived calendars. Run from the project root.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.earnings_notice_expansion
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_earnings*.py'
~~~

Per-row predictions remain local (`outputs/earnings_calendar/expansion/predictions.parquet`).
Use the two schedule files for forecasting. Files ending in
`_ex_post_only.csv` contain realized outcomes.
