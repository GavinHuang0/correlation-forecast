# Advance release sessions for all 300 reports

The [follow-up study](../persistence/README.md) tests how long the next-day
effect lasts and separates advance notices from additional filing signals.

**All 30 missing sessions have dated preview evidence.** From January 2024
through June 2026 the calendar (`data/external/earnings_calendar/release_sessions.csv`)
now covers ten releases per stock, with 210 premarket and 90 after-close
reports. The dates and final session classifications matched the observed
reports. The calendar identified earnings windows more precisely, but
adding the last 30 sessions slightly raised error in the model that uses
only calendar features.

## Sources and availability

The 30 additions are third-party expectations. The median preview was
usable for three 09:00 ET forecasts through the scheduled release day.
Each company link below opens its source file with publication dates and
individual URLs. The last two columns count incorrect earnings flags removed
from the [previous 270-session calendar](../completion/README.md).

| Company | Releases | Session | Usable by the first possible five-session forecast | One-session flags removed | Five-session flags removed |
|---|---:|---|---:|---:|---:|
| [Boeing](ba.csv) | 9 | Before open | 4 | 9 | 9 |
| [EOG Resources](eog.csv) | 2 | After close | 0 | 2 | 0 |
| [Marathon Petroleum](mpc.csv) | 10 | Before open | 3 | 10 | 10 |
| [Micron](mu.csv) | 9 | After close | 2 | 9 | 2 |
| **Total** | **30** | | **9** | **30** | **21** |

A date without a session allows two possible reaction days. A premarket
preview removes a false flag on the trading day after the report. An
after-close preview removes the window ending on the report day. A five-day
forecast for that window starts four trading days earlier. Nine after-close
previews arrived too late to change that forecast. The
[per-report audit](updates_ex_post_only.csv) shows the eligible date, preview,
first usable cutoff and affected windows. The [300-report audit](all_stocks_ex_post_only.csv)
pairs final schedules with realized releases. Both audits contain outcomes.

Use the **551-row versioned calendar** for forecasts. It preserves all 521
earlier records. Filter to entries available strictly before 09:00 ET and
select the latest per stock and release calendar quarter. Preserve file order
for ties. A new preview enters at midnight New York time on the following
day, or when its matching date becomes available, whichever is later.
For example, [Boeing's February 29 preview](https://stansberryresearch.com/stansberry-digest/sipping-the-market-soup)
anticipated April 24, 2024 before open. We held that timing until the
original calendar's April 4 cutoff to isolate changes in release sessions.

- Examples include [Barchart's Boeing preview](https://www.barchart.com/story/news/30499801/what-is-the-options-market-expecting-from-boeing-stock-after-earnings)
  and [the September 2025 Micron preview](https://uk.investing.com/news/analyst-ratings/deutsche-bank-raises-micron-technology-stock-price-target-to-175-on-dram-supply-tightness-93CH-4262748).
  For Micron in June 2026 [Wall Street Horizon](https://www.wallstreethorizon.com/blog/AI-Stocks-Enter-a-Crucial-Month-as-Major-Tech-Events-Crowd-the-Calendar)
  gives the session and the syndicated copy identifies June 4 as the publication date.
  Some article text was verified through dated search excerpts where direct rendering was unavailable.
- Five entries use public News.Invest&Finance calendar posts. We checked
  their original UTC publication times and converted Moscow times to New York.
  The [April 29, 2024 post](https://t.me/Jkinvest_news/117136) placed EOG
  at 23:15 Moscow time on May 2. The [February 23, 2026 post](https://t.me/Jkinvest_news/183529)
  gave 00:15 on February 25 in Moscow. Both correspond to 16:15 on the
  respective US release dates. We use these as session forecasts only.
  A [February 17 calendar snapshot](https://github.com/nathan8823/earnings-transcripts/blob/df0b3bfdb3160f7d75adf48dc8632f268e4359a6/calendar/EARNINGS_CALENDAR.md#L76)
  also labels EOG after close. Its [generator](https://github.com/nathan8823/earnings-transcripts/blob/df0b3bfdb3160f7d75adf48dc8632f268e4359a6/scripts/update_earnings_calendar.py)
  splits the day at noon, so we excluded that snapshot from the signal.
- Dated previews do not establish the first publication minute of the
  eventual results. Conference-call times never stand in for release times.
  This is a retrospective collection of surviving pages. Historical revisions,
  edits and missing previews could affect live performance. The earlier
  release history outside these ten quarters has unchanged coverage.

## Forecast results

Figures show relative reductions in mean squared error of Fisher-transformed
correlations. Positive means lower error. The first two comparisons use
the active models as the baseline. The last comparison pairs the two
calendar versions directly over the same stock-days.

| Target | Prior vs active | With timing vs active | Timing vs prior, 95% interval | Half-years won vs prior |
|---|---:|---:|---:|---:|
| One session, sector ETF | 0.315% | 0.275% | −0.040% [−0.105, 0.009] | 1/5 |
| One session, sector peers | 0.350% | 0.309% | −0.041% [−0.120, 0.010] | 1/5 |
| Five sessions, sector ETF | 4.456% | 4.424% | −0.033% [−0.111, 0.021] | 1/5 |
| Five sessions, sector peers | 3.654% | 3.603% | −0.053% [−0.122, −0.010] | 0/5 |

The [alignment audit](alignment_ex_post_only.csv) shows 300 correct and zero
extra one-session flags from the notices alone. Across all calendar signals,
including filings and historical projections, one-session false positives
fell from 90 to 60. Five-session false positives fell from 198 to 177 at
unchanged recall of 1,482 out of 1,494 windows. Excluding the five public
calendar posts also produced a small increase in five-session error against
the previous calendar, 0.028% for ETF and 0.043% for peers.

### Why better event detection did not guarantee a better forecast

The [changed forecasts](changed_windows_ex_post_only.csv) show two different
effects. Correcting after-close timing lowered error in the affected windows.
For the 19 premarket cases the previous calendar also flagged the next trading
day. Removing those flags led the calendar-only model to overpredict
correlation on that day. These 19 reports all came from Boeing and Marathon
Petroleum. The sample cannot separate a company-specific effect from a general
earnings effect.

Two checks help interpret the result.

1. **Stock effects.** With company-specific intercepts, the additional
   timing reduced five-session error by 0.027% for ETF and 0.018% for
   peers. Both intervals included zero. The full calendar with stock
   effects reduced error by 5.23% and 6.37% against the active models.
   The three existing text features added 0.006% and 0.008% over those
   controls, with both intervals spanning zero.
2. **Next-day effect.** After seeing the errors we fitted a separate indicator
   for an earnings reaction flagged by a notice or overnight filing at the
   previous session's cutoff. Against the completed calendar this reduced
   one-session error by 0.100% [0.039, 0.198] for ETF and 0.125%
   [0.055, 0.238] for peers. Five-session gains were 0.056% [0.032, 0.099]
   and −0.006% [−0.029, 0.015]. This is exploratory. Test the next-day
   indicator on fresh dates before changing the active models.

## Reproduction and controls

The [runner](../../../scripts/earnings_session_completion.py) replays the
[existing rules](../asof/README.md) on 73,800 prediction rows, verifies prior
predictions and flags, and estimates residual corrections using only mature
earlier labels. It uses five half-year folds and 2,000 paired bootstrap draws
of ten-session blocks within folds, keeping all stocks on each date together.
Intervals are pointwise and unadjusted for repeated comparisons.

In the [scores](scores.csv), `prior` is the 300-date calendar before these
updates. `timed` adds them. `articles` excludes the five Telegram calendar
posts. `delay` postpones the new updates by seven days and `reversed` swaps
their sessions as a negative control. `history` fills unknown sessions in
the prior calendar only if the four most recent releases at least 60 days
old at the notice cutoff had identical sessions. Inferred values stay out
of the archive. Suffixes `_stock`, `_joint` and `_lag` indicate company-specific
intercepts, intercepts plus text, and the previous-session indicator.
See also [sector scores](sectors.csv), [input hashes](inputs.json) and
local predictions (`outputs/earnings_calendar/sessions/predictions.parquet`).

Run offline with the [previous calendar and forecast caches](../completion/README.md#timing-validation-and-reproduction).

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.earnings_session_completion
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_earnings*.py'
~~~
