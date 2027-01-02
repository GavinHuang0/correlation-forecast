# Earnings calendars for the 30-stock correlation forecasts

**Latest results.** The [five-session peer study](peer_bias/README.md) traces
the apparent underprediction to offsetting errors around reports and changes
in market and sector conditions. Refit inputs and regular-session lags helped
most. The first forecast after earnings still benefited from a correction.

The [post-earnings study](persistence/README.md) tests
11 windows from one to 30 sessions. The strongest evidence favors the first
two sessions after earnings for one-session forecasts and the first forecast
after earnings for five-session ETF forecasts.

The [release-session study](sessions/README.md) found advance
evidence for all 300 dates and sessions in January 2024 through June 2026.
It tests the final 30 timing updates against the [300-date calendar](completion/README.md).
See the [279-date calendar](expansion/README.md) for the earlier expansion.
The original 21-company schedule study is preserved below.

**Use dated issuer notices to replace projected dates in the five-session model.**
Test this as a challenger on fresh dates. The most useful improvement was learning
which five-session windows contain earnings. Exact minutes mattered less once the
forecast had the issuer's date and release session. Keep the current one-session
models for now.

## What improved

Percentage reductions in mean squared error of Fisher-transformed correlations
relative to the [active models](../../models/active/registry.json). Each row uses
the same stock-days across comparisons. A positive number means lower error.
ETF measures the stock against its sector fund. LOO uses the other five stocks
in the sector. The updated calendar uses advance notices, overnight filings
and fallback projections. It needs no text features.

| Horizon and benchmark | Original 20-stock history | 30-stock history | Updated calendar | 95% interval for updated | Half-years won | Updated plus stock effects | Plus news text too |
|---|---:|---:|---:|---:|---:|---:|---:|
| One session, ETF | 0.02% | 0.10% | 0.29% | 0.04 to 0.64% | 4/5 | 0.15% | 0.18% |
| One session, LOO | −0.003% | 0.12% | 0.30% | −0.01 to 0.76% | 4/5 | 0.58% | 0.59% |
| Five sessions, ETF | 1.06% | 1.99% | **3.71%** | **2.00 to 5.85%** | 5/5 | 4.44% | 4.44% |
| Five sessions, LOO | 0.57% | 1.53% | **2.99%** | **1.17 to 5.23%** | 5/5 | 5.67% | 5.68% |

The [projection study](forecasts/README.md) and [full comparison table](asof/scores.csv)
give raw-correlation RMSE, Fisher-z RMSE, each half-year and matched comparisons.
The test ran on saved forecasts from 2024 H1 through 2026 H1, with 625
one-session and 605 five-session dates, or 73,800 stock-target rows. Fitting uses
only earlier out-of-sample errors with mature labels. The paired 95% intervals use
2,000 draws of ten-session blocks within each half-year, sampling all stocks
together. This is exploratory research on previously inspected data. Intervals
are pointwise and do not correct for the number of comparisons.

### Why it helped

The active models [overpredicted coupling](asof/alignment_ex_post_only.csv)
when an earnings reaction fell in the next five sessions. Average forecast
minus realized Fisher z was +0.177 for ETF and +0.168 for LOO on those rows.
The updated calendar reduced those biases to +0.014 and +0.011. Outside the
event windows, RMSE rose slightly on both targets. This tradeoff deserves
monitoring on future data.

- **Window identification.** The two broad historical projections together
  had 52.8% precision and 87.6% recall on the five-session ETF sample.
  The updated flags reached 80.2% and 94.2%, identifying 1,407 of 1,494
  earnings windows. These measures use realized timing only for evaluation.
- **Incremental value.** Against 30-stock historical projections, updating
  dates cut five-session MSE another 1.75% [0.90, 2.99] for ETF and 1.48%
  [0.58, 2.64] for LOO. Both comparisons won all five half-years. Updating
  the guesses beat simply adding the notice and filing flags by 0.67% and
  0.51%. Extending the initial notice collection improved results by another
  0.71% and 0.59% against the smaller notice set.
- **Which timing matters.** Repeating the previous report's session failed
  to improve the historical projection. By contrast, using the session
  actually stated in advance notices improved five-session MSE by 0.38%
  [0.19, 0.68] and 0.45% [0.21, 0.80] over treating all notices as date only.
  Keeping a 60-minute filing buffer still beat historical projections by
  1.65% and 1.42%. Using only prior-evening filings gave 1.64% and 1.36%.
- **Concentration.** Excluding Financials, the updated calendar gained 3.51%
  and 2.92% against the active forecasts. Excluding Energy it gained 4.11%
  and 2.84%. Adding stock effects and text raised LOO's full-sample result
  to 5.68%, but only 2.85% remained outside Energy. See the
  [sector breakdown](asof/sectors.csv).
- **What text adds.** After calendar and stock effects, the three existing
  text features added just 0.008% [−0.026, 0.044] and 0.016% [−0.018, 0.052].
  A new extractor would need to demonstrate information beyond those controls.
- **Retrospective benchmark.** Giving the model perfect foreknowledge of each
  reaction session yielded 4.88% and 3.96% against the active five-session
  forecasts. This [diagnostic](forecasts/oracle_ex_post_only.csv) cannot be
  used in a live forecast.

## What the free sources establish

**Dates and release sessions.** The local event calendar (`data/external/earnings_calendar/events.csv`)
covers 42 quarterly results per stock from January 2016 through June 2026.
The [stock audit](coverage.csv) counts 881 premarket and 379 after-close reports.
The original 20 raw [Alpha Vantage EARNINGS](https://www.alphavantage.co/documentation/#earnings)
files retained reportTime even though the prior CSV omitted it. The other ten
were fetched with the existing free key into a separate cache. We retained
raw fields and [reviewed seven date and nine session changes](reviewed.csv).
For example, EOG's [November 7 release](https://www.prnewswire.com/news-releases/eog-resources-reports-third-quarter-2024-results-and-raises-regular-dividend-7-302299232.html)
was published at 16:15 ET, so November 8 was the reaction session.

**Independent checks.** The [Quant500 archive](https://quant500.com/data)
provided SEC item 2.02 filings on 1,248 of 1,260 release dates. We matched
the earliest same-day acceptance in New York time. Of these, 1,232 were in
the same release session and 16 were accepted during the trading day. The
[12 remaining reports](unmatched.csv) have five issuer wires and seven
advance notices as supporting evidence. A dated notice establishes a plan.
A filing establishes an acceptance time. Neither establishes the earliest
publication minute. A same-day filing could also concern a different disclosure.
Confidence is therefore uneven across the history.

**Publication times.** The [clock audit](clocks.csv) covers **479 of 1,260**
reports with a dated publication minute, including **298 of 300** reports
in the main evaluation period, across all 30 stocks. The two recent gaps
are GS on 2024-01-16 and C on 2024-07-12. In the test period there were 20
issuer-site times, 70 original wire times and 208 timestamps on syndicated
copies of issuer releases. The latter can lag the original. These are
minutes by which a release was published at that source. Earliest public
dissemination remains unverified. We left unknown minutes blank.

The [wire records](wire_minutes.csv), [newsroom sample](flashes/README.md),
[additional published releases](publication_minutes.csv) and [local news audit](notices/README.md)
link back to source material. Examples include [Merck](https://www.merck.com/news/merck-announces-first-quarter-2025-financial-results/),
[NVIDIA](https://www.globenewswire.com/news-release/2026/05/20/3298888/0/en/nvidia-announces-financial-results-for-first-quarter-fiscal-2027.html)
and [Citi's release on Nasdaq](https://www.nasdaq.com/press-release/citigroup-reports-third-quarter-2025-results-2025-10-14).
In 40 of the 298 recent pairs the filing preceded the publication minute.
In 37 it arrived at least 30 minutes later. All 298 publications preceded
09:00 ET on the reaction day. Some historical Merck clocks may reflect
a daylight saving issue. Publication times and filing times are separate
columns throughout.

**Advance knowledge.** The local combined notice archive (`data/external/earnings_calendar/all_notices.csv`)
contains 351 observations for 311 issuer-quarters across 21 companies,
including duplicate sources and revisions. It combines the
[initial IR collection](ir/README.md), [news notices](notices/README.md),
[Intel and AbbVie](additional_notices.csv), [ExxonMobil](flashes/schedules.csv)
and [five further issuers](ir/extension.csv). The latest located notices
matched 310 of 311 dates. The January 2023 WFC miss was retained. During
the main evaluation 189 of 300 dates had notices and 161 specified a
release session. All 189 latest dates agreed with the observed date.
This is [retrospective coverage](asof/notice_coverage_ex_post_only.csv).
Selection of surviving web pages can favor accurate notices. The public
archive cannot prove historical feed completeness or rule out later edits.

## Forecast rules and reproduction

Read the [as-of specification](asof/README.md) for timing, controls and model
names. Every publication or notice has its own source. Conference calls
never stand in for releases. Historical files and per-row predictions remain
local. The [input fingerprints](inputs.json) identify the data used.

Run from the project root with the existing caches. The first three commands
rebuild auxiliary source checks offline. Keep the original 20-company CSV
unchanged for the legacy comparison.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.earnings_notice_audit
.\.venv-training\Scripts\python.exe -m scripts.earnings_ir
.\.venv-training\Scripts\python.exe -m scripts.earnings_flashes audit
.\.venv-training\Scripts\python.exe -m scripts.build_earnings_calendar
.\.venv-training\Scripts\python.exe -m scripts.earnings_calendar_experiment
.\.venv-training\Scripts\python.exe -m scripts.earnings_asof
.\.venv-training\Scripts\python.exe -m scripts.earnings_publication_replay
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_earnings*.py'
~~~

For a missing supplement, the fetch command below uses the existing free
Alpha Vantage credentials. The public [SEC-derived CSV](https://quant500.com/api/descarga/anuncios.csv)
belongs at data/external/earnings_calendar/edgar/quant500.csv. Both sources
can change. Reconcile any changed keys before comparing new results.

~~~powershell
.\.venv-training\Scripts\python.exe scripts/fetch_alpha_vantage_earnings.py --symbols PFE,ABBV,AMGN,GILD,CAT,DE,UNP,BA,UPS,LMT --output-dir data/external/earnings_calendar/alpha_supplement --max-new-symbols 10 --retries 0
~~~

No trading experiments were restarted. The active model registry and
reserved holdout were left alone. Preserve future issuer notices and
revisions at first receipt, including a source hash and UTC receipt clock,
before deciding whether to promote the challenger.
