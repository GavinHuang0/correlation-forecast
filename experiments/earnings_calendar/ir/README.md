# Dated issuer notices for upcoming earnings

The [reviewed schedule](schedule.csv) contains **220 scheduled release
records** from 141 dated notices. They cover 195 distinct release quarters
across 13 companies, including all six Financials. The earliest scheduled
release is in April 2018. Coverage before November 2022 is sparse. No
subscription or API key was used.

## Using this schedule

The local file `data/external/earnings_calendar/ir/notices.csv` adds the
source link, acquisition method, source HTML hash where retained, calendar
quarter and a conservative availability timestamp.

1. Restrict to rows with `available_at_utc` before the forecast. That
   timestamp is midnight New York time immediately after the notice date.
   It deliberately excludes same-day use, even for morning notices.
2. Keep the latest available notice per `ticker` and
   `release_calendar_quarter`. This key means the calendar quarter of
   the expected release. It works for this reviewed sample. Future dates
   crossing a quarter boundary would need a separate fiscal-period key.
3. Match `scheduled_date` to the forecast horizon after resolving revisions.
   BMO means before the opening bell, AMC after the closing bell. For an
   AMC release the earliest affected regular session is the following
   session. Keep unknown timing separate. The optional `release_time_et`
   is the issuer's approximate plan. The `call_time_et` field records a
   separate investor event. Neither records actual dissemination.

The sample retains four date changes and 15 release-time changes. For
example, [Citi's first notice](https://www.citigroup.com/global/news/press-release/2024/citi-2025-earnings-calls)
scheduled January 13, 2026. A [later update](https://www.citigroup.com/global/news/press-release/2025/print/citi-third-fourth-quarter-2025-and-2026-earnings-calls)
moved it to January 14. [JPMorgan's annual schedule](https://www.jpmorganchase.com/ir/news/2023/jpmorgan-chase-announces-conference-calls-to-review-first-quarter-second-quarter-third-quarter-and-fourth-quarter-2024-earnings)
anticipated results around 06:45 ET for July 12, 2024. Its
[quarterly notice](https://www.jpmorganchase.com/ir/news/2024/jpmc-to-host-second-quarter-2024-earnings-call)
specified about 07:00 ET. Both gave 08:30 ET for the call.

## Coverage and limits

From November 2022 through June 2026 there are 150 distinct release
quarters. Of these, 122 specify a release session and 97 include an
approximate release clock after selecting the most recent notice.

| Sector | Covered release quarters in that window |
|---|---|
| Energy | COP 4 |
| Financials | BAC 14, C 10, GS 14, JPM 14, MS 9, WFC 14 |
| Health Care | GILD 11 |
| Industrials | BA 13, CAT 9 |
| Semiconductors | AMD 10, MU 14, NVDA 14 |

A separate diagnostic matched the latest scheduled date to the reported
date in the local `events.csv` by company and calendar quarter. It agreed
in 149 of 150 recent cases. The [Wells Fargo notice](https://newsroom.wf.com/news-releases/news-details/2021/Wells-Fargo-Announces-2022-Earnings-Release-Date-Information/default.aspx)
specified January 18, 2023. Results occurred on January 13. The schedule
retains that miss. All 122 explicit recent session classifications
agreed with the event file. Actual results never enter schedule extraction.

Issuer pages were retrieved retrospectively. Publication dates do not
guarantee that the page text has remained unchanged or that every revision
was recovered. The prior and updated notices here are a partial history.
The June 2026 endpoint applies to scheduled releases. Missing notices
give no evidence for or against an upcoming release. Source discovery and
coverage vary sharply across issuers.

Merck and EOG conference-call notices did not reliably establish release
dates and were excluded. Pfizer and SLB returned HTTP 403, so collection
stopped on each site. Intel's TLS certificate could not be verified.
Bank of America's pages required JavaScript. Four dated issuer notices
were reviewed via their publicly indexed text. Their facts and those from
four ConocoPhillips advisories are in [reviewed.csv](reviewed.csv). These
eight sources have no local HTML hash.

## Reproduction

The [downloader](../../../scripts/earnings_ir_download.py) uses the
[133 direct official links](urls.json), caches each page under its
issuer and spaces requests by at least one second per issuer. It stops
an issuer on HTTP 401, 403 or 429. The [extractor](../../../scripts/earnings_ir.py)
checks the cached bytes and parsed facts against the reviewed schedule.
Local HTML and response metadata stay out of Git.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.earnings_ir_download
.\.venv-training\Scripts\python.exe -m scripts.earnings_ir
.\.venv-training\Scripts\python.exe -m unittest tests.test_earnings_ir -v
~~~

The first command needs public network access. The last two ran against
the cached inputs and reproduced the local schedule. All four tests passed.
