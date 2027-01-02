# Earnings release evidence

The [issuer minutes](issuer_minutes.csv) contain 72 source-linked publication
times in New York time through June 30, 2026. These are actual result releases
and must enter a historical information set only after publication.

- **Merck** covers all 42 reports since 2016 using timestamps displayed on
  [issuer newsroom pages](https://www.merck.com/news/merck-announces-first-quarter-2025-financial-results/).
  Some 2016–2019 releases display 05:45 ET in daylight months. We preserve the
  displayed minute because a historical timezone conversion issue is possible.
- **ExxonMobil** covers 21 reports from 2021 through June 2026. We converted
  the [financial archive](https://investor.exxonmobil.com/company-information/press-releases?category=financial&page=3)
  from Central to Eastern time, skipping the April 2022 correction. The
  April 26, 2024 entry is 06:30 ET, contradicting the raw post-market tag.
- Nine additional result minutes come directly from the relevant issuer
  releases on PR Newswire and GlobeNewswire. Each row links to its source.
  A press release can follow the corresponding SEC filing. These times
  establish publication by that minute without proving earliest disclosure.

The separate [schedule](schedules.csv) records 14 advance XOM notices
covering 2023 through June 2026. Each issuer notice specifies the release date
and 05:30 Central availability, as in the [first-quarter 2024 notice](https://investor.exxonmobil.com/company-information/press-releases/detail/1160/exxonmobil-to-release-first-quarter-2024-financial-results).
Use these records from the day **after** the notice date because this table
omits time of day. The [Merck conference-call notices](https://www.merck.com/news/merck-to-hold-second-quarter-2025-sales-and-earnings-conference-call-july-29/)
we inspected did not explicitly schedule publication, so we excluded them.

## Historical headline probe

The [Alpaca endpoint](https://docs.alpaca.markets/us/reference/news-3) returned
no articles for an unfiltered interval from January 1, 2016 through April 29,
2026 at 00:00 UTC. This excludes 1,243 report windows on this account.
For the remaining 17 reports the runner queried 04:00–19:59:59 ET regardless
of the expected session. It found 38 fiscal.ai items over nine dates and
retained 14 distinct [report matches](coverage.json). The filter checks the
single ticker, issuer in the headline, realized-results wording, date and
link. It rejects previews and forecasts even when the generated headline
announces results. It retains the earliest qualifying article per report
using the later of creation and update times.

Feed timestamps can substantially lag the actual release. The fiscal.ai
newsflash for NVIDIA on May 20, 2026 arrived at 17:30:33 ET, while the
[wire release](https://www.globenewswire.com/news-release/2026/05/20/3298888/0/en/nvidia-announces-financial-results-for-first-quarter-fiscal-2027.html)
was posted at 16:20 ET. We keep these records separate. Headline availability
is a retrospective feed observation with no historical version guarantee.

## Reproduction

The source CSVs are manually checked research inputs. Run the following
from the project root to validate the cached feed and rebuild confirmed.csv
and newsflashes.csv under data/external/earnings_calendar/flashes.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.earnings_flashes audit
.\.venv-training\Scripts\python.exe -m unittest tests.test_earnings_flashes -v
~~~

The optional fetch mode uses the existing Alpaca credentials, checks the
empty historical interval and caches missing headline metadata. If the
provider has extended the archive, re-evaluate the coverage boundary before
repeating the historical comparison.
