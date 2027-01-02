# 5F. Alpaca historical news overlap

**Use the Fiscal.ai feed for prospective collection and a short coverage pilot.** In May and June 2026, adding this feed to Massive raised the share of stock-days with a visible company name from 44.7% to 79.4%. The archive available to this account was too short for the full v1 comparison. Some apparently new earnings reports described events weeks earlier.

## Availability

We used the existing Alpaca data credentials for read-only historical news requests. No purchase or subscription change was made. The [news API](https://docs.alpaca.markets/us/reference/news-3) accepts multiple symbols, sorts by update time and paginates at 50 articles. The [historical news documentation](https://docs.alpaca.markets/us/docs/historical-news-data) describes provider attribution. A [provider discussion](https://forum.alpaca.markets/t/news-feed-changes/20059) records the transition away from Benzinga. Historical depth can change with the provider and the account.

All 30 symbols returned no results in the [original query windows](windows.csv) for October 2024, April 2025, October 2025, April 2026 and the March 2026 Alpha pilot. An unrestricted ascending request from 2015 through June 2026 returned its first update on **April 29, 2026 at 02:31:18 UTC**. Treat earlier windows as unavailable. A follow-up requested the 30 symbols from April 24 through July 7, allowing a seven-day tail for edits. All 3,611 unique records on 73 pages came from fiscal.ai. The earliest of these was at 04:31:28 UTC on April 29. We removed all creations at or after the last June 30 forecast cutoff before matching.

## What the additional text covers

The comparison uses all 41 New York exchange sessions in May and June, including stock-days with no article. We examine each session's reports from the preceding trading morning at 09:00 inclusive to 09:00 exclusive. Reports with update times at or after the cutoff are excluded. No deferred edit is counted as a new story. We used the complete uncapped Massive archive over this interval and its 72-hour warm-up, applying the [5C](../../routing/README.md) company-matching rule to titles and bounded descriptions from either provider. In these two months the resulting stock-day indicator matches the 5C visible-name indicator exactly.

| Stocks | Stock-days | Massive | Fiscal.ai after filtering | Added | Combined |
|---|---:|---:|---:|---:|---:|
| All 30 | 1,230 | 550 | 855 | 427 | 977 |
| Five thinly covered stocks | 205 | 34 | 132 | 103 | 137 |
| EOG | 41 | 0 | 10 | 10 | 10 |
| GILD | 41 | 4 | 26 | 22 | 26 |
| QCOM | 41 | 18 | 37 | 20 | 38 |
| UNP | 41 | 4 | 20 | 19 | 23 |
| WFC | 41 | 8 | 39 | 32 | 40 |

The largest industry increases were 118 financial stock-days and 107 health care stock-days. Semiconductors added 24. The gains were 212 in May and 215 in June. These are explicit references in text, and the referenced firm may play only a minor role. For instance, the EOG and MRK tags also retrieve foreign issuers. An exploratory exclusion of mentions associated with Eco Atlantic, Europa Oil and the German Merck group removed 32 apparent name links. The adjustment is incomplete and can discard genuine joint references. [By company and industry](coverage.csv) · [Daily indicators](daily.csv)

### Overlap and sensitivity

The shared interval contained 3,100 Fiscal.ai reports and 2,289 unique Massive reports. We flagged potential duplicates within 72 hours by normalized URL, normalized headline, headline token Jaccard of at least 0.80 with at least six unique words in each, or cosine similarity of at least 0.40 on the same hashed unigram and bigram representation used in [5D](../../reference/README.md). The cosine uses the title twice and excerpt once. Each incoming article is compared with earlier eligible Fiscal.ai items and with all eligible Massive items up to that forecast cutoff. Same-second Fiscal.ai ties follow ID order. This retrospective overlap screen measures additions relative to the entire morning's baseline.

We flagged 75 cross-feed matches and 1,078 within-feed matches, including 25 in both groups. Only three cross-feed matches had the same normalized URL or headline. That leaves **1,972 candidate stories** after excluding 1,128. The [nearest Massive sources](publishers.csv) include GlobeNewswire and Benzinga. The [498 linked domains](domains.csv) describe source links, while all summaries came through the same feed. Matching can suppress unrelated template-based articles and miss paraphrases.

| Sensitivity | Additional stock-days |
|---|---:|
| Main screen | 427 |
| Restrict the company mention to the title | 416 |
| Remove linked domains appearing in the Massive comparison archive | 415 |
| Tighten duplicate exclusion by lowering the cosine threshold to 0.25 | 341 |
| Require a shared explicit firm for fuzzy matches, retaining exact exclusions | 437 |
| Keep only stories visible by 08:45 for both sources | 427 |
| Keep only stories visible by 08:00 for both sources | 426 |

The time buffers retain the original session intervals and discard late items. At 08:00 the baseline fell to 540 and the combined count to 966. The 08:45 buffer removed 15 Massive stories without affecting stock-day coverage. Excluding the first six sessions still added 344 stock-days, from 469 to 813 of 1,050. The domain exclusion uses the full comparison archive as a retrospective stress test.

### Are the additions substantive?

We chose up to eight added stock-days per thinly covered stock and one per remaining stock by a deterministic hash of ticker and date. For each, one AI review checked the latest retained article alongside the nearest eligible Massive and earlier Fiscal.ai excerpts. Of [63 examples](review.csv), 24 concerned tangible issuer developments, eight analyst actions on the issuer, 13 routine items, nine intermediary activities, five indirect exposures and four uncertain claims. Six of eight WFC additions concerned client work or the bank's views on other companies. GILD had five tangible developments among eight. Sample sizes differ by issuer and selection favored the thin stocks. Avoid projecting the proportions onto the total archive.

### Is the news timely?

All 3,100 eligible items reported identical creation and update times. **3,056 arrived in the first three minutes of a calendar hour or half-hour according to those timestamps.** This clustering suggests batches. We cannot verify first receipt, missing old versions or how quickly a summary reached customers. The edition returned today may differ from the original. [Clock diagnostics](articles.csv) · [Per-session counts](days.csv)

A separate [earnings timing check](earnings.csv) selected titles with “reports” followed within 50 characters by “financial results” or “earnings”. We removed a separate business development company with a similar name, checked each fiscal period and linked 31 reports across 18 companies to the latest matching prior [issuer release](../../../../earnings_calendar/README.md). The median delay was 2.7 hours, but eight exceeded three days. An Nvidia item from May 13 concerned results released February 25. Four of eight surviving the main deduplication screen were over three days old. Requiring a common firm for fuzzy matches retained 18 reports including seven late ones. Neither rule establishes novelty.

Use an issuer and fiscal-period check against the earnings calendar. Keep analyst actions for the subject firm separate from research the firm publishes about others. Record true first receipt and revisions before testing forecast value. No forecast outcomes, trading operations or 2027 evaluation data entered this pilot.

## Reproduction

Run the [collector](../../../../../scripts/news5_alpaca_fetch.py) only to acquire missing pages, using an existing entitlement. Local response pages and excerpts stay in ignored directories. The offline [comparison](../../../../../scripts/news5_alpaca.py) checks complete pagination, coverage, page hashes and timestamp order before scoring. The [recorded classifications](readings.psv) and [file hashes](audit.json) describe this snapshot. A provider refresh can change it.

~~~powershell
$cpu = ".\.venv-training\Scripts\python.exe"
& $cpu -m scripts.news5_alpaca_fetch --probe
& $cpu -m scripts.news5_alpaca_fetch
& $cpu -m scripts.news5_alpaca
& $cpu -m unittest tests.test_news5_alpaca
~~~
