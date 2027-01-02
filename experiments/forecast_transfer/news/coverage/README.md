# 5A. News coverage, attribution and source quality

**Only 36.2% of the frozen one-session stock-days have a company mention in the text sent to the extractor.** The coverage of any selected story is 98.6% because the router also passes along other companies' stories and broader developments. The largest immediate opportunity is to retain company-level evidence in common stories. Extending the existing description limit or removing the article cap recovers very few additional stock-days.

[Forecast alignment](alignment.csv) · [Company and industry breakdown](groups.csv) · [Publication periods](periods.csv) · [Source mix](publishers.csv) · [Monthly detail](monthly.csv) · [Raw history](archive.csv) · [Input checks](audit.json)

## What each forecast sees

We checked every row of the four [frozen v1 forecasts](../../selection/README.md) against the complete stock-date assignment scope. ETF and LOO share the same news coverage within a horizon. Each stock-date counts once per task. Five-session starts exclude windows crossing the half-year boundary. Coverage refers only to what was available before the start of that forecast. All dates in the table are from July 2024 through June 2026.

| Presence on at least one story | One session, 15,030 stock-days | Five sessions, 14,550 stock-days |
|---|---:|---:|
| Selected assignment of any role | 14,826 (98.64%) | 14,352 (98.64%) |
| Direct link from provider tags or full supplied text | 7,936 (52.80%) | 7,707 (52.97%) |
| Explicit company in selected headline | 3,388 (22.54%) | 3,304 (22.71%) |
| Explicit company in selected headline plus excerpt | 5,443 (36.21%) | 5,285 (36.32%) |
| Explicit company with target-only routing | 3,842 (25.56%) | 3,736 (25.68%) |
| Explicit company with complete supplied description | 5,448 (36.25%) | 5,290 (36.36%) |
| Explicit company with uncapped candidate selection | 5,443 (36.21%) | 5,285 (36.32%) |
| Explicit company after moving input deadline to 08:30 | 5,427 (36.11%) | 5,271 (36.23%) |

The existing static rules match an alias, a cashtag or an uppercase ticker with at least three characters. This is a proxy for visible evidence. Ambiguous tickers, unnamed subsidiaries and aliases outside the dictionary can create errors in either direction. The complete supplied description is the provider field and excludes the rest of the underlying article.

* On the one-session panel, **1,601 stock-days** have a visible company mention exclusively in stories routed as common. These comprise 29.4% of dates with any visible mention at the stock level. Keep separate fields for company, industry and market involvement so a common assignment can retain direct evidence.
* Of 12,091 target-only assignments, 4,880 (40.36%) have no direct match in the model text. Only 15 of those 4,880 regain a name in the unbounded description. Across all 24,908 direct assignments, 11,817 lack a textual match even in the full description. The tags may reflect the rest of the story. An evidence field should distinguish explicit mention, plausible indirect exposure and tag alone.
* The router admits 19,219 of 19,510 Massive IDs for the one-session panel. The top-16 pools for stock-direct, industry-common and market-common stories together retain 17,647 unique IDs. The cap reduces the number of assignments but removed no stock-day's last explicit company match. There are 1,076 clipped descriptions and no missing descriptions among the retained IDs. Only five new stock-days would become visible from removing clipping.
* Protected earnings dates have more explicit coverage. Outside those windows, the corresponding figures are **4,794/13,461 (35.61%)** at one session and **4,169/11,747 (35.49%)** at five sessions. Keep zero-mention dates in evaluations.
* Semiconductors have visible evidence on 68.4% of their stock-days, Financials 34.9%, Health Care 32.6%, Industrials 24.2% and Energy 21.0%. NVDA has 497 of 501 mornings with a mention and accounts for 4,417 target-only assignments. EOG has only 14 mornings and goes up to 124 consecutive sessions without one. Report both article-weighted and company-balanced quality.

## Changes in publication coverage

The [raw archive](archive.csv) has just 117 eligible Massive IDs in 2016–2020 combined despite completed query pagination. In 2021, at least one article is available on 207 of 252 forecast mornings. In 2022–June 2026 every session has at least one across the universe. Missing early reports should not be interpreted as historical market silence.

Across the November 2022–June 2026 semantic corpus, 57,181 unique IDs were eligible at a cutoff, 55,197 were routed, and 50,488 were selected. The [previous audit](../../../forecast_review/news/README.md) found a large mid-2024 break. The raw provider mix helps locate it.

| Half | Raw IDs | Selected per session | Explicit stock-day evidence | Median original description length |
|---|---:|---:|---:|---:|
| 2024 H1 | 12,078 | 79.45 | 62.47% | 128 characters |
| 2024 H2 | 4,526 | 32.94 | 36.15% | 274 characters |
| 2025 H1 | 3,697 | 28.41 | 33.03% | 276 characters |
| 2025 H2 | 4,945 | 34.25 | 30.70% | 236 characters |
| 2026 H1 | 6,342 | 45.37 | 45.18% | 447 characters |

From 2024 H1 to H2, raw Zacks IDs fell from 5,279 to 199, MarketWatch from 649 to 9 and Seeking Alpha from 652 to 17. These three declines account for 84% of the net fall. GlobeNewswire increased from 113 to 577. The Motley Fool supplied 55.9% of selected IDs on the frozen one-session dates. Use source controls and a source exclusion check before attributing a change in news scores to economic news. Archive coverage alone cannot explain the cause of the publisher shifts.

## Publication clocks and duplication

* The 30 stock queries and six benchmark queries contain 129,156 rows in 146 checked pages. These correspond to 90,290 distinct Massive IDs over the entire cache, including material past the study end. Only 89,498 map to eligible dates by June 30, 2026. Inside the one-session panel, 27,269 query copies collapse to 19,510 IDs. Of those, 759 came solely from benchmark queries.
* The semantic date is the first official exchange session at **09:00 New York time strictly after publication**. Of the 17,647 retained IDs in the one-session panel, 133 were published exactly at a session cutoff and went to the next one. A legacy inclusive cutoff would disagree. All publication checks passed. There are no first-seen or historical revision records to establish live availability. Median article age is 16.75 hours. Of these IDs, 495 are at most 30 minutes old. Using the same articles and moving their eligibility deadline to 08:30 rolls late articles to the next session, losing 84 and adding 68 visible stock-days. This sensitivity holds the selection fixed. A real earlier collection process would also need to rerank the pools.
* A normalized headline exactly matches a previous selected headline within 72 hours for 52 IDs. Including near matches increases the count to 130 (0.74%). The corresponding model-text figures are six and 35 (0.20%). No selected v1 ID reused a canonical URL from an earlier selected ID. We strip punctuation, case and HTML escapes and compare sets of unique words. Exact matches count regardless of length. Nonexact pairs require Jaccard similarity of at least 0.80 and at least six terms for each headline or 20 for each excerpt. Only earlier or tied publication times qualify, ties are ordered by ID and each later item is counted once. This lexical screen can miss paraphrases or group recurring templates. Several independent stories about the same event can have very different wording.

## How much could Alpha Vantage add?

[2024 pilot inventory](alpha_pilot.csv) · [Cross-provider overlap](overlap.csv) · [Matched ticker queries](cross_query.csv)

The cache can support two narrow comparisons. Six of the 11 standalone 2024 files hit the 1,000-item ceiling, including NVDA. We excluded those and topic files from the paired ticker analysis. The remaining four ticker files cover AMD, AVGO, INTC and MU. The separate March 1–7, 2026 collection has 22 completed ticker queries of 24 requested. UNP and BA are absent. We removed the incomplete JPM parent response and validated that its two replacement slices tile the week. There are 23 accepted responses and 5,723 query rows.

For each comparison we used raw rows returned in the same ticker's query by each provider. These counts differ from the semantic pipeline, which pools evidence across all queries. We included only full publication windows contained within the intended UTC query dates, assigning a midnight UTC timestamp conservatively to the next UTC midnight. The definition of a mention here uses title plus the first 512 characters of the supplied summary or description. The January 2024 interval assumes the scope in the pilot filename. The absence of a result ceiling does not certify pilot completeness.

| Ticker query sample | Stock-days | Massive direct | Alpha direct | New days from Alpha | New days excluding Alpha's largest source |
|---|---:|---:|---:|---:|---:|
| Four stocks, Jan 3–Dec 31, 2024 | 1,004 | 749 | 366 | 63 | 61 |
| 22 stocks, Mar 3–6, 2026 | 88 | 39 | 88 | 49 | 49 |

The recent figures are striking but span **only four forecast dates**. All 88 Alpha stock-days also have title-only matches. MarketBeat accounts for 1,680 of 4,120 distinct Alpha URLs in the March sample. Dropping it leaves all 88 covered. A within-provider lexical check flags 247 repeated or similar Alpha headlines within 72 hours. Only 17 of the 4,120 Alpha URLs match any of 178 Massive IDs by canonical URL, exact normalized title or the 72-hour near-headline rule. The equivalent 2024 figures are 38 of 1,062 Alpha URLs against 3,463 Massive IDs. Midnight UTC affects 240 of those earlier Alpha URLs, compared with one in March.

For the next collection, sample multiple complete weeks across both strong and weak coverage periods and retain source, first-seen timestamp and version. Confirm that the added stories contain current substantive events before funding a full backfill. The observed overlap does not measure the number of independent events.

## Reproduce

The [audit](../../../../scripts/news5_coverage.py) reads the existing caches, the two Massive collector manifests, the 2026 Alpha manifest, the semantic scope and the frozen forecast identifiers. It verifies raw page hashes, article IDs, names, publication times, duplicate copies, scope counts, model text links and the four frozen date grids. The [manifest](audit.json) hashes the aggregate tables, input manifests and local row-level checks. Prior assignments and selected observations stay unchanged. No external calls or forecast fitting enter this audit.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.news5_coverage
.\.venv-training\Scripts\python.exe -m unittest tests.test_news5_coverage
~~~
