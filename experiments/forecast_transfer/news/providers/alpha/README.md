# 5F. Alpha Vantage as a second source

**Keep the cached Alpha Vantage news for diagnosis. Defer any paid backfill.** The standard project key returned a premium entitlement message on the first historical query. In a review of 99 sampled stories from stock-days with an extra company mention, only 17 reported a plausible additional company development. This comparison measures the availability of evidence. No forecast was fitted.

## Access and sample

The [current documentation](https://www.alphavantage.co/documentation/#news-sentiment) marks NEWS_SENTIMENT as premium. The general [free API allowance](https://www.alphavantage.co/support/) applies to covered datasets. This differs from the earlier [2026 access audit](../../../../../docs/news_provider_source_matrix.md). Our [one direct check](access.json) on January 2, 2027 reached the service with the existing redacting collector and returned no articles. We stopped there and made no purchase.

The planned pilot selected the lowest coverage company per industry in [5A](../../coverage/groups.csv), EOG, UNP, GILD, WFC and QCOM, for the first ten sessions of October 2024, April 2025, October 2025 and April 2026. Those **200 requested stock-days are missing** from the new collection. They do not count as no-news days. The historical cache supports different, much narrower comparisons.

| Cached sample within v1 dates | Matched stock-days | 5C named | Alpha named after deduplication | Added to 5C | Union |
|---|---:|---:|---:|---:|---:|
| July–December 2024, four semiconductor stocks | 512 | 343 | 193 | 50 | 393 |
| March 3–6, 2026, 22 stocks | 88 | 39 | 88 | 49 | 88 |
| EOG and WFC within March | 8 | 1 | 8 | 7 | 8 |

The 2024 sample uses the archived AMD, AVGO, INTC and MU ticker files. The filenames imply full-year coverage, which is unverified. The 1,000-item NVDA response and topic searches are excluded. The March sample contains 23 accepted responses from March 1–7 for 22 completed names. Two requests replace the saturated JPM parent, and we require contiguous time slices. UNP and BA lacked complete queries. EOG and WFC are the only two of the five planned stocks covered by this cache.

[By company](coverage.csv) · [Daily panel](panel.csv) · [Source and duplicate accounting](sources.csv)

### Timeliness and independence

We use all eligible ticker queries together within each window. This 5F comparison pairs Alpha with all visibly named stocks from the [5C assignments](../../routing/README.md). The [5A comparison](../../coverage/cross_query.csv) was by individual ticker query and included more 2024 dates. No stock needs to appear in a story for its stock-day to enter the denominator.

1. Use the article title and up to 512 characters of the provider summary. Require an explicit ticker or alias under the existing rules. Assign the publication to the first exchange session with a strictly later 09:00 New York deadline. Interpret Alpha timestamps as UTC, deferring midnight UTC records one day to allow for uncertain precision. All March forecast windows fit inside the cache. Earlier comparison history for March is left-truncated on March 1.
2. Collapse identical canonical URLs and reject conflicting copies. Flag repeated or near-identical Alpha headlines over the prior 72 hours. Compare each Alpha candidate with the entire Massive archive before its forecast cutoff. Exclude matching URLs at any earlier time, and identical or near-matching titles in the 72 hours before that cutoff. Both near-match screens require at least six unique words and Jaccard similarity of at least 0.8. Duplicates and same-event rewrites may escape this screen.
3. The field `unique_alpha` counts stock-days with a surviving Alpha mention. Columns prefixed `extra_` count dates with evidence under that variant and no 5C named story. The 5C baseline is fixed in all tests. Move Alpha's cutoff to 08:45 or impose a five-hour delay, roll displaced stories forward and repeat the Massive exclusion at the new deadline. These are stress tests of evidence availability. They cannot certify when the provider first delivered the text or whether an earlier version differed.

Excluding each period's largest Alpha source (Yahoo Finance in 2024 and MarketBeat in March) left 48 and 49 extra stock-days. Dropping midnight records left 43 and 49. Restricting company matches to headlines left 31 and 49. The 08:45 sensitivity left 50 and 49. Shifting by five hours changed the earlier count to 55 because stories reassigned to another morning can fill a different gap. These checks cannot turn a four-day result into a stable rate.

## What was actually added?

We sampled exactly one eligible article per incremental stock-day using the minimum SHA-256 of a fixed study prefix, ticker and canonical URL digest. Each reviewed excerpt was compared with the nearest strictly earlier article from either archive over seven days, when the cosine of hashed words and word pairs was at least 0.15. The headline counts twice. The [review manifest](review.csv) identifies the sampled excerpts by hash. Prefix A denotes earlier Alpha context and M denotes earlier Massive context. The field `time` uses conservative eligibility. Original provider text stays in the ignored local cache.

| Single AI review | 2024 H2 | March 2026 |
|---|---:|---:|
| Sampled stories | 50 | 49 |
| Incidental, including the stock as a research provider (I) | 17 | 14 |
| Commentary, previews, profiles and unconfirmed reports (C) | 17 | 14 |
| Retrospective ownership or portfolio report (H) | 0 | 10 |
| Same event or thesis as the prior item (R) | 6 | 3 |
| Suspected timestamp or version problem (X) | 1 | 0 |
| Company development without an equivalent prior in view (N) | 8 | 7 |
| Substantive update to earlier evidence (U) | 1 | 0 |
| Analyst action about the company (P) | 0 | 1 |

The [judgments](decisions.csv) distinguish primary issuer relevance from an incremental event. Central involvement excludes I and X. The narrower screen includes N, U and P. Of the 99 selected stories, 67 centrally discussed the issuer and 17 passed the narrower test. For EOG and WFC, three of seven passed, including a broker action and two company developments. Three WFC or Citigroup mentions, for example, can correspond to research about unrelated companies. A second-source signal needs role attribution.

One AMD summary dated October 8, 2024 resembles a [Jefferies upgrade reported in October 2025](https://uk.investing.com/news/stock-market-news/amd-upgraded-to-buy-as-jefferies-cites-strong-validation-from-openai-deal-4293846) associated with [AMD's October 2025 partnership announcement](https://newsroom.amd.com/news/amd-and-openai-announce-strategic-partnership-to-d/). We quarantined the example from the positive event count. The match is circumstantial and does not identify whether the provider timestamp, article or summary changed.

These are [exploratory judgments](relevance.csv) without human verification. One sampled item per day cannot determine how many days contain any useful report. The matched panels span different industries and periods. No inference about population coverage, first delivery, trading value or future correlation follows from these counts.

## Reproduction

Use the unchanged local 5A and 5C inputs with the [offline analysis](../../../../../scripts/news5_alpha.py). It verifies input digests, replays eligibility and duplicate checks and accepts the saved judgments only for the matching sampled keys. The public [audit](audit.json) binds the inputs, outputs and review packet.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.news5_alpha
.\.venv-training\Scripts\python.exe -m unittest tests.test_news5_alpha
~~~
