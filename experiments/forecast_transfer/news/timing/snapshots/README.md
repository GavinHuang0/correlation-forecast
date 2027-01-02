# Can independent web archives verify a story before 09:00?

**Sometimes a specific page can be verified. Complete original articles, revision chains and historical subscriber receipt remain unresolved.** The pilot recovered 21 exact pre-cutoff replays from 48 public article URLs. Only one contained both the normalized headline and entire normalized provider description used as inputs to this check. Publisher copy and provider summaries can differ even when there has been no revision.

## Wayback Machine

Start with 17,602 distinct 5G morning excerpts after development exclusions. Four publisher domains account for 17,274 excerpts. In each of the following samples, select one URL for each publisher and half-year from 2024 H2 through 2026 H1. The three sets had no shared URLs. Strip query strings and fragments. The long-lead sample maximizes overlap between the publication-to-forecast interval and a Common Crawl collection period in each stratum. Both random samples exclude the long-lead URLs and draw from sorted IDs using seed 509. The near-cutoff sample restricts eligibility to the last two hours.

| 16 URLs per sample | Median lead, hours | Nearest capture in window | Exact HTTP replay | Headline matched | Both headline and description matched |
|---|---:|---:|---:|---:|---:|
| [Long lead](queries.csv) · [replays](replay.csv) | 83.32 | 11 | 10 | 8 | 0 |
| [Random](random_queries.csv) · [replays](random_replay.csv) | 5.96 | 7 | 7 | 6 | 1 |
| [Near cutoff](near_queries.csv) · [replays](near_replay.csv) | 1.38 | 4 | 4 | 4 | 0 |

The [Internet Archive availability API](https://archive.org/help/wayback_api.php) returns one nearest capture. We requested the second before the forecast and retained a 200 response only for publication ≤ capture < cutoff in UTC. A later nearest capture can conceal an earlier valid one. A separate historical CDX list query for one Benzinga URL returned HTTP 429 and was left there. Do not extrapolate these counts to the full archive. The sectors, publishers, lead times and crawl opportunities are uneven, and the random samples were added after observing the long-lead results.

For each in-window capture we requested the unmodified replay, required its exact URL and checked the [Memento-Datetime](https://www.rfc-editor.org/rfc/rfc7089.html) against the requested UTC second. One replay timed out. For the others we looked for the provider headline inside an HTML title or JSON headline field and its entire description anywhere in the HTML, ignoring case, punctuation and white space after entity decoding. Escaping, markup or publisher suffixes can prevent matching. A match is evidence of captured text only. The capture timestamp cannot establish when that version was first public or when a provider delivered it.

* [Motley Fool capture on July 2, 2024](https://web.archive.org/web/20240702094849id_/https://www.fool.com/investing/2024/07/02/nvidias-1-killer-advantage-will-produce-a-cash-gus/) matched both fields at 09:48:49 UTC, after publication at 05:35:12 and before the 13:00 cutoff.
* [GlobeNewswire capture on September 10, 2024](https://web.archive.org/web/20240910125541id_/https://www.globenewswire.com/news-release/2024/09/10/2943677/0/en/Gesture-Recognition-and-Touchless-Sensing-Market-is-Expected-to-Reach-USD-127-78-Billion-by-2032-Fueled-by-Increased-Use-in-Various-Industries.html) verified a headline at 12:55:41 UTC, four minutes and 19 seconds before the cutoff. The full provider description did not match.
* [Benzinga capture on January 17, 2026](https://web.archive.org/web/20260117100717id_/https://www.benzinga.com/markets/tech/26/01/49965458/memory-chip-chipmakers-ai-best-stocks-to-buy-2026-seagate-western-digital-sandisk-samsung-sk-hynix) reported publication January 16 at 14:54:28 UTC and modification at 15:29:10. The capture followed both. We found unique timezone-qualified JSON publication and modification fields on 14 exact replays. Seven showed a later modification, including second-level differences that may be automated. None documents all intervening changes.

## Other free sources

* [Common Crawl](https://index.commoncrawl.org/) publishes [collection date ranges](https://index.commoncrawl.org/collinfo.json). Only [7,946 of 17,274](windows.csv) publication-to-cutoff windows on the four domains overlapped any listed main crawl. This is an upper bound for the tested collection periods. All 16 individual index attempts hit the 10-second timeout. A separate 45-second retry for the September 2024 Motley Fool URL against CC-MAIN-2024-38 returned HTTP 404 with no captures. The other 15 remain unknown.
* The [GDELT Article List](https://blog.gdeltproject.org/announcing-the-gdelt-article-list-rss-feed/) provides metadata. We tested 90 consecutive minute filenames beginning at 13:00 UTC on July 10, 2024, the busiest UTC publication hour in 5G. [Thirteen files](gdelt.csv) yielded 52,289 records and 77 returned HTTP 404. None matched the host and path of any of the 12 articles published in that hour. This short search misses delayed collection and alternate URLs. [GDELT's metadata graph](https://blog.gdeltproject.org/announcing-the-global-embedded-metadata-graph/) can retain embedded date fields, but it cannot establish receipt by our own feed.

## Reproduce

Run the [script](../../../../../scripts/news5i_snapshots.py) from the repository root in the training environment. Use `python -m scripts.news5i_snapshots --stage indexes`, then repeat with `replay`, `random` and `gdelt`. Each uses the local response cache. Add `--online` for missing entries to query public services. Archive availability changes over time. The two single follow-up network checks above are separate manual diagnostics. Article text and complete responses stay local. The [offline tests](../../../../../tests/test_news5i_snapshots.py) check stripped URLs, time boundaries, service errors, replay validation and unambiguous dates.
