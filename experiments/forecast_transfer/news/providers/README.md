# 5F. Additional sources of timely company evidence

**Test non-earnings 8-K flags over the two-year sample. Pilot Fiscal.ai separately on the shorter overlap and begin recording actual receipt times before relying on the archive. Defer a paid Alpha Vantage backfill.** More company mentions do not establish that an event is important or new.

[Alpaca and Fiscal.ai](alpaca/README.md) · [8-K disclosures](filings/README.md) · [Alpha Vantage](alpha/README.md) · [Joint coverage](joint.csv) · [Input hashes](joint.json)

## Matched results

Each row counts the same stock and forecast origin at most once. The reference is the [5C route](../routing/README.md) with an explicit visible company mention. Both the ETF and leave-one-out forecasts see the same data at each horizon. The narrower filing filter requires selected management, deal, financing or securities items after the previous close, excluding earnings and scheduled earnings days.

| Period and source combination | One session | Five sessions |
|---|---:|---:|
| July 2024–June 2026, all stock-days | 15,030 | 14,550 |
| Massive with 5C routing | 5,443 (36.2%) | 5,285 (36.3%) |
| Add all eligible non-results filings | 5,743 (38.2%) | 5,579 (38.3%) |
| Instead apply the narrower filing filter | 5,547 (36.9%) | 5,389 (37.0%) |
| May–June 2026, matched stock-days | 1,230 | 1,110 |
| Massive with 5C routing | 550 (44.7%) | 498 (44.9%) |
| Add Fiscal.ai after deduplication | 977 (79.4%) | 887 (79.9%) |
| Add narrower filings as well | 982 (79.8%) | 892 (80.4%) |
| Add all eligible non-results filings to both feeds | 989 (80.4%) | 898 (80.9%) |

On the 41 one-session mornings with both feeds, **eight of the 13** additional narrow filing stock-days already had a qualifying Fiscal.ai mention. Five filled a remaining gap. The broader filing count fell from 30 to 12 after excluding those stock-days. Coverage overlap does not establish that two sources discuss the same event. The five-session panel has 37 starts due to the frozen calendar rule at the half-year boundary.

For EOG, GILD, QCOM, UNP and WFC, the five lowest-coverage stocks in their industries, one-session coverage rose from 34/205 to 137/205 with Fiscal.ai. At five sessions it rose from 30/185 to 125/185. Every additional 8-K in the two-month thin-stock subset was already on a morning with a visible company mention in the combined feeds. Across the longer period, the narrow filing filter added 22 stock-days for these companies.

## Source decisions

* **Alpaca data account.** The earlier pilot queries returned no historical news. Treat the old windows as missing. The first available update in our ascending search was April 29, 2026. Of 3,100 Fiscal.ai records in the matched window, the baseline screen excluded 1,128 potential duplicates. Using a stricter similarity cutoff still added 341 stock-days. Only 24 of 63 targeted examples concerned tangible issuer activity and eight more were analyst actions on the issuer. The review intentionally favored sparse stocks. One bank often appeared as an intermediary. The [earnings cross-check](alpaca/earnings.csv) found 8 of 31 selected reports more than 72 hours behind issuer publication. Tie these events to issuer, period and first disclosure before treating them as news.
* **Issuer disclosures.** The direct SEC submissions endpoint returned 403. A [pinned public EDGAR metadata archive](https://huggingface.co/datasets/ZipLime/sec-8k-events) matched all 257 overlapping earnings accessions and acceptance times against our existing archive. We excluded amendments, delayed estimated dissemination and added a 30-minute processing allowance. Of 104 overnight additions, 46 had a report date at least three calendar days earlier. Only 17 combined a same-date report, no name in 72 hours and a date outside the one-session earnings protection window. Treat these as disclosure indicators. A primary filing can restate earlier news.
* **Alpha Vantage.** The [news endpoint](https://www.alphavantage.co/documentation/#news-sentiment) required premium access. We stopped after a single entitlement check. The existing archive supplied 600 matched stock-days across two different samples. It added 99 with mentions. Of one sampled story per added stock-day, 17 contained a plausible incremental development including an analyst action. This historical sample cannot justify extrapolation to all 30 stocks. We made no purchase.

These findings measure coverage. The article reviews are AI judgments. No source can prove historical first receipt from its publication timestamp alone. The receipt and revision problem is particularly important for the Fiscal.ai summaries, whose timestamps cluster around half-hour boundaries. The two news pilots use different stocks and periods and cannot support a head-to-head provider ranking.

## Reproduction

Follow the three linked source reports for the original fetches and offline checks. Then run `.venv-training\Scripts\python.exe -m scripts.news5f_joint`. The [joint analysis](../../../../scripts/news5f_joint.py) matches source indicators by forecast date and stock against both frozen ETF and peer grids. The full-period table leaves Fiscal.ai fields empty outside the pilot. It uses no outcome columns. The short comparison also reports headline-only, stricter duplicate, issuer-aware and domain-exclusion variants. No registry, trading or reserved 2027 evaluation changes were made.
