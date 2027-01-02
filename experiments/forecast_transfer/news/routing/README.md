# 5C. Retain issuer evidence and recover missing market reports

**Keep the revised issuer and peer records and the SPY review queue for further experiments.** Shared stories supplied 1,601 additional one-session stock-days with names and 1,549 at five sessions when those names were retained in the company stream. The archive already contained all those names. Adding SPY-only reports brought in new material, but improved broad-headline coverage on only two of 40 one-session jumps and none of 23 five-session jumps.

This is an input experiment on the [four frozen v1 forecasts](../../selection/README.md). It changes no registry entry, forecast, trading rule or 2027 holdout. The [original 5A audit](../coverage/README.md) and assignment records are unchanged. The comparison covers July 2024 through June 2026 with 09:00 New York forecast cutoffs.

## Company and peer evidence

The legacy selection retained a single role for aggregation, either target (I), peer (P) or common (C). The revised assignments preserve the target and every named peer in a shared story. The comparison below requires a name or ticker match in the model excerpt in both arms. A provider tag alone cannot qualify.

| Forecast | Stock-days | Named in I | Named in revised company stream | Recovered | Named peer in P → revised | No assigned stock story |
|---|---:|---:|---:|---:|---:|---:|
| One-session ETF | 15,030 | 3,842 | 5,443 | 1,601 | 10,800 → 11,929 | 204 |
| One-session LOO | 15,030 | 3,842 | 5,443 | 1,601 | 10,800 → 11,929 | 204 |
| Five-session ETF | 14,550 | 3,736 | 5,285 | 1,549 | 10,478 → 11,584 | 198 |
| Five-session LOO | 14,550 | 3,736 | 5,285 | 1,549 | 10,478 → 11,584 | 198 |

ETF and LOO have the same news inputs at a given horizon. The four grids contain [59,160 rows](coverage.csv) including all missing-news days. The one-session gain in accessible company evidence is **25.56% → 36.21%**. On 2,329 stock-days at least one article explicitly mentioned both the target and a peer. On 2,492 stock-days we had a tag-only link and no visible target. After setting aside assignments without any text evidence, 540 stock-days had no supported role, including the 204 without any assignment at all.

| Industry | Named stock-days before | After | Added | Share after |
|---|---:|---:|---:|---:|
| Energy | 398 | 630 | 232 | 21.0% |
| Financials | 727 | 1,049 | 322 | 34.9% |
| Health care | 774 | 980 | 206 | 32.6% |
| Industrials | 608 | 727 | 119 | 24.2% |
| Semiconductors | 1,335 | 2,057 | 722 | 68.4% |

Each industry has 3,006 one-session stock-days. Semiconductors account for 45% of the added stock-days. Industry and issuer coverage remain unequal. The new target weight varies across stocks within 2,085 of 2,505 industry-mornings. A visible name can still be a passing mention. [Both horizons by issuer and industry](groups.csv) · [Assignments and weight allocation](roles.csv)

## Market review queue

Of 19,510 raw IDs, 17,647 reached the original selection. Of 586 SPY-only IDs, 295 were already selected. We took the union with all SPY-only reports and restored 291 unique IDs across 218 mornings. The primary extraction queue therefore has **17,938 IDs or 17,934 unique morning–excerpt pairs**. A larger queue adds the 20 remaining broad headlines, for 17,958 IDs.

A separate market review flag covers SPY-only reports, selected broad headlines and selected legacy macro candidates. It identified 2,293 IDs across 482 mornings. Only 47 of the 291 restored articles had a broad headline and 95 had a broad cue in their bounded text. We made zero new stock assignments from SPY-only omissions. An event classifier still needs to decide whether any of these stories is truly market-wide, current and material.

| Broad headline available | Legacy | Add SPY-only | Also lift the cap on broad headlines |
|---|---:|---:|---:|
| Distinct headlines by provider ID | 1,172 | 1,219 | 1,239 |
| One-session mornings | 407/501 | 413/501 | 414/501 |
| Five-session starts | 394/485 | 399/485 | 400/485 |
| One-session jump / matched ordinary mornings | 32 / 31 of 40 | 34 / 31 of 40 | 34 / 32 of 40 |
| Five-session jump / matched ordinary starts | 20 / 20 of 23 | 20 / 20 of 23 | 20 / 20 of 23 |

We reused the [5A event definitions and controls](../events/README.md) only after building the four input ledgers. The one-session gains were on October 2 and December 27, 2024. On the latter, the only broad headline had been excluded despite an archived 07:35:24 publication. **All six extra one-session mornings were in 2024.** Lifting the broad headline cap added just February 26, 2025. The 08:45 buffer gave the same one-session jump and control counts as 09:00. Requiring publication after the prior close reduced them to 28 versus 28. The 23 five-session jumps include only eight distinct episode starts. This is descriptive evidence and gives little support for a simple headline flag.

The restored May 8, 2026 jobs item had an apparent release headline alongside a stale preview. The [BLS check](releases.csv) improved from 13 to 14 apparent reactions for 69 releases, but the count free of observed conflict stayed at eight and the count strictly before 08:45 stayed at four. Keep official releases and expectations separate from commentary.

[Candidate counts](routes.csv) · [Recovered mornings](recovered.csv) · [Event comparisons](paired.csv) · [Spot checks by publication time](trace.csv)

## Reproduction and data contract

Run from the repository root with the [5A inputs and outputs](../METHOD.md) available.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.news5_route
.\.venv-training\Scripts\python.exe -m unittest tests.test_news5_route
~~~

The [router](../../../../scripts/news5_route.py) writes four local research files under `outputs/forecast_transfer/news/routing`. Only summaries, IDs for spot checks and the [hash manifest](audit.json) are published.

- **articles.parquet** has one row per normalized provider ID. The article must fall in the half-open interval from the prior 09:00 cutoff to the current one. The exchange calendar handles weekends, holidays and daylight saving. The extractor sees the headline and at most 512 description characters using the legacy word boundary. All original routed text hashes must match. Process `primary_first` once and join via `extract_id`. The remaining fields retain the raw, legacy, primary and expanded queue flags.
- **assignments.parquet** keeps 149,448 selected article–stock rows with their original I/P/C role. Every assigned sector has all six members. The count of text-matched peers excludes the stock itself. The peer identities are the other visible rows for the same article and industry. The evidence distinguishes a visible match, a match outside the excerpt and a provider tag alone. Sector and market flags retain both source and text-only evidence. No duplication across raw query copies is permitted.
- **daily.parquet** retains all one-session stock-day keys. Join to the five-session grid on forecast date, sector and stock. The first occurrence of each exact bounded-text hash per stock and date gets weight 2 raised to minus article age in hours divided by 12. The other 24 assignment rows get zero. Divide this weight equally among supported target, peer, industry and macro roles. With no supported role, record it separately as unresolved. This equal split is a transparent design choice for testing. The overlap flags can support other allocations. Keep unresolved weight separate from substantive features. Each stock's allocated weights sum to the deduplicated original mass within 4 × 10⁻¹⁵.
- **market.parquet** has one row per morning. It records candidate volume, broad headline coverage and sensitivity to the cutoff and scope. Never add the review queue's weight to stock weights as if it counted new observations. The queues overlap.

Exact text deduplication misses paraphrases and cross-day repetition. Static aliases and archived publication times cannot verify effective-dated entities, first receipt or versions as of 09:00. These limitations motivate [the next labeling and validation work](../../../../docs/forecast_roadmap.md).
