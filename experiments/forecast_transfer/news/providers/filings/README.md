# 5F. Can public Form 8-K disclosures fill gaps in the news archive?

**Keep a small issuer-disclosure feature for testing, separate from the earnings calendar.** On the 501 forecast mornings, the filing stream supplied 300 additional stock-days without a visible company mention or known results disclosure. That increases the share of stock-days with either visible text or additional filing evidence from 36.21% to 38.21%. Only 104 involved a specific type of transaction, securities or management filing available after the previous close. A filing can record a development the market already knows.

[All delays and groups](coverage.csv) · [Industry and ticker detail](groups.csv) · [Issuer coverage](sources.csv) · [104 cases](candidates.csv) · [Audit and input hashes](audit.json)

## Matched comparison

A stock-day is one stock and forecast origin. Both reference portfolios have identical coverage at a given horizon. We checked all 59,160 [frozen forecast rows](../../../selection/README.md), including the mornings without news. The main rule allows 30 minutes for processing and requires availability strictly before 09:00 New York time. Later filings roll to the next eligible cutoff.

| Screen | One session | Five sessions |
|---|---:|---:|
| All stock-days | 15,030 | 14,550 |
| [5C](../../routing/README.md) already has a visible issuer name | 5,443 | 5,285 |
| Any original 8-K, including earnings | 754 | 744 |
| No named story and an 8-K | 430 | 424 |
| Also exclude Item 2.02 and scheduled earnings days | 300 | 294 |
| Further require a specific management or transaction item | 121 | 121 |
| Further require disclosure since the prior exchange close | 104 | 104 |
| Of those 104, outside the frozen earnings protection window | 92 | 83 |
| Of those 104, no 5C name in the preceding 72 hours | 70 | 70 |

The last two rows are separate sensitivities. Among the 104, 69 concern Item 5.02 (including compensation) and 35 involve specific agreements, transactions or securities. The 300 broader additions also include generic disclosures, votes and exhibits. We do not infer materiality from their presence. An existing company mention can cover an unrelated topic. Conversely, the absence of a name in the selected text cannot establish that an event was new or absent from every other news source.

* **Timing.** Varying processing allowance from zero to 15, 30 and 60 minutes produced 108, 108, 104 and 100 specific after-close additions at one session. Excluding estimated dissemination times left 104 at 30 minutes. Of the broad additions, 291 of 300 survived this exclusion.
* **Sparse issuers.** EOG had 14 stock-days with a visible company mention and nine additional specific filings, seven since the previous close. Specific after-close additions were 28 in Industrials, 24 in Semiconductors, 19 each in Energy and Financials and 14 in Health Care. In the smaller matched pilot of five stocks across 40 mornings, there were two broad additions and zero specific additions. Filings provide intermittent evidence.
* **Earnings.** The completed advance schedule already identified all 240 one-session earnings reaction days. Item 2.02 was available on 230 of those mornings with the 30-minute rule. Of the 430 gross additions, 130 included that item. We exclude all such days even if a separate non-results filing shares that cutoff. Filing timestamps cannot substitute for actual release times.

## Does an extra filing mean fresh news?

Only 31 of the 104 had an archive report date equal to their disclosure date. Forty-six had a report date at least three calendar days earlier. Even the first group can include prior information. Only 17 passed the same-date screen, had no 5C company mention in 72 hours and were outside the one-session protected window.

EOG illustrates why we need event-level links. The [May 30, 2025 filing](https://www.sec.gov/Archives/edgar/data/821189/000119312525131514/d904377d8k.htm) announced the Encino acquisition under Item 7.01. It was accepted at 08:14:51 Eastern and qualifies that morning under the 30-minute rule. The [June 5 filing](https://www.sec.gov/Archives/edgar/data/821189/000082118925000032/eog-20250605.htm) supplied details about the same May 30 agreement under Item 1.01. Its metadata report date was June 5. The [August 1 filing](https://www.sec.gov/Archives/edgar/data/821189/000082118925000041/eog-20250801.htm) documented closing under Item 2.01. Distinguish announcements, details and completion when linking these filings to articles. Retain generic disclosures for event discovery even if the narrow feature excludes them.

## Sources and timing contract

* The direct SEC submissions endpoint returned HTTP 403 on the first request. We used the free, independent [ZipLime EDGAR metadata snapshot](https://huggingface.co/datasets/ZipLime/sec-8k-events/tree/0ba73bb4ab1a0d75b9c122893d85c17ae206cbf1/data/filings). The [source description](https://huggingface.co/datasets/ZipLime/sec-8k-events) documents the clock conversion. The download verified the SHA-256 of all 36 metadata files. No filing bodies enter the quantitative comparison. This retrospective snapshot cannot establish first receipt or reconstruct deletions.
* We matched primary registrants by CIK using the local 2023–June 26, 2024 [earnings archive](../../../../earnings_calendar/README.md). All 257 results-related accessions in the retrieval window matched the cached Quant500 records, including the precise acceptance times. Both sources derive from EDGAR. This verifies consistency. It cannot certify source completeness.
* EDGAR can defer dissemination to the next business day according to the [SEC access guidance](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data). Each of the 782 acceptance times from June 27, 2024 through the June 30, 2026 cutoff carries an explicit feed offset. For 13 delayed cases the provider estimates availability at 09:30 Eastern on the assigned later filing date. Other cases use acceptance as an availability proxy. The processing allowance starts after this availability proxy. We removed seven amendments including one held over, retained one record per original accession, and collapsed the 775 remaining filings to binary stock-day indicators. The official closing schedule includes shortened sessions.
* The [item definitions](https://www.sec.gov/files/form8-k.pdf) inform the grouping. We give Item 2.02 precedence. Specific non-results items comprise 1.01, 1.02, 1.03, 1.05, 2.01, 2.03–2.06, 3.01–3.03, 4.01, 4.02, 5.01 and 5.02. The broader pool includes all remaining original 8-Ks. For the [cross-provider pilot](groups.csv) we used EOG, UNP, GILD, WFC and QCOM on the first ten trading days in October 2024, April and October 2025, and April 2026.

## Reproduction

Use the existing 5C, calendar and v1 files with the training environment. The first command downloads the public metadata if missing. Omit the flag for cache verification only.

~~~powershell
$cpu = ".\.venv-training\Scripts\python.exe"
& $cpu -m scripts.news5_filing_fetch --fetch
& $cpu -m scripts.news5_filings
& $cpu -m unittest tests.test_news5_filings
~~~

The [collector](../../../../../scripts/news5_filing_fetch.py) retains the source locally. The [comparison](../../../../../scripts/news5_filings.py) writes daily indicators and the underlying event ledger to `outputs/forecast_transfer/news/providers/filings`. The binary candidate panel includes the advance earnings flag available by cutoff. Actual reaction dates and market outcomes are excluded. Join to v1 on forecast date and stock. This study measures potential news coverage only.
