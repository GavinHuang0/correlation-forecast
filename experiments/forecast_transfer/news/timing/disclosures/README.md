# Issuer disclosures and EDGAR timing

**The free sources recover document links, several distinct clocks and seven formal amendments. They cannot reconstruct first public availability or our receipt of the news.** This audit covers the same 30 companies and July 2024–June 2026 forecasts as [5F](../../providers/filings/README.md). The archive starts June 27 to include preceding filings.

## Earnings as a timing check

[Source comparison](clocks.csv) · [Company counts](companies.csv) · [Calendar sources](../../../../earnings_calendar/README.md)

| Recorded source | Reports | SEC acceptance earlier than published minute | Same minute | Later minute |
|---|---:|---:|---:|---:|
| Issuer | 16 | 2 | 0 | 14 |
| Original wire | 49 | 5 | 5 | 39 |
| Syndicated copy | 174 | 24 | 8 | 142 |
| Total with usable minute | 239 | 31 | 13 | 195 |

Issuer and wire minutes together cover 14 stocks. For 28 observations acceptance came at least 30 minutes after the start of the published minute. All 239 usable publication minutes ended by 09:00 New York on the reaction day. SEC acceptance preceded cutoff for 232 of 240. With the 5F processing allowance of 30 minutes from the availability proxy, that falls to 230. Publication can lag issuance, and some Merck minutes carry [historical clock uncertainty](../../../../earnings_calendar/README.md). Results days are protected wherever present on each frozen grid.

**Citi on July 12, 2024.** The metadata lists only Item 9.01, yet the [actual filing](https://www.sec.gov/Archives/edgar/data/831001/000110465924079431/c-20240712x8k.htm) explicitly contains Item 2.02. Linking this exception by hand completes 240 of 240 same-day earnings filing matches. Its [acceptance](https://www.sec.gov/Archives/edgar/data/831001/000110465924079431/0001104659-24-079431-index.htm) was at 10:07:48 EDT. The 5F ledger accordingly assigns it to July 15, where it is classified as routine. Exclude it from non-results counts in future reconstructions. It did not enter the specific 5F candidate list. This review leaves historical benchmarks intact.

[Citi's release](https://www.businesswire.com/news/home/20240711252620/en/Citigroup-Reports-Second-Quarter-2024-Results) and a [Zacks listing](https://stage.zacks.com/stock/research/C/earnings-headlines?icid=SITE_SECTION-SUB_SECTION-quote_nav_tracking-zcom-left_subnav_quote_navbar-earning_news) support the event. Zacks labels the 08:00 clock EST in a daylight-saving month. The [issuer announcement](https://www.citigroup.com/global/news/press-release/2024/citi-second-quarter-2024-earnings-call) gives an approximate planned time. The original wire page did not supply a verifiable offset in the retrieved text. Leave the minute missing because the offset ambiguity straddles the strict 09:00 cutoff.

## Non-earnings disclosure checks

Among the 104 [5F candidate stock-days](../../providers/filings/candidates.csv), 17 had same-date reporting, no visible issuer mention in 72 hours and no one-session protection. We looked for explicit press release references in those SEC documents. The search returned four matches, eight without a matching phrase and five unavailable through the document search. The remaining 13 have unresolved clocks. Absence of a text match cannot establish that a release never occurred.

The [four event-matched syndicated copies](nonresults.csv) cover JNJ, Citi, Union Pacific and Pfizer. SEC acceptance followed the start of the published minute by 3–59 minutes. For example the [Citi chair release](https://www.nasdaq.com/press-release/jane-fraser-elected-chair-citis-board-directors-2025-10-22) was dated 16:15 EDT and the [related filing](https://www.sec.gov/Archives/edgar/data/831001/000110465925101579/c-20251022x8k.htm) was accepted at 17:14:09. All four copies map to the same forecast morning as the matched filing when allowing a full minute for timestamp precision and 30 minutes for processing. These checks yield no changed forecast dates and provide little support for an interaction study.

## Versions and receipt

* The [pinned ZipLime metadata](https://huggingface.co/datasets/ZipLime/sec-8k-events/tree/0ba73bb4ab1a0d75b9c122893d85c17ae206cbf1/data/filings) covers 782 original and amended accessions. All have stated offsets reconciled to New York wall time. The [Citi index](https://www.sec.gov/Archives/edgar/data/831001/000110465924079431/0001104659-24-079431-index.htm) and [JNJ index](https://www.sec.gov/Archives/edgar/data/200406/000020040625000003/0000200406-25-000003-index.htm) cross-check summer and winter offsets. Thirteen dissemination dates are estimated. All 782 first-seen and raw hash fields are missing. The shared ingestion timestamp is later than every filing.
* Each of the [seven amendments](amendments.csv) has one earlier 8-K with the same registrant and report date. We reviewed the amended documents and checked the subject of each pair. Two original filings predate the evaluation period. Five supplements provide additional information. [JNJ](https://www.sec.gov/Archives/edgar/data/200406/000020040625000007/jnj-20250122.htm) adjusted formatting. [AMD initially reported approval](https://www.sec.gov/Archives/edgar/data/2488/000000248825000064/amd-20250514.htm) of a shareholder proposal, then [corrected its outcome](https://www.sec.gov/Archives/edgar/data/2488/000000248825000089/amd-20250514.htm) 18 days later. Store each version separately.
* The [SEC FAQ](https://www.sec.gov/about/webmaster-frequently-asked-questions) states that EDGAR does not timestamp the first availability of filing content on its public website. [Corrections and removals](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data) can alter historical indexes. Formal amendments do not capture all edits or provider versions.

## Reproduction

Run `.venv-training\Scripts\python.exe -m scripts.news5i_disclosures` and `.venv-training\Scripts\python.exe -m unittest tests.test_news5i_disclosures` using the existing caches. The [script](../../../../../scripts/news5i_disclosures.py) combines the checked metadata with manual observations linked above. [Hashes](audit.json) include the local matched ledger. No outcome data is required. Use this ledger only for retrospective checks.
