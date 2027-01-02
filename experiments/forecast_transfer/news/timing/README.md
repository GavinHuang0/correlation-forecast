# Information timing, overnight price interactions and market regimes

**Keep the four frozen quantitative forecasts.** Free records establish many publication or SEC acceptance times and some earlier article versions. They cannot reconstruct the text and delivery time of the full feed at 09:00. Two limited tests were warranted. Filing interactions added almost nothing. An adjustment based on unusual industry coverage looks more promising at five sessions, but a deliberately incorrect industry assignment sometimes beat it. Treat it as a candidate for independent observation only.

[Initial plan](PLAN.md) · [5H.4 decision](PRICE_PLAN.md) · [5H.5 decision](REGIME_PLAN.md) · [Method and reproduction](METHOD.md) · [Evidence hashes](verification.json)

## What the free sources actually establish

| Question | Recovered evidence | Remaining gap |
|---|---|---|
| When did the company disclose the event? | [Issuer audit](disclosures/README.md) matched 240 earnings events for 30 stocks to EDGAR. We found 239 documented publication minutes, including 65 from the issuer or original wire and 174 from syndicated copies. | A syndicated time can lag the original. EDGAR acceptance differed from the publication minute on 226 of 239 reports. One release minute remains unresolved. |
| Which article version existed? | Of [48 URLs](snapshots/README.md), Wayback provided 21 verifiable pre-cutoff replays. Eighteen matched the headline and one also matched the whole provider description. Four of 16 near-cutoff URLs had an exact replay. | An early capture need not be the first version. Provider summaries may differ from page text. A failed match does not prove an edit. |
| When did the feed deliver it? | [25,080 query copies](cache.json) covered 17,530 selected excerpts. We found no historical delivery clocks. [Three independent FinDB snapshots](vendors/README.md) had 23,739 URLs with batch insertion times. | None matched the 4,408 overlapping Massive excerpts by normalized URL. A different collector's insert time cannot establish our receipt. |
| What changed? | [Seven formal amendment pairs](disclosures/amendments.csv), four observed changes between independent feed snapshots and one before-and-after publisher comparison. | Formal amendments and isolated snapshots cannot establish an exhaustive chain of provider edits, retractions or deletions. |

[Massive documents](https://massive.com/knowledge-base/article/how-far-back-does-massives-news-and-sentiment-data-go) an hourly news refresh, a publication clock and no historical arrival field or as-of lookup. The [SEC FAQ](https://www.sec.gov/about/webmaster-frequently-asked-questions) also distinguishes filing acceptance from first availability on its website. The [actual Citi results filing](https://www.sec.gov/Archives/edgar/data/831001/000110465924079431/c-20240712x8k.htm) contained Item 2.02 despite a missing metadata code. We corrected it for this study. The four independently matched non-results press releases led the filings by 3–59 minutes but mapped to the same morning under a 30-minute allowance. Thirteen other narrow candidates remained unresolved.

### Publication accuracy and later changes

The [64-page check](pages.csv) sampled four US publishers in each half-year. Each publisher supplied two examples per half within the last hour and two earlier. We obtained 29 structured publication times. HTTP 403 prevented automated metadata collection for 35 pages. A [separate check of displayed timestamps](displayed.csv) recovered 23 more with an explicit Eastern time. [All 52 agreed](clocks.csv) with the provider to within one minute. The other 12 are unknown. The sample intentionally overweights late stories and cannot estimate a feed-wide edit rate.

Three pages [showed an update after cutoff](updates.csv). The [Benzinga JPMorgan report](https://www.benzinga.com/markets/large-cap/26/01/49873137/jpmorgans-jamie-dimon-says-us-economy-resilient-consumers-are-spending) showed 08:58 and an update at 09:01 Eastern. The [Bank of America report](https://www.benzinga.com/25/01/43026092/bank-of-america-q4-earnings-67-billion-profit-revenue-jumps-15-investment-banking-and-deposit-growth) showed 08:04 and 09:24. The nearest Wayback results were both later than 09:00. The displayed update times use the article date when no separate date appears.

For a Motley Fool story, we recovered the [08:54 Eastern capture](https://web.archive.org/web/20260120135422id_/https://www.fool.com/investing/2026/01/20/i-predicted-ai-stocks-would-power-stock-market-gai/) and a [later capture](https://web.archive.org/web/20260121082859id_/https://www.fool.com/investing/2026/01/20/i-predicted-ai-stocks-would-power-stock-market-gai/). Both reported the same publication time. The modification time advanced from 08:10:05 to 13:49:18. Seven of eight extracted paragraphs [matched exactly](versions.csv) after whitespace normalization. Only the image credit changed in those paragraphs. The provider description did not match the earlier page verbatim. We cannot conclude whether Massive distributed a revised excerpt.

## Forecast tests

Entries are **percentage reductions in Fisher-z MSE versus v1** unless a different reference is stated. Positive means less error. ETF compares a stock with its industry fund. LOO compares it with the other five companies in its industry. All 59,160 stock–forecast rows, including the 8,744 protected earnings rows, are retained. The sample runs from July 2024 through June 2026. All tests use the same three active half-years after warm-up.

### Timing sensitivity

Moving publication forward by an assumed hour [reassigned 1,016 excerpts](rolls.csv), including one beyond the sample. This removed explicit issuer coverage on 173 stock-days and added it on 160. Two hours affected 1,946 excerpts. Stories moved to the next eligible session. These delays are scenarios only. The initial selection stays fixed.

| Current combined Qwen features | 1 ETF | 1 LOO | 5 ETF | 5 LOO |
|---|---:|---:|---:|---:|
| Publication clock, replicated 5H | +0.0014 | −0.0356 | −0.1940 | −0.2128 |
| Assume 60 minutes | −0.0133 | −0.0277 | −0.1921 | −0.2243 |
| Assume 120 minutes | −0.0219 | −0.0454 | −0.1969 | −0.2216 |

Adding the current full feature set to yesterday's increased error on all four targets at all three delays under direct and hybrid weighting. [Timing scores](scores.csv) · [Segments](segments.csv) · [Jump episodes](jumps.csv)

### 5H.4. Does a filing change the interpretation of the overnight price gap?

We initially deferred this test. In the expanded [issuer controls](filing_rotations.csv), one 30-minute filing design on five-session ETF narrowly beat v1, its lag and all incorrect assignments on both scales with and without spring. The result weakened at 60 minutes. That justified testing a single interaction on all four targets. Historical receipt remains unresolved, so the test uses an SEC filing proxy and excludes general article text.

The interaction multiplies a same-date non-results filing indicator by the absolute difference between the stock's overnight move and its peer mean, normalized by historical volatility. The price controls use data through 08:45. Only [135 five-session stock-days](price_coverage.csv) had the active flag and a valid relative price at the 30-minute allowance.

| 30-minute filing allowance | 1 ETF | 1 LOO | 5 ETF | 5 LOO |
|---|---:|---:|---:|---:|
| Price inputs alone | −0.0003 | −0.0204 | −0.0979 | −0.0720 |
| Current and lagged filings alone | −0.0040 | −0.0015 | +0.0021 | −0.0008 |
| Prices and filings, additive | −0.0043 | −0.0220 | −0.0960 | −0.0730 |
| Full interaction model | −0.0054 | −0.0220 | −0.0953 | −0.0725 |
| **Increment over additive** | **−0.0011** | **≈0** | **+0.0007** | **+0.0005** |

On five-session ETF the incremental 95% interval was [−0.0012%, +0.0025%]. Two incorrect issuer rotations had lower error. Most of the loss against v1 came from reusing price inputs in an additional correction. The 60-minute version also lost on all four forecasts. **Stop this line of interaction testing.** [Paired comparisons](price_scores.csv) · [Slices](price_segments.csv)

### 5H.5. When should the industry adjustment be used?

At a one-hour delay, current direct industry coverage improved both five-session forecasts on four of the five active jump episodes. An existing [2B warning](../../shocks/detection/README.md) uses prior market conditions and is available before the forecast. We applied the industry correction only when that warning fired. The [46 active one-session warnings](alerts.csv) included eight jump dates. Of 41 active five-session warnings, nine were jump starts spanning five episodes. The other 32 were false alarms.

| Direct industry coverage with a one-hour delay | 1 ETF | 1 LOO | 5 ETF | 5 LOO |
|---|---:|---:|---:|---:|
| Today, every morning | −0.0026 | −0.0055 | +0.0116 | +0.0038 |
| **Today, only on warning mornings** | **+0.0037** | **+0.0003** | **+0.0110** | **+0.0062** |
| Yesterday, every morning | +0.0179 | +0.0309 | +0.0426 | +0.0372 |
| Yesterday normally, both on warnings | +0.0208 | +0.0306 | +0.0527 | +0.0427 |
| Increment of previous row over yesterday alone | +0.0029 | −0.0002 | +0.0101 | +0.0055 |
| Yesterday normally, both on warnings, raw correlation | −0.0026 | −0.0096 | +0.0296 | +0.0298 |

The warning-only rule beat v1 pointwise on Fisher z for both ETF forecasts. No rule's gain over v1 survived simultaneous intervals within its family. The secondary rule, using yesterday normally and both mornings on warnings, had positive five-session results under all three delivery scenarios. Its five-session ETF increment over using yesterday alone had a positive simultaneous lower bound within the timing comparisons on Fisher z. The raw-scale lower bound crossed zero.

**The strongest secondary result depends on attribution.** In an exploratory [rotation check](industry_rotations.csv), assigning both mornings to the next industry gave larger raw-scale gains at five sessions, +0.0406% and +0.0332%. Removing spring from fitting and evaluation also put that rotation ahead on Fisher z. Rotating only today's input while retaining yesterday's correct assignment did worse than the correct grouping in the full sample. The small gain is worth checking independently. It is insufficient for a change to v1.

[Regime scores](regime_scores.csv) · [Ordinary and alert dates](regime_segments.csv) · [Episode omissions](regime_jumps.csv)

## Next decision

Preserve the five-session rule above, yesterday alone, v1 and the incorrect industry assignments as fixed comparisons. A prospective archive should record the UTC time each response was received, the provider ID and publication time, a hash and immutable copy of each payload, every observed change, deletions where reported, and unsuccessful polls. Link issuer notices or filings separately. Freeze the 09:00 input snapshot before scoring. Count collection gaps as unknown. Require independent confirmation across both scales and several shocks before considering a model change. Avoid expanding LLM or interaction searches on the same history.

No change to the active registry or trading. The 2027 evaluation remains sealed.
