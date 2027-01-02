# 5D. Testing company involvement and event novelty

**Advance the revised company routing to the extractor comparison.** When the same excerpt was available, preserving company names in shared stories recovered 63 central article–company links. The remaining task is to tell a company affected by the event from a company mentioned in passing. Broad market stories pose another problem. Most apparent developments in this sample described prices reacting to earlier news.

[Protocol](PROTOCOL.md) · [Sampling](PLAN.md) · [Article manifest](manifest.csv) · [Reviewed labels](labels.csv) · [Partition for 5E](partition.csv) · [Release checks](anchors/README.md) · [Reproduction](#reproduction)

## A new chronological reference

The [selection script](../../../../scripts/news5_reference.py) drew **320 new focal articles** from 140 New York publication dates. Each period has 60 general articles drawn by deterministic hash and 100 targeted cases. The latter include one text match per company, SPY-only stories, broad headlines, expectations, wire stories and texts similar to earlier reports. In the issuer sample, the assigned name was a central participant in only 47 of 60 cases. This matters even when the text contains the ticker. A company can be a customer, portfolio holding or benchmark used to discuss someone else.

| Publisher | Development | Evaluation |
|---|---:|---:|
| The Motley Fool | 70 | 78 |
| Benzinga | 37 | 23 |
| GlobeNewswire | 32 | 30 |
| Investing.com | 21 | 29 |
| **All** | **160** | **160** |

The general draw is the closest comparison to ordinary traffic. The enriched results measure coverage of the selected cases. Avoid interpreting the full-sample prevalence as an estimate for the archive. The 5B benchmark used a full-text GPT reference for two publishers. This reference uses what the reader can see in the title and first 512 description characters. It adds directly involved firms, novelty, explicit comparisons with expectations, materiality evidence, internal contradictions and relationships to earlier reports. The change in task makes a direct comparison with 5B F1 inappropriate.

### How reliable are the labels?

Two separate AI reviews of shuffled packets used the same model family and the same protocol. Each article received one review. A stratified subset of 80 received both. Reviewers saw timestamps, text and, when available, the closest earlier excerpt. They did not receive assigned tickers, sampling strata, price outcomes or extractor predictions. **These are AI-generated reference judgments without independent human verification.** Common biases can produce high agreement. The [two](a.psv) [passes](b.psv) agreed on all fields and the company set in 50 of 80 cases. A third AI reading of the evidence resolved the [30 disagreements](decisions.psv). The decisions use the A identifier and preserve original votes.

| Field | Agreement before adjudication | Cohen's κ |
|---|---:|---:|
| Event group | 75/80 | 0.908 |
| Scope | 74/80 | 0.890 |
| Fact, preview or opinion | 72/80 | 0.814 |
| Novelty | 74/80 | 0.883 |
| Direction of comparison with expectations | 78/80 | 0.884 |
| Materiality evidence | 67/80 | 0.689 |
| Central company set | 77/80 | 0.953 |

Materiality was the least reproducible field. One reviewer classified 31 cases as high and the other 44. Only nine cases had an expectations comparison according to both reviewers. Neither reviewer saw a conflict in the shared sample, making the perfect raw agreement on that field uninformative. Only three conflicts appear in the entire new sample. Use the [19 separate, previously reviewed release cases](anchors/README.md) to diagnose conflict handling. [All agreement measures](agreement.csv) · [Class counts](support.csv)

## Does the new router find the right companies?

The reference contains 284 articles within the frozen input calendar. Another 36 are later, including 33 from July and three after the last morning cutoff in June. The [5C router](../routing/README.md) shortens some excerpts at a word boundary. We restricted the main comparison to the **241 identical title and excerpt pairs**, keeping missed articles in the denominator. Every central firm label requires an explicit name. This check measures whether a name represents central involvement and whether routing retained it. It cannot detect the relevance of a company absent from the excerpt.

| Candidate route | Proposed links | Central links found out of 149 | Precision | Recall |
|---|---:|---:|---:|---:|
| Legacy named company stream | 100 | 76 | 76.0% | 51.0% |
| Shared names retained | 185 | 139 | 75.1% | 93.3% |
| Only the 85 additions | 85 | 63 | 74.1% | 42.3% |
| Also lift the selection cap | 195 | 149 | 76.4% | 100.0% |

The change in recall was **+42.3 percentage points** with a paired 95% interval of +30.6 to +52.9 points. Precision changed by −0.9 points with an interval of −7.5 to +5.4. These pointwise intervals resample 187 connected article groups 4,000 times, conditional on the reference judgments and sampling design. In the 88 matched general-draw articles, recall rose from 47.4% to 91.2%, while precision fell from 90.0% to 81.3%. On the 104 later articles, recall rose from 51.7% to 93.1%. The full 284-article sensitivity points in the same direction. [Matched counts](attribution.csv) · [Intervals](paired.csv) · [Per-article evidence](route_match.csv)

All ten missed links in the matched sample involved Nvidia. Three passed the factual development screen below. Removing the cap generated [856 additional explicit article–company links](extra_mentions.csv) across all 501 mornings, including **846 for Nvidia**. The [5A check](../coverage/README.md) found no extra stock-days with a visible mention. Retain the uncapped queue as a sensitivity and use event-level deduplication before aggregating counts. Perfect recall here is conditional on the excerpt-visible reference and the sample.

## Which articles contain a new development?

Of 320 articles, 261 had a retrieved comparison. Each comparison came strictly earlier, within seven days, with cosine similarity of at least 0.15. Terminology can match even when the events differ. A 0.40 similarity threshold would remove 54 articles as repeats. Only 16 of those were repeats, three were updates and 35 concerned different events or topics. It would miss ten of the 26 repeats. Avoid suppressing stories on similarity alone.

| Reference judgment | General draw (120) | Entire sample (320) |
|---|---:|---:|
| Distinct factual development in supplied context | 43 | 129 |
| Update with additional information | 11 | 26 |
| Repeat without a substantive addition | 4 | 26 |
| Commentary or preview | 62 | 139 |
| Explicit comparison with expectations, including in-line reports | 8 | 30 |
| Factual, new or updated, high materiality and no observed conflict | 43 | 113 |
| Same screen with market-wide scope | 8 | 34 |

The first four rows partition the articles. The final three overlap. A distinct development is new relative to the supplied comparison only. The archive does not establish the earliest report, receipt time, historical version or what the market already knew. The [expectation-language screen](cues.csv) identified only 19 of 30 explicit comparisons, with 41 calls. A comparison can concern a secondary firm in a market roundup. Neither a large price move nor an earnings beat for a constituent is sufficient evidence of an unexpected market-wide event. [Counts by stratum](summary.csv)

### Why market-wide headlines still need care

A separate [review of the 34 market-wide candidates](market.csv) found **24 market reactions or recaps, five contextual stories, three policy or geopolitical actions and two economic releases**. Of the eight candidates with expectation comparisons, two referred to individual companies, one to an in-line reading and five to macroeconomic comparisons. Neither of the two reports led by an economic release reached the archive by 09:00 on release day. Both of these publication stamps are later than 10:30 Eastern. These are qualitative distinctions from one additional review of the [candidate set](market_review.psv).

In the identical-input comparison, the market queue surfaced 22 of 26 market-wide candidates with 47 calls. Five of twelve restored SPY-only reports passed the screen. One was a January 21 tariff reversal first eligible on January 22. Keep the SPY queue. Avoid broadcasting every entry to all companies.

The [separate clock check](anchors/README.md) verified five comparable first-print numbers in only four of 19 known release articles. No numerical excerpt combined publication before 08:45 with internally consistent fields. Use the official release records and dated expectations for scheduled macro surprises.

## Locked evaluation for 5E

The chronological split uses January 12–March 31, 2026 for development and April 12–July 26 for evaluation. The last sampled publication was July 25. We changed the original June start before labeling because no eligible EOG excerpt remained. An eleven-day gap separates the periods. No focal article or retrieved context ID occurs in both periods. The focal set excludes previously reviewed 5A release and trace articles, the 300 5B titles and duplicate 5B descriptions.

The [partition](partition.csv) groups articles linked by a retrieved comparison, a title cosine of at least 0.60 or an excerpt cosine of at least 0.40. Excerpt cosine uses the headline twice and the bounded description. Comparison and clustering use unsigned hashes of English unigrams and bigrams with no fit. The method can miss paraphrases and discard similar templates from unrelated occurrences.

* **Primary** retains 160 development and 133 later articles in 125 and 123 disjoint groups. It excludes 27 later articles linked to the development period. Use only those retained earlier rows to fit the new classifiers. The 5B classifiers include later labels and must be refit.
* **Strict** also removes 11 cases with a previously reviewed context, leaving 157 earlier and 125 later. Report this sensitivity alongside all later examples and the general draw.
* **Priority** goes to event family, factual status, scope, explicit company involvement and the repeat versus update distinction. Only five earlier examples are repeats, four are previews and none are conflicts. Avoid fitting a separate high-capacity model for these rare classes. Score candidate screening and abstention, with event counts alongside rates. Keep materiality provisional.
* Keep historic forecasts and the 2027 holdout out of extractor development. Any subsequent correlation experiment must test incremental errors against the frozen quantitative forecasts. This study measures evidence and classification feasibility.

## Reproduction

From the project root, use the existing 5A and 5B archives, the 5C outputs and the saved reviews. The local file `outputs/forecast_transfer/news/reference/inputs.parquet` contains the allowed inputs for 5E. It omits provider tags, target assignments, stratum and judgments. Retain all article text and review packets locally. The [sample manifest](sample.json) and [audit](audit.json) bind source and result files. Rerunning the scripts reproduces the sample and scores from the recorded decisions. It does not generate new reviews.

~~~powershell
$cpu = ".\.venv-training\Scripts\python.exe"
& $cpu -m scripts.news5_route
& $cpu -m scripts.news5_reference
& $cpu -m scripts.news5_decisions
& $cpu -m scripts.news5_anchors
& $cpu -m unittest discover -s tests -p "test_news5*.py"
~~~
