# 5A. Did the news stream contain the event in time?

**Keep scheduled macroeconomic readings on their official feed.** Of 69 employment and inflation releases, only 13 had a selected story apparently reacting to the announcement before the 09:00 New York forecast. A 15-minute buffer leaves four. Three of those four stories contain a headline and description that disagree about timing or direction. A better language model can flag a contradiction, but a missing story or unobserved earlier version cannot be recovered from these fields.

This is a retrospective audit of the [frozen quantitative benchmarks](../../selection/README.md) on 30 stocks from July 2024 through June 2026. It uses the local Massive archive and published timestamps as evidence of *possible* visibility. First receipt, subsequent edits and untagged news are unknown. The results measure recorded coverage under explicit screens. We did not fit a model or infer that a particular article caused a price move.

## 1. Independent release clocks expose missing stories and contradictory text

We used the [official event clock and exchange-day assignment](../../macro/input_audit/availability.csv). For the 69 Bureau of Labor Statistics reports we searched from 08:30 ET on release day until strictly before 09:00 on the first eligible forecast date. This extends to Monday for the April 3, 2026 Good Friday jobs release. Among 136 raw articles in those windows, we reviewed the headlines and screened the text for report terms, including wholesale prices and inflation. The [19 candidates](release_articles.csv) were classified from the archived headline and description. The [script](../../../../scripts/news5_events.py) records those review judgments by provider ID prefix.

| Indicators | Releases | Raw reaction | Selected reaction | Selected by 08:45¹ | Selected without observed conflict | Also exclude UPDATED |
|---|---:|---:|---:|---:|---:|---:|
| CPI | 23 | 7 | 7 | 2 | 5 | 4 |
| PPI | 23 | 3 | 3 | 1 | 2 | 2 |
| Payrolls and unemployment | 23 | 4 | 3 | 1 | 1 | 0 |
| **Total dates** | **69** | **14** | **13** | **4** | **8** | **6** |

¹ Strictly earlier than 08:45. The final two columns start from the 09:00 selection. A date counts if at least one such item passes. Reviewing 19 candidates found two previews, one unrelated article, and 16 apparent reports or reactions, including headlines referring to a market move after the announcement. This does not require the article to contain a usable numerical surprise. The [per-release table](releases.csv) counts stories, so repeated stories must be reduced to an indicator per release to reproduce the table.

Seven reaction headlines described new data while their descriptions still anticipated the release. One more headline and description had opposing market direction. All eight bore an update marker and seven reached the extractor. There were **only four** selected reaction dates before 08:45. Three of those showed a conflict. March 12, 2025 CPI was the sole remaining date after both tests. An update marker alone does not prove a change after the cutoff.

* On March 6, 2026 at 08:42:44 the selected headline reported a 92,000 payroll decline while its attached summary still expected a 55,000 increase. Both statements appear in the bounded input. The [official archive](../../macro/enhanced/matched.csv) resolves the first print. Extract headline and description separately and keep actuals, expectations and previews in different fields.
* On March 18, 2026 at 08:42:55 the headline associated a decline in equity futures with higher wholesale prices. The description still described gains and an upcoming Fed announcement. A single sentiment label would discard this disagreement.

For the 16 policy decisions we separately checked Fed-related language after 14:00 on decision day and before 09:00 the next trading morning. There were 41 candidate articles on 13 dates, all selected. This is a lexical count, with no conflict review or claim that these items contain the target decision. Policy news after 14:00 cannot affect the same morning's forecast.

## 2. Broad headlines are common on ordinary mornings too

A broad headline mentions monetary policy, macroeconomics, trade or geopolitical risk, or combines a broad market reference with stress or downside language. This reuses the [earlier lexical rules](../../jumps/news/README.md). Individual company stories may mention the same terms. These are candidates for a reader to inspect. A topical mention does not establish a fresh event, common exposure or surprise.

| At least one item in the previous 09:00 to current 09:00 window | One-session jumps | Matched ordinary | Five-session starts | Matched ordinary |
|---|---:|---:|---:|---:|
| Raw broad headline | 34/40 | 32/40 | 20/23 | 20/23 |
| Selected broad headline | 32/40 | 31/40 | 20/23 | 20/23 |
| Selected broad headline reaching all five sectors | 28/40 | 26/40 | 17/23 | 16/23 |
| Selected broad headline since previous close, excluding routine and preview phrases | 23/40 | 27/40 | 16/23 | 17/23 |
| Selected headline **or** bounded description with broad language | 40/40 | 37/40 | 23/23 | 22/23 |

The rise in realized average pair correlation was at least 0.15 over the previous five sessions. The 40 one-session jumps form 38 episodes and the 23 five-session starts form eight. Taking only the first origin in each five-session episode leaves five of eight with a fresh headline and five of eight matched controls. All eight and their controls have at least one broad excerpt. A raw count of themes is unlikely to distinguish the information we need.

Each event is paired without replacement within its own analysis to the same weekday and half-year, minimizing total calendar distance. A control window cannot overlap any positive jump window or any case window for that comparison. Controls can occur before or after the case. This is descriptive matching and the paired observations are dependent. The [matched results](matched.csv) include the stricter 0.25 threshold, episode starts, 08:45 sensitivity and loss from filtering. The [pair ledger](pairs.csv) and [jump mornings](jumps.csv) retain individual dates.

## 3. Where broad signals get lost

The [routing table](routes.csv) follows distinct provider IDs across the 501 mornings. Of 19,510 raw stories, 19,219 entered the semantic corpus and 17,647 reached at least one sector. All **291 omissions before the semantic corpus were SPY-only queries**, out of 586 SPY-only IDs. Of 1,239 raw broad headlines, 1,172 were selected and 738 reached all five sectors. Of 394 trade or geopolitical headlines, 207 reached a single sector and 124 reached all five. Limited distribution can be appropriate for a company-specific tariff story. It is a risk for an economy-wide event.

The [time and routing ledger](trace.csv) identifies the following examples by immutable local article IDs. Reported times are Eastern and use the archived publication field.

* **December 18, 2024.** The headline rule missed a selected 04:00 item whose excerpt discussed the upcoming Fed decision. Another preview appeared at 09:18:48. Neither supplied the afternoon decision that morning. On December 27 a 07:35:24 SPY-only futures headline was in the source archive and absent from semantic routing. It was the only broad headline before that extreme jump.
* **April 2025.** The April 1 and 2 five-session origins each had two selected broad headlines. A tariff preview at 15:24 and a reaction at 17:35:44 on April 2 could first enter on April 3. The preview went to five sectors, the reaction to one. On April 4 and 7 the selected broad headline counts grew to eight and twelve. Later news cannot be assigned to the earlier origins.
* **May 21, 2025.** The 09:00 forecast had no broad headline match. A story on yields and markets at 13:14:49 was first eligible May 22.
* **October 10, 2025.** Two tariff headlines reached individual sectors before 09:00. They concerned a portfolio holding and a pharmaceutical company's exposure. A specific US–China tariff and market decline report at 11:47:51 was first eligible October 13.

These examples argue for a separate broad market stream including SPY-only candidates, with explicit novelty and scope fields. Keep stock-specific evidence separately. Preserve the original archive verbatim and flag conflicting or updated fields before using them.

## 4. Visibility on the largest forecast errors

For each target we ranked daily mean squared Fisher-z error across all 30 stocks within each half, retaining the upper tenth and using the same matching procedure. The [company test](company.csv) instead centers the signed error among the unprotected stocks on each sector-date with at least three eligible firms. It compares the largest absolute deviation with its contemporaneous peers and reports the upper tenth of those maxima within each half.

| Forecast | Broad headline on high-error dates | Matched dates | Largest company misses with visible stock mention | Mean visibility among other eligible peers |
|---|---:|---:|---:|---:|
| One ETF | 39/52 | 45/52 | 96/243 (39.5%) | 38.1% |
| One LOO | 37/52 | 46/52 | 104/243 (42.8%) | 37.8% |
| Five ETF | 36/50 | 42/50 | 84/217 (38.7%) | 42.1% |
| Five LOO | 40/50 | 42/50 | 87/217 (40.1%) | 41.1% |

A visible mention is the existing direct alias or ticker match on at least one selected model excerpt, in any role. Neither a missing mention nor a missing headline establishes absence of relevant news outside this stream.

## Reproduction

Run from the project root with the source archive, semantic assignments, release calendar, v1 forecasts and corresponding labels present. The [input and output checksums](audit.json) include 328 matched comparisons. Local detailed outputs include flags and IDs but no article bodies.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.news5_events
.\.venv-training\Scripts\python.exe -m unittest tests.test_news5_events
~~~
