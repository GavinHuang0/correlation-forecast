# 5G news features

The [builder](../../../../scripts/news5g_features.py) uses the same 15,030 stock-day rows for the ETF and peer benchmarks. The five-session forecasts use 14,550 of those rows. The only benchmark inputs are the date, industry and stock keys. See the [feature sets](feature_sets.csv), [column statistics](feature_columns.csv) and [input hashes](features.json).

## What reaches each forecast

The [5C archive](../routing/README.md) runs from the previous trading morning at 09:00 New York time through strictly before the forecast morning at 09:00. The prior exchange close divides the interval into earlier and overnight reports. This handles weekends, holidays, half-days and daylight saving. The archive records publication time. Actual delivery and revisions remain uncertain.

The [preparation step](../../../../scripts/news5g_prepare.py) withholds 332 of 17,934 morning–excerpt pairs matching the [5E development articles](../extractors/README.md) or their earlier context. It checks provider ID, normalized title, title cluster and longer excerpt matches. This screen uses a reference selected later and changes some January–April 2026 counts. The full-period study is retrospective. Three controls keep the original inputs so we can check the effect of this exclusion.

* **Stocks.** The common selected sample retains 17,321 distinct morning–excerpt pairs and 146,664 assignments to individual stocks. Count the earliest instance of the same bounded text per stock-day, discarding 24 repeat assignments. A name must appear within the model text to count as direct exposure. There are 5,366 stock-days with an explicit issuer match and 11,881 with at least one other named stock in its industry. Of 15,030 stock-days, 228 have no stock assignment. An independent market story can still be available on these mornings.
* **Market.** The selected queue contains 1,957 distinct SPY-only, broad-headline or macro candidates. Restoring the omitted SPY-only reports adds 281, for 2,238 candidates across 481 mornings. This queue is deduplicated once per date, then shared across the 30 stocks. Restoring SPY stories creates no new issuer or peer assignments.
* **Counting.** An article can inform multiple exposure measures. It counts at most once in a given role for a stock-day, even if five peers appear. We keep those measures separate. We use log(1 + sum) for counts and probability sums, preserving zero for absent evidence. Indicators and archived shares retain their original scales. The timing comparison uses disjoint windows without an additional recency weight.

## Controls and model comparisons

| Set | Construction |
|---|---|
| `any`, `raw`, `dedup` | Any assignment, assigned provider ID count, or count after exact excerpt deduplication. The starting sample already combines repeated API query copies of the same ID. |
| `visible`, `issuer`, `peer`, `market` | Direct issuer indicator, direct issuer count, other industry member count or expanded market candidate count. These are four separate fits. |
| `legacy` → `named` | Keep selected market candidates fixed. Start with direct mentions in the original issuer role and peer mentions in the original peer role. Then retain matches within shared reports as well. |
| `named` → `roles` | Keep the revised issuer and peer measures fixed and restore the omitted SPY market stories. |
| `timing_selected`, `timing` | Split each of the three counts into earlier and overnight reports for the selected and expanded market queues respectively. |
| `visible_all`, `timing_all` | Repeat the indicator and six timing columns on the original 5C archive with no development exclusions. |
| `legacy_w17` | Use the archived all-input W17 pipeline as a separate sensitivity. Include log selected volume, a no-article flag, three event shares, issuer/peer/common shares and four rule-based status cue shares. Only empty stock-days get zero in place of missing shares. |
| `w17_event`, `words_event`, `emb_event`, `qwen_event` | Same six selected timing columns plus nine event probability sums. Compare archived FLAN, TF-IDF, Qwen3-Embedding-0.6B and Qwen3 4B on identical selected inputs. |
| `event_all`, `relevance` | Add either nine Qwen3 4B event columns or two blended company involvement columns to the six expanded timing columns. |
| `words`, `emb`, `qwen`, `hybrid` | Use the 23-column design below with the same expanded queue, scope definitions and aggregation. |

### Full design

1. **Six timing columns** count earlier and overnight issuer, peer and market reports.
2. **Nine event columns** sum the probabilities of an operating or financial driver, policy or corporate action, and macro or market driver for each role. The remaining class is other or unclear. These sums cover the full morning window.
3. **Two relevance columns** sum predicted central involvement for the named target and, separately, the mean involvement probability across the other named industry members in each story. A stock never enters its own peer average.
4. **Six scope and status columns** sum the probability of single-company scope among issuer reports, multiple-company or industry scope among peer reports and market scope among market candidates. Each role also receives a factual-status probability sum.

The [classifiers](../../../../scripts/news5g_probabilities.py) use the earlier development labels and unscaled probabilities. The hybrid retains Qwen3 4B event probabilities and averages the two Qwen models equally for the other fields. No predicted repetition, surprise or preview decision filters the sample.

### Disclosures

The [5F filing rules](../providers/filings/README.md) exclude earnings filings and known scheduled earnings mornings and allow 30 minutes for processing. The broad indicator covers 497 stock-days. The narrower overnight indicator covers 188 with specific management or transaction items disclosed since the previous close. Both figures include cases with a news report, while the 5F coverage study separately counted days filling a gap in named news. Evaluate each flag alone and add it separately to the timing and hybrid sets. The short Fiscal.ai pilot stays separate.
