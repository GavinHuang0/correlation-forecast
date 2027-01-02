# 5A–5B. What the news archive can tell us

**Latest forecast result.** The [5G comparison](forecast/README.md) and [5H.1–5H.3 coverage and timing study](relative/README.md) found no dependable improvement over the four frozen quantitative forecasts. Adding the current morning's full inputs to the previous morning's increased Fisher-z error on all four targets. The [roadmap](../../../docs/forecast_roadmap.md) defers price interactions and regime adjustments.

**Follow-up studies** [5C company and market routing](routing/README.md) and [5D chronological reference](reference/README.md) test attribution, novelty, surprise and conflict using the same archive.

The [5E classifier comparison](extractors/README.md) favors Qwen3 4B for event type and a combination of both Qwen models for scope and factual status. The [5F source comparison](providers/README.md) finds a modest increase in full-period coverage from 8-K filings and a large increase in company mentions over a short Fiscal.ai sample.

**Take Qwen3 4B forward for the probability-weighted features and test Qwen3-Embedding-0.6B for high-volume event tagging.** Both beat the existing FLAN extractor on matched articles. The larger gains came from training a small classifier on a frozen representation of each article. The archive often lacks a timely report naming the company in question. We need to address that before testing whether better labels improve the four correlation forecasts.

[Coverage by stock and date](coverage/README.md) · [Event visibility](events/README.md) · [Benchmark audit](labels/README.md) · [Study plan](PLAN.md) · [Method and reproduction](METHOD.md) · [Verification](verification.json)

## 5A. Where the current news workflow loses evidence

We reconciled 129,156 raw Massive query records to 90,290 unique provider IDs across the cache. The [frozen quantitative sample](../selection/README.md) spans July 2024 through June 2026. Of 19,510 unique IDs on those 501 forecast mornings, 19,219 entered the semantic corpus and 17,647 were selected. The five-session comparison uses 485 starts. Each horizon has the same news exposure for ETF and LOO.

| What the model can see | One-session stock-days | Five-session stock-days |
|---|---:|---:|
| Any selected story | 98.64% | 98.64% |
| Provider or routing evidence for the company | 52.80% | 52.97% |
| Explicit name or ticker in the selected excerpts | 36.21% | 36.32% |
| Explicit mention in the company-only stream | 25.56% | 25.68% |

**The routing decision matters more than excerpt length.** On 1,601 of 15,030 one-session stock-days the only explicit company evidence came from stories classified as common. Using the complete supplied description instead of the first 512 characters recovered just five stock-days. Removing the article cap recovered none. The [earlier C6 audit](../../forecast_review/README.md) also showed how the final sector calculation erases company differences. Preserve a company's role even when a wider market event is the headline.

* **History is uneven.** There are only 117 eligible unique IDs in 2016–2020 combined. Between the first and second halves of 2024 selected articles per session fell from 79.45 to 32.94. Declines at Zacks, MarketWatch and Seeking Alpha explain 84% of the fall in raw IDs. Missing older articles cannot be interpreted as quiet markets.
* **Stock coverage is concentrated.** Visible company evidence ranges from 68.4% of semiconductor stock-days to 21.0% for Energy. The study saw NVDA on 497 of 501 mornings and EOG on 14. Only 39–43% of the largest within-industry forecast misses had a visible mention of that company.
* **Duplicate IDs are handled. Event repetition remains uncertain.** The 72-hour lexical screen flagged 130 selected headlines (0.74%) and 35 excerpts (0.20%) as repeated or closely similar. This test misses paraphrases. A report about the same underlying event should not automatically count as a second surprise.
* **The second provider is promising in a short pilot.** In 22 matched Alpha Vantage queries over four March 2026 mornings, Alpha covered 88 of 88 stock-days with a visible mention, against 39 for Massive. An older four-stock comparison favored Massive. Run a broader matched pilot before funding a full backfill.

### Could the news have warned us of a jump?

The answer depends on when the story was visible and what it actually said. All 291 stories lost before semantic routing came solely from SPY queries. The omissions included the only broad headline before an extreme jump on December 27, 2024. Separately, the existing topic screen found a broad headline on **32 of 40 one-session jump dates and 31 of 40 matched ordinary dates**. At five sessions it was 20 of 23 in each group. A broad topic by itself provides little separation.

The [release-by-release check](events/releases.csv) found an apparent reaction to CPI, PPI or jobs data by 09:00 Eastern on only 13 of 69 dates in the selected archive. Just four dates had an apparent reaction before 08:45. Three of those four had conflicting headline and description evidence. In one March 2026 case the headline reported a decline of 92,000 payrolls while the description still anticipated a gain of 55,000. Keep first releases on the official series. Flag updated or contradictory articles and record the first receipt time and version going forward. Archived publication timestamps alone do not establish historical availability.

## 5B. The event labels used in the forecasting pipeline

We compared local models against the existing GPT full-text classification on exactly matched article excerpts. The four classes are operating/financial, policy/corporate, macro/market and other. The current W17 extractor assigns soft weights, so probability error matters as well as class selection.

The [follow-up comparison](benchmark/bounded.csv) uses **50 training and 158 evaluation articles** with the same headline and up to 512 description characters for each model. The learned text classifiers use no prices, issuer tags or target identities. They keep the language model fixed, then train balanced logistic regression on a numeric summary of the text. This test followed the initial model screen and is exploratory.

| Four-group method | Macro-F1 ↑ | Accuracy ↑ | Brier error ↓ |
|---|---:|---:|---:|
| Existing FLAN W17 | 0.388 | 55.7% | 0.605 |
| Word TF-IDF with classifier | 0.489 | 66.5% | 0.605 |
| Qwen3 4B, direct compact prompt | 0.455 | 60.1% | 0.641 |
| OLMo 3 7B, direct compact prompt | 0.487 | 64.6% | 0.565 |
| OLMo 3 7B with text classifier | 0.555 | 67.1% | 0.414 |
| Qwen3 4B with text classifier | 0.620 | **72.2%** | **0.406** |
| Qwen3-Embedding-0.6B with text classifier | **0.631** | 69.0% | 0.421 |

Qwen3 4B gained **+0.232 macro-F1** over W17, with a paired 95% interval of [+0.144, +0.321] by publication date. Brier error fell by 0.199 [−0.305, −0.091]. The smaller encoder gained **+0.242 macro-F1** [+0.124, +0.373] and reduced Brier error by 0.184 [−0.283, −0.087]. Both improvements over W17 also held using simultaneous intervals within the comparison family. The two Qwen models were too close to rank reliably. The smaller model's F1 lead was 0.010 [−0.104, +0.150], and its Brier error was 0.015 higher [−0.074, +0.100].

**Speed favors the smaller encoder.** Extracting representations for 300 articles on the local RTX 3070 Ti took 2.73 seconds with the 0.6B encoder, 31.54 seconds with Qwen3 4B and 56.28 seconds with OLMo 3 7B. This measures the four-group task only, excluding model loading and classifier fitting. The instruction models used two answer orders. The encoder took just one pass. OLMo scored highest among direct four-way instruction prompts without a trained classifier, roughly matching the trained TF-IDF control.

### What improved and what did not

| Reference group | Examples | W17 correct | Qwen 4B correct | Qwen 0.6B correct |
|---|---:|---:|---:|---:|
| Operating or financial | 55 | 44 | 38 | 29 |
| Policy or corporate | 47 | 1 | 34 | 34 |
| Macro or market | 52 | 42 | 41 | 44 |
| Other | 4 | 1 | 1 | 2 |

Most of the improvement comes from policy and corporate events. Qwen3 4B raised macro precision from 73.7% to 83.7% with one fewer correct macro call. Both classifiers missed more operating and financial stories, especially the small encoder. The four “other” articles carry a quarter of the macro-F1 weight. Leaving those articles out reverses the ranking, with 0.739 for 4B and 0.697 for 0.6B versus 0.480 for W17. There is little evidence here that either model would have anticipated an unexpected systemic event. [Per-class scores](benchmark/bounded_classes.csv)

* Removing each of the 40 development dates in turn yielded macro-F1 of 0.548–0.635 for 4B, 0.536–0.650 for 0.6B and 0.529–0.616 for OLMo. Excluding related stories crossing the original partition gave 0.621 for 4B and 0.648 for 0.6B. Both outscored W17 for each publisher tested. [Training omissions](benchmark/stability.csv) · [Subsets](benchmark/subsets.csv)
* The original split interleaves dates. Training only on pre-June development articles and scoring June onward left 41 and 30 matched inputs. The 4B model scored 0.730, the encoder 0.710 and W17 0.454. Only five later examples were macro. This is a limited chronology check.
* The reference used full articles while the tested models saw descriptions. The benchmark is restricted to The Motley Fool and Benzinga. The labels measure agreement with GPT on these examples. They are neither human adjudication nor evidence of a future correlation gain.

## 5B. The four general news attributes

This is a different task on all 72 development and 228 evaluation articles. We score shock scope, seven-way event family, information status and target-versus-peer direction. The final column averages the four supported-class macro-F1 scores. The rows distinguish direct answers from learned classifiers and include a consistency check on allowed scope and direction pairs.

| Pipeline | Scope | Family | Status | Direction | Mean |
|---|---:|---:|---:|---:|---:|
| Earlier FLAN-T5-XL | .340 | .360 | .404 | .319 | .356 |
| Earlier Llama 3.1 8B | .252 | .591 | .405 | .216 | .366 |
| Earlier Qwen3 4B, direct | .230 | .296 | .164 | .259 | .237 |
| Qwen3-Embedding-0.6B, classifier and consistency | .400 | .471 | .384 | .276 | .383 |
| Qwen3 4B, new prompt and consistency | .462 | .436 | .533 | .224 | .414 |
| OLMo 3 7B, representation and consistency | .493 | .496 | .368 | .329 | .422 |
| Qwen3 4B, classifier on option scores and consistency | .436 | .575 | .417 | .342 | .442 |
| Existing minimum by field | .700 | .650 | .700 | .650 | — |

The learned Qwen result improved on FLAN by 0.086 [+0.038, +0.138] and Llama by 0.076 [+0.031, +0.120]. This is a pointwise comparison after trying alternatives. Applying the scope and direction constraint to learned scores was a follow-up to the initial readout. Its mean fell to 0.421 on the chronological 52/72 comparison, close to Llama's 0.412. The new direct Qwen prompt with the same consistency check achieved 0.455 there.

**No complete extractor cleared the existing quality requirements.** Only 26 of 228 articles named the assigned target in the supplied excerpt. Direction is particularly uncertain, with just five opposite-direction references. [Reversing answer order](benchmark/order.csv) changed the compact prompt's direction prediction on 38% of articles for Qwen3 4B and 68% for OLMo. Keep an explicit unknown direction when the excerpt gives no evidence.

Seventy-four articles carried ambiguity flags. A publisher, target and tags classifier without text scored .316. Only 35 articles were simultaneously classified as a confirmed, shared macro event. OLMo's representation classifier identified 27 of those with 37 calls. That label still says nothing about surprise or novelty.

[All general results](benchmark/general.csv) · [Paired intervals](benchmark/paired.csv) · [Four-group contrasts](benchmark/contrasts.csv) · [Macro and common-event diagnostics](benchmark/signals.csv) · [Local runtime](benchmark/runtime.csv)

## Decision for 5C

1. Retain v1 and the incumbent news pipeline as fixed controls. Use Qwen3 4B as the lead challenger, the small Qwen encoder as the inexpensive alternative and OLMo as a fully open comparison. No registered model has changed.
2. Fix the routing first. Give market-wide stories a dedicated path including SPY-only reports. Preserve explicit company and peer involvement alongside the shared event. Separate tag-only links, direct evidence and indirect exposure.
3. Label first reports, updates, previews, repeated commentary and conflicting fields on a fresh, time-ordered sample. Include companies with thin coverage, additional publishers, ordinary days and actual unscheduled shocks. Split by event and date. Learn any calibration using only earlier labels.
4. In the subsequent forecast test compare text against metadata, simple words and delayed or shuffled news. Check the frozen reference on every stock-day, including those without news. Score raw and Fisher-z error on jumps and ordinary dates, with the spring 2025 episode shown separately. The labels and models used here are too recent for a historical point-in-time replay of the full v1 period.

The [independent verification](verification.json) checked 137 file hashes, 59,160 frozen forecast rows, 260 general scores and 24 four-group comparisons. The audit and extraction study used no hosted inference, made no trades and left the quantitative benchmark and reserved holdout unchanged.
