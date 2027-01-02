# 5B. What can the existing article benchmark measure?

**Use all 228 evaluation articles to compare extraction pipelines.** The labels measure agreement with a full-text GPT reference on two publishers. Tracking the source, target and ticker tags alone already produces 0.316 mean macro-F1. A more accurate extractor must still demonstrate that it detects new information in time for a forecast.

[Article split and input diagnostics](splits.csv) · [Publisher coverage](coverage.csv) · [Label counts](support.csv) · [Evidence overlap](evidence.csv) · [Metadata controls](shortcuts.csv) · [Input and result hashes](audit.json)

## Sampling and dates

The [original provider study](../../../news_provider_fulltext/v1_0/README.md) assigned ten distinct articles per target across the 30 stocks. Full-body retrieval and a description were required. Of 7,017 provider records after the March 1 cutoff in that comparison, 1,840 lacked a usable description and 4,778 had no full-text match. This left 399 eligible articles, of which 300 were assigned. The two publishers are a selected subset of the wider historical feed.

| Diagnostic | Development | Evaluation |
|---|---:|---:|
| Articles | 72 | 228 |
| UTC publication dates | 53 | 107 |
| The Motley Fool / Benzinga | 53 / 19 | 151 / 77 |
| Assigned ticker in vendor tags | 15 | 58 |
| Assigned name or ticker visible in headline and description | 4 | 26 |
| Assigned target or peer visible | 35 | 112 |
| Assigned ticker visible in article body | 15 | 59 |
| Description longer than 512 characters | 13 | 33 |
| Reference flagged for ambiguity | 29 | 74 |
| Articles on dates also in the other partition | 55 | 84 |
| Articles in text clusters spanning both partitions | 3 | 3 |

The original split uses a deterministic order within ticker. Development and evaluation both start March 1, 2026. Just three evaluation articles occur on UTC dates later than the final development date of July 23. Of 228 evaluation articles, 34 appear in July and all 34 are from The Motley Fool. These are article-level extraction tests only. The quantitative evaluation ends June 30.

The chronological sensitivity trains only on the 52 existing development documents dated before June and scores only the 72 original evaluation documents from June onward. It never exchanges membership between development and evaluation. The later sample includes 61 Motley Fool and 11 Benzinga articles. The date split also changes the publisher and label mix. Results across these two samples are imperfect measures of time stability.

There are no identical titles, title-description pairs or complete bodies. A lexical check produced 290 clusters, all singletons or pairs. We used cosine similarity of word unigram and bigram TF-IDF with English stop words removed, separately for titles and for headlines with descriptions. We link pairs within seven UTC days at 0.35 title or 0.20 combined similarity, and pairs at any distance at 0.70 or 0.65 respectively. Connected components define the cluster column. This is a diagnostic heuristic. Repeated headline templates can link distinct events and differently worded reporting on the same event can escape it. For uncertainty around a market shock consider resampling paired publication dates as well. No cluster features feed the classifiers.

## Reference quality and evidence

The [annotation instructions](../../../news_provider_fulltext/v1_0/GPT_SILVER_PROTOCOL.md) gave GPT-5.6 Sol a headline, complete reconstructed article and target metadata. The description models can also see provider tickers, which the annotator did not receive. The 300 article IDs, targets, source titles, labels, partitions and evidence hashes reconcile. All scope and direction labels respect the required hierarchy. The 1,013 nonempty quotations are present in the full source. These checks establish traceability. They do not independently verify the interpretations.

Median evaluation lengths were 451 characters for the description and 3,387 for the body. Applying the narrower 512-character cap to the descriptions did not change the target mention counts. Visibility uses the project's [static alias and ticker rules](../../../../scripts/build_v2_deterministic_news_features.py) without adding vendor tags. A visible mention can be incidental and an absent assigned ticker can still be affected by another firm's actions.

| Field | Evaluation rows with a quote | Quote reproduced exactly in headline or description | Mean fraction of quote terms retained |
|---|---:|---:|---:|
| Shock scope | 211 | 6 | 45.0% |
| Event family | 220 | 8 | 50.4% |
| Information status | 227 | 2 | 44.3% |
| Directional alignment | 117 | 4 | 41.4% |

Term overlap uses distinct lowercased word tokens after removing English stop words. Exact quotes are uncommon in summaries, which frequently paraphrase. These statistics measure lexical overlap only. A summary can express the same fact using different words.

The abstained flag represents an annotation with an ambiguity explanation. Every flagged record still has labels. Removing the flagged evaluation rows loses every unclear-scope and other-or-unclear event-family example, which changes the set of classes contributing to macro-F1. Support is uneven even on all 228 examples. Only one information-status example is unclear, with zero in development. Five evaluation cases are opposite-direction, with one in development.

Of 70 macro/market evaluation labels, 43 are confirmed, 20 are opinion or rumor and seven are anticipated. **Only 35 are simultaneously classified as macro/market, common and confirmed.** Even this combination does not establish novelty, surprise, time of the original event or a market-wide correlation jump. Macro/market prevalence differs sharply across publishers, at 40/77 for Benzinga and 30/151 for The Motley Fool.

## How far can metadata alone go?

The controls use no headlines, descriptions, bodies, article dates, IDs or prices as predictors. Each field gets a separate class-balanced logistic regression with C = 1, training vocabulary only and no parameter search. The tags control sees assigned ticker, industry, flags for individual provider tickers, target tag presence, number of tagged peers and log one plus total unique tags. The combined control adds publisher. The majority rule predicts the most common development label per field. Each score averages supported-class macro-F1 over the four fields.

| Control | Original 72 / 228 | Chronological 52 / 72 |
|---|---:|---:|
| Majority | 0.132 | 0.145 |
| Publisher only | 0.129 | 0.119 |
| Target and ticker tags | 0.306 | 0.277 |
| Publisher, target and ticker tags | **0.316** | **0.291** |

On the original evaluation articles the combined control scores 0.366 on scope, 0.246 on event family, 0.303 on status and 0.347 on alignment. Provider tags and the benchmark assignment procedure can encode useful information. A comparison with this control helps separate gains from textual content and metadata. The [per-article predictions](shortcut_predictions.csv) support paired comparison.

## Additional labeled data

The [earlier Alpha Vantage benchmark](../../../../annotations/README.md) has 300 different GPT-labeled articles from 132 sources in 2024. It can support a retrospective cross-provider stress test, with potential pretraining exposure for more recent model releases and a different labeling protocol. Its coarse labels derive from its own fine labels, so the two sets are one reference. Only one of the new 300 articles had an Alpha summary match. The [length-stratified 200-article Massive sample](../../../flan_t5_xl/length_stratified_massive_v1/README.md) lacks independent labels. The local R70 directory contains preflight records only.

A stronger independent benchmark would separately label what the visible excerpt establishes, which firms are directly affected, and whether it is the first report of an unscheduled event. Include fresh dates and more publishers. Keep a random sample of ordinary news alongside a separately scored oversample of market-wide events. Lock the article window and keep related event clusters together before collecting evaluation labels.

## Reproduction

Run the [audit](../../../../scripts/news5_labels.py) from the project root with the existing local benchmark, original annotation batches and silver outputs. None of the generated tables export article text, quotations or URLs.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.news5_labels
.\.venv-training\Scripts\python.exe -m unittest tests.test_news5_labels
~~~
