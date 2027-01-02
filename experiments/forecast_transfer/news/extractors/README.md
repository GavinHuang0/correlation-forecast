# 5E. Which news features can we extract reliably?

**Take Qwen3 4B forward for event type. Compare a fixed average of its probabilities with those from Qwen3-Embedding-0.6B for scope, factual status and company relevance.** The combination was most useful for identifying the reach of an event. Keep the 0.6B encoder as a fast control. Avoid automatically suppressing stories based on predicted repetition. Test forecast value separately in [5G](../../../../docs/forecast_roadmap.md).

[Study plan](PLAN.md) · [Primary and sensitivity results](core.csv) · [All fields](metrics.csv) · [Original FLAN comparison](matched.csv) · [Paired intervals](contrasts.csv) · [Input and result hashes](audit.json)

## Chronological comparison

We trained classifiers on 160 January–March 2026 articles. We then scored 133 April–July articles in 123 groups, excluding 27 later articles linked to development cases. The [5D reference](../reference/README.md) uses AI judgments of the same title and bounded description available to each extractor. It has four publishers and oversamples difficult cases. The reference has no independent human verification. Its labels and the sampling diagnostics were available during research design. These estimates describe agreement with those judgments.

The first three columns report macro-F1 across classes present in the later labels. The last three are averages across the same three tasks. Higher F1 and accuracy are better. Lower multiclass Brier error is better. All models in the table use the same 133 articles.

| Input to classifier | Event | Scope | Factual status | Mean F1 | Accuracy | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Development frequencies | .168 | .164 | .244 | .192 | .524 | .632 |
| TF-IDF words and word pairs | .708 | .539 | .534 | .594 | .762 | .444 |
| FLAN-T5-XL | .679 | .596 | .547 | .607 | .739 | .409 |
| OLMo 3 7B Instruct | .672 | .542 | .573 | .595 | .759 | .335 |
| Qwen3-Embedding-0.6B | .664 | .627 | .554 | .615 | .787 | .301 |
| Qwen3 4B Instruct | **.817** | .597 | .534 | .649 | .787 | .331 |
| Equal Qwen probability average | .764 | **.693** | **.582** | **.680** | **.835** | **.266** |

The average gained **.072** mean F1 over the refitted FLAN classifier (paired 95% interval **+.019 to +.128**) and **.086** over TF-IDF (+.043 to +.130). Its .030 lead over Qwen3 4B alone was uncertain (−.002 to +.059). The difference was clearest on scope (+.096, +.041 to +.157). For event type alone, Qwen3 4B gained .109 over TF-IDF (+.010 to +.218). These are 2,000 paired bootstrap draws of related article groups, with fixed fits and labels. Intervals are pointwise across many comparisons.

**Original extractor.** Only 77 of the 133 excerpts had a unique identical match in the existing W17 archive. On those same inputs, event macro-F1 rose from **.468** for archived FLAN to **.839** for the supervised Qwen3 4B classifier (gain .371, +.219 to +.523). Accuracy rose from .688 to .883. Brier error fell from .501 to .214. A new classifier on FLAN representations alone reached .666 F1, and directly prompting Qwen3 4B reached .615. Both the representation and training on the new reference matter. The archived scores retained their original calibration.

**Sensitivity.** On the stricter 157/125 split the Qwen average scored .688. On the 50 general draws left in the primary sample it scored .680. Including all 160 later articles raised the estimate to .729 while allowing cross-period connections. By publisher the average ranged from .583 on 29 GlobeNewswire stories and .612 on 23 Benzinga stories to .700 on 27 Investing.com and .819 on 54 Motley Fool stories. Class coverage and case mix differ across these small groups. The average did not lead on every publisher.

## Which features merit a forecast test?

* **Company involvement.** Among 95 explicit article–company pairs, 71 were central. Passing through every mention gave 74.7% precision. A headline rule gave 88.2% precision and 63.4% recall. The Qwen average identified 67 of 71 central pairs with 12 false positives (84.8% precision, 94.4% recall). The 4B classifier alone identified 58 with six false positives (90.6% precision, 81.7% recall). Adding headline presence, first mention position, frequency and candidate count raised 4B macro-F1 only from .757 to .762. Weight mentions by estimated relevance and retain the simpler rules as controls.
* **Scope and facts.** The Qwen average identified 26 of 30 broad-market cases without a false market call, and 74 of 77 facts with 12 false positives in the multiclass results. A factual report can describe an observed market move. It does not establish a new shock. The average missed all four previews. Only four previews were available for training. Use a broad factual score and avoid a dedicated preview feature.
* **Repetition.** Of 109 current and earlier report pairs, 29 concerned the same event. The 4B classifier detected 24 of those with six false positives (positive F1 .814). The harder task was separating 16 repeats from 13 updates. The Qwen average's three-way classifier correctly identified zero repeats. The direct 4B prompt identified eight of 16 at the binary repeat threshold (F1 .552). A rule fitted to similarity and time reached .774 repeat F1 only when given the 29 true links in advance. The development set had five repeats. Preserve deterministic duplicate checks and collect more labels for updates and repeated events.
* **Expectations and review.** The average detected nine of 16 explicit comparisons with expectations, with nine false positives. Such comparisons can include in-line results or a different company. A separate classifier identified 43 of 50 stories flagged for review with 20 false positives. We left conflicts unmodeled because the development sample had none. Three appeared later.
* **Confidence.** A fixed .70 maximum probability threshold raised event accuracy of the average from 80.5% to 90.7% on the 97 retained articles. It discarded 36. For scope, accuracy rose to 92.5% on only 80 of 133. The blended mean Brier error was .263 before temperature scaling and .266 after it. For Qwen3 4B it was .310 before and .331 after. Keep unscaled probabilities in the next comparison and include a confidence sensitivity.

[Per-class counts](breakdown.csv) · [Binary and conditional tasks](secondary.csv) · [Abstention costs](abstention.csv) · [Primary probabilities](probabilities.csv) · [Class meanings](../reference/PROTOCOL.md)

## Method and reproduction

The [input builder](../../../../scripts/news5e_prepare.py) made 320 article examples, 253 explicit company pairs and 261 current/earlier pairs from the 5D text. Only the pair task includes earlier text and timestamps. The [inference script](../../../../scripts/news5e_infer.py) checked the local snapshots and kept the weights fixed. For generative models we tested both orders of the answer choices. Direct prompts cover event, involvement and the three-way relationship. The 4B model chose the same event category under both orders only 73.75% of the time.

The [classifiers](../../../../scripts/news5e_fit.py) used balanced logistic regression with C = 1. We centered dense representations on training examples and normalized them to length √24. TF-IDF vocabulary, standardization and classifier fitting used earlier rows only. A novelty model also used the preceding excerpt when available, with repeat and update probabilities set to zero without it. The average combines unscaled probabilities equally. Temperatures minimized Brier error on rolling February and March predictions with shared groups purged from training. The [fold table](folds.csv) records the dates, counts and overlap checks. The [scorer](../../../../scripts/news5e_score.py) saves predictions and uses seed 5105.

Across all three tasks, inference on the local RTX 3070 Ti took 7.6 seconds for the encoder, 54.4 for FLAN, 102.5 for Qwen3 4B and 185.3 for OLMo, excluding verification and loading. [Runtime details](runtime.csv) include batches' token lengths, peak memory, snapshot revisions and answer-order agreement. No external model API was used.

Run from the project root with the [5B model caches](../METHOD.md), original W17 outputs and [5D inputs](../reference/README.md#reproduction). Raw text, model weights and hidden states stay local. The final verification step requires the [5F files](../providers/README.md#reproduction) as well.

~~~powershell
$cpu = ".\.venv-training\Scripts\python.exe"
$gpu = ".\.venv-llama31\Scripts\python.exe"
& $cpu -m scripts.news5e_prepare
& $gpu -m scripts.news5e_infer emb --batch 12
& $gpu -m scripts.news5e_infer qwen --batch 8
& $gpu -m scripts.news5e_infer olmo --batch 5
& $gpu -m scripts.news5e_infer flan --batch 3
& $cpu -m scripts.news5e_fit
& $cpu -m scripts.news5e_score
& $cpu -m scripts.news5ef_verify
~~~

These classifiers use labels created after the historical forecast dates. Applying them to the full historical grid will measure retrospective feature potential. A prospective test must log the actual model, labels and news versions available at each cutoff. This study did not fit a correlation forecast, change the registry or access the 2027 holdout.
