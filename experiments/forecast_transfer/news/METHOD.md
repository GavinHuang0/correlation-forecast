# 5A and 5B methods and reproduction

[Study plan](PLAN.md) · [Coverage](coverage/README.md) · [Event and timing audit](events/README.md) · [Label audit](labels/README.md)

## Data boundaries

The news audit uses all available query copies for integrity checks and the four [v1 forecast grids](../selection/README.md) for the July 2024 through June 2026 coverage comparison. A stock-day is a distinct stock and forecast origin. A mention is a match to the project's static rule in the exact text presented to the model. Absence of that match can reflect an indirect effect or a reference in the full body. All timings derive from archived publication fields. No measurements identify the first provider receipt or the version that existed at the original cutoff.

The extraction screen separately uses the 300-article Massive-description benchmark and existing full-text GPT labels. Its March–July 2026 texts include 34 July evaluation examples. These articles measure classification quality only. We never join those later labels to historical v1 forecast outcomes. The reserved 2027 evaluation and production forecasts are outside this research.

## Models and prompts

The original [Qwen comparison](../../forecast_review/qwen/README.md) supplies the starting scores. New neural inference uses the local RTX 3070 Ti. All model inputs remain local. The following snapshots predate the March articles.

| Model | Snapshot and purpose |
|---|---|
| [AI2 OLMo 3 7B Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct/tree/096bb5469fe34348bc88d851a69edb3bf6f40df4) | January 5, 2026 revision. The [OLMo project](https://allenai.org/blog/olmo3) publishes weights, training recipes and training data. This is the fully open challenger. |
| [Qwen3 4B Instruct 2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) | September 17, 2025 revision. Reuse the earlier original-prompt outputs and extract new scores and representations. |
| [Qwen3 Embedding 0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/c54f2e6e80b2d7b7de06f51cec4959f6b3e03418) | June 20, 2025 revision. Smaller text encoder as a cost control. |

All three publish Apache 2.0 weights. The downloadable Qwen weights are sufficient for local inference. The [previous FLAN and Llama comparison](../../news_provider_fulltext/v1_0/README.md) includes different prompts and gates. Cached Llama requires its own access terms. No commercial inference API or additional paid news source enters the screen.

For the two instruction models the [extractor](../../../scripts/news5_extract.py) uses 4-bit NF4 weights, BF16 computation and local chat templates. Each question is asked in canonical and reversed option order. We collect the next-token logits for the allowed option letters, apply a softmax across those letters, restore class order and average the two vectors. The probabilities are relative to that answer set. The input has no silver labels, development examples, prices or forecast outcomes. No free-form generation or remote code is required.

The original and compact general prompts differ in multiple ways. Original includes provider ticker tags and full field definitions. Compact places the text first, removes provider tags, retains target and peer context, and uses concrete questions about the main driver, confirmation and direction. The change measures an entire prompt design. The four-group prompt in both versions uses only the headline and first 512 description characters. Both instruction models process all five tasks on every article. The [smaller encoder](../../../scripts/news5_embedding.py) takes only this bounded text, pools its last non-padding state and normalizes it.

## Two distinct tests

**General extraction.** [General scores](benchmark/general.csv) use the original 72 development and 228 evaluation articles. The score is the mean of macro-F1 across shock scope, seven-way event family, information status and directional alignment. Only classes present in the reference contribute to each field's macro-F1. An invalid prediction or abstention receives no correct credit. We retained all ambiguous references. The unflagged sensitivity has 154 articles and fewer supported classes.

* original and compact are direct classifications. joint enforces the [scope and direction protocol](../../news_provider_fulltext/v1_0/GPT_SILVER_PROTOCOL.md) by maximizing the product of the two probabilities over legal pairs.
* readout trains a separate balanced logistic regression for each field on all five tasks' log scores. Take logs with a floor of 1e−8, average across orders, concatenate, then standardize on development rows. C is 1. The probe trains the same type of classifier on a single news representation. For instruction models we average the last hidden states of both compact four-group prompts. These vectors never see target or peer metadata. For each training partition we subtract the training mean, normalize to unit length and multiply by the square root of 24, the number of possible answers across the five questions. The individual field classifiers can violate scope and direction constraints. The violations field counts impossible pairs among rows with both predictions.
* The TF-IDF benchmark uses words and sublinear term frequency on headline and description with a development-only vocabulary. [Metadata-only controls](labels/shortcuts.csv) quantify what the source and tags predict without text.
* [Paired comparisons](benchmark/paired.csv) and [derived event flags](benchmark/signals.csv) are descriptive. The 35 examples labeled common, confirmed and macro are a proxy for broad factual reporting. They do not establish that a shock was unanticipated, novel or investable.

**Four operating event groups.** Only an exact unique headline and bounded description match to the existing W17 ledger qualifies. The reference collapses earnings, product and supply into operating/financial and legal and corporate news into policy/corporate. Macro and other remain separate. The [original screen](benchmark/groups.csv) distinguishes direct four-way output from a seven-way classification collapsed after prediction. The latter can use longer input or target context.

The [follow-up](benchmark/bounded.csv) isolates the actual four-way task. It excludes that additional context, trains only on the 50 matching development articles and compares against W17 on the 158 identical evaluation inputs. For each instruction model we compare direct scores, a temperature adjustment chosen by development log loss from 0.5, 1, 2, 4 and 8, a regression on log scores and a regression on frozen text representations. Temperature changes confidence while preserving class order. The encoder and a second TF-IDF control use the same text limit. All readouts use balanced logistic regression with C = 1. Brier score is the mean sum of squared errors against a one-hot class vector. Smaller is better.

The 50-article readouts are saved under outputs/forecast_transfer/news/probes as local research files. The [prediction function](../../../scripts/news5_stability.py) replays a head from its center, normalization scale, coefficients and intercept. It requires the identical checkpoint, prompt, pooling and preprocessing. The head includes training article IDs and the last training date. Its scores cannot be treated as historical as-of features for earlier dates.

## Reliability checks

* [Day-clustered intervals](benchmark/contrasts.csv) resample UTC publication dates with all same-day articles together, 2,000 times with seed 5102. The paired pointwise 95% percentile intervals condition on fitted classifiers. The simultaneous intervals apply a maximum standardized deviation within each four-group comparison family and metric. They do not cover every research choice.
* The general chronological check uses 52 pre-June development articles and 72 June–July evaluation articles. For the exact W17 task this becomes 41 and 30. The latter includes only five macro cases. Each fit recomputes preprocessing without the later articles. It is a small sensitivity on previously reviewed cases.
* The [training omissions](benchmark/stability.csv) refit the text heads after excluding each development date, scoring on the same 158 inputs. [Subsets](benchmark/subsets.csv) break down results by publisher, reference ambiguity, related text and visible names. The exploratory checks arose during the screen, so fresh labels are needed for confirmation.

## Reproduce

Use the existing local news caches, assignment ledgers, full-text reference labels, previous article outputs, macro release ledger and v1 benchmark files. The scripts read no live trading outcomes. The original Qwen snapshot is already cached under outputs/forecast_review. Download only missing public weights. The embedding download uses its own local folder. All article processing is offline.

~~~powershell
$cpu = ".\.venv-training\Scripts\python.exe"
$gpu = ".\.venv-llama31\Scripts\python.exe"
& $cpu -m scripts.news5_coverage
& $cpu -m scripts.news5_events
& $cpu -m scripts.news5_labels

$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DOWNLOAD_TIMEOUT = "120"
& $gpu -m scripts.news5_weights --fetch
& $gpu -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-0.6B',revision='c54f2e6e80b2d7b7de06f51cec4959f6b3e03418',local_dir='outputs/forecast_transfer/news/weights/emb',allow_patterns=['*.safetensors','*.json','*.jinja','merges.txt','LICENSE*'],token=False,max_workers=3)"
$env:HF_HUB_OFFLINE = "1"
& $gpu -m scripts.news5_extract qwen --batch 8
& $gpu -m scripts.news5_extract olmo --batch 6
& $gpu -m scripts.news5_embedding
& $cpu -m scripts.news5_score
& $cpu -m scripts.news5_group_check
& $cpu -m scripts.news5_stability
& $cpu -m scripts.news5_verify
& $cpu -m unittest discover -s tests -p "test_news5*.py"
~~~

With local snapshots use scripts.news5_weights without --fetch. With saved extraction ledgers and features the three CPU scoring steps suffice to reproduce the comparisons. The [verification program](../../../scripts/news5_verify.py) checks IDs, source hashes, scores, stored readouts and the frozen quantitative reference.
