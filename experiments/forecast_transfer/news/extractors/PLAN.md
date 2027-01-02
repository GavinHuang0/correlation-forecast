# 5E. Local feature extraction on the 5D reference

Lock the comparison before scoring. Use the [existing partition](../reference/partition.csv) of 160 earlier and 133 later articles. Also report all 160 later articles, the stricter 157/125 pair, later general draws and each publisher. Do not train on 5B labels. The benchmark has already been reviewed and was used for routing diagnostics, so it remains developmental. Exclude forecasts, subsequent market moves and the 2027 holdout.

## Models and tasks

Run local FLAN-T5-XL, Qwen3 4B Instruct, OLMo 3 7B Instruct and Qwen3-Embedding 0.6B using the existing snapshots. Keep all weights fixed. Fit class-balanced logistic regression on development rows only, with C of 1 and the 5B representation scaling. Include majority or training-prior, TF-IDF, evidence-only rules and a fixed 50/50 Qwen 4B and 0.6B probability average. Assess a combined representation and structural evidence model for the targeted tasks. Compare the original W17 event scores on exactly matched available inputs separately.

* Primary article outcomes are four event groups, four levels of scope and factual status (fact, preview, opinion or unclear). Summarize by average supported-class macro-F1 across the three fields. Report accuracy and multiclass Brier error. Supplement with the 5D factual-development review flag and the presence of an explicit comparison with expectations. Do not fit a conflict model on zero positive examples.
* For central participation, score each explicit article–company pair. Compare with passing every match through and headline-only evidence. Score both positive-class and macro-F1, precision and recall. Preserve coverage when measuring the cost of abstention.
* For novelty, compare current text with its retrieved earlier report. Test N/U/R/C classification, same event versus different, and repeat versus update within genuinely related pairs. No prior means no update or repeat. Score the subset with earlier context separately. The last comparison has very few examples. Keep repeated commentary and fresh factual updates distinct.
* Fit a temperature using only chronological out-of-time predictions within development and compare with unscaled scores. Report 0.70 maximum probability as a fixed abstention sensitivity. Use the same observations for all paired comparisons. Resample related article components together for 2,000 paired draws. Treat intervals as pointwise and conditional on the labels and fits.

Prefer methods with dependable later-date performance and meaningful gains over simple controls. Document rare classes, publisher changes, useful abstentions, runtime and the limits of the labels. No promotion, trade or historical forecast fit.
