# 5D reference construction and quality checks

The target is what a reader could infer from the available excerpt and one earlier story. Separate this from the [older full-text comparison](../labels/README.md). All reviews use the [same written protocol](PROTOCOL.md). The primary test of the language models is reserved for 5E.

## Sampling

* Use the normalized Massive archive after the three model snapshots. Exclude previously labeled 5B titles and 5A release and trace IDs from focal articles. For each New York publication period use a deterministic hash draw of 60 general articles first. Add 30 issuer examples (one text match per ticker), 10 SPY-only stories, 12 with broad headlines, 16 matching expectation language, 12 from GlobeNewswire and 20 with the highest similarity to an earlier report. Sampling checks are sequential. Count each ID, normalized title, URL, normalized headline cluster and substantive duplicate description once.
* An initial June–July evaluation window had no eligible EOG mention. Before labeling, move the date break to April. Development runs January 12–March 31 and evaluation April 12–July 26 in the 2026 archive. These are article dates. July has no forecast evaluation.
* Retrieve the strongest earlier match within seven days, requiring cosine similarity at least 0.15. Use hashed words and two-word phrases with the title counted twice. No learned vocabulary or future text enters retrieval. A prior may be an unrelated article. The cutoff excludes equal timestamps.
* Assign one blind read per article and a second blind read for 80 articles spread over dates and strata. Omit tags, stratum, assigned stock, publisher metadata, model predictions and outcomes from the packets. Reviewers are separate runs of the same AI system. Keep their original decisions. Adjudicate disagreements against the visible evidence. These are provisional labels without independent human validation.

## Checks

Report exact agreement and chance-adjusted agreement before adjudication. Give positive counts for rare classes. Retain unresolved evidence explicitly. Separate the uniform sample from the enriched cases. For the next experiment isolate likely related titles or excerpts across partitions and separate prior items previously examined in 5A or 5B. Check similarity on all paired inputs, including context. Group structurally related examples so resampling can respect dependence. A lexical screen can miss paraphrases.

Use the new labels to check how often names recovered by 5C denote a central company, how much additional market material is present and whether a keyword is enough to indicate a surprise. Restrict direct routing comparisons to identical current excerpts. Report expanded coverage separately. Preserve the [known release diagnostics](../events/README.md) as a separate stress sample. No label is used in the historical forecast panel.
