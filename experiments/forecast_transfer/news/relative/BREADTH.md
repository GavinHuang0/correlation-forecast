# 5H.2. How widely does an event reach?

The [breadth calculation](../../../../scripts/news5h_breadth.py) uses each morning's visible links between selected news excerpts and companies. The caller enforces the forecast cutoff, [5G exclusions](../forecast/FEATURES.md) and [duplicate screen](../forecast/filters/README.md) first. Each date, excerpt and stock combination occurs once. Market-only stories create no new company links. All counts refer to the 30-stock universe in the selected excerpts. A company mentioned in passing can still qualify.

## Seven measures

Each score is bounded between zero and one. The first three are common to every stock on that morning. The remaining four depend on the target and its five other industry members. A stock with no direct coverage still receives the common and peer measures.

| Column | Direct name matching | Classifier-weighted version |
|---|---|---|
| `firms` | Share of 30 companies named | Average across stocks of the strongest central involvement score per stock |
| `sectors` | Share of five industries represented | Average across industries of the strongest involvement score per industry |
| `across` | Share of industries appearing in a report with another industry | For each industry take the strongest link to a different industry within one report, then average across industries |
| `peers` | Share of the target's five peers named | Average of the five peers' strongest involvement scores, always excluding the target |
| `isolated` | At least one excerpt names the target alone | Strongest target involvement among those excerpts |
| `shared` | Share of peers named alongside the target in a report | For each peer take its strongest same-report link to the target, then average across peers |
| `separate` | Share of peers with separate coverage of the peer and the target | For each peer take its strongest separate-report link to the target, weighted by similarity of event categories, then average across peers |

For the direct design, every explicit link has weight one. For the learned designs, each link uses the classifier's central involvement score. Two companies' link strength is the product of their respective weights. A missing link contributes zero. Taking a maximum per company or pair limits the influence of repeated reports. More stories can still raise that maximum.

The separate-report calculation requires one excerpt naming the target without the peer and another naming the peer without the target. Two reports that both name both companies cannot satisfy that test by themselves. A pair can meet both the shared and separate criteria through different stories. These are distinct predictors.

For learned separate-report scores, multiply the two involvement scores by the dot product of the two articles' operating/financial, policy/corporate and macro/market probabilities. The other/unclear category gives no credit. A common subject category can arise from unrelated events. The result is a similarity measure and does not establish independent corroboration, causal impact or the direction of a shock.

## Primary input checks

The 09:00 sample after the 72-hour screen has 12,697 explicit company links across 10,299 distinct excerpts with at least one visible matched issuer. Over the 501 mornings, the median number of named companies was 10, with a range of 2 to 23. All five industries appeared on 206 mornings. At least one story spanned industries on 223 mornings.

Of 15,030 stock-days, 11,866 had at least one named peer, 4,088 had a target-only story, 2,280 shared a report with a peer and 4,458 met the separate-report criterion. These groups overlap. The [tests](../../../../tests/test_news5h_breadth.py) check repeated mentions, shared and isolated coverage, the peer denominator, event matching, empty days and date isolation.
