# Training width using the current model families

This sensitivity check repeats the [learning-curve study](../PLAN.md) with the [native base estimators](../native/README.md), using all available history for widths two, four and six. Test dates run from July 2024 through June 2026 in four chronological half-years. The one-session model blends Elastic Net with XGBoost. The five-session model is Lasso. Both have the same inputs, controls and tuning as their native all-history counterpart. Here we evaluate underlying base forecasts before any earnings or later error calibration.

## Design

- A fixed random [order](order.csv) within each industry uses seed 16421. Six cyclic rotations each take the first two or first four companies per industry. Within each draw the two-name set is nested inside the four-name set. The six-name reference uses the archived all-history model from the same native study.
- Training, hyperparameter selection on the prior validation half and final refitting use only the selected stocks' eligible rows. The pooled model uses the selected stocks across all industries. Each separate model uses only selected stocks in its industry. Partial forecasts give 25% weight to the separate estimate and 75% to pooled in Fisher z.
- Each draw evaluates the same names used for fitting on later dates. Each stock-date appears exactly twice at width two, four times at width four, and once at width six. Its squared losses are averaged over those opportunities. No averaging of predictions across draws enters the scores. Each target therefore has equal stock-date weights at every width. The ETF, five-peer LOO basket and sector inputs are unchanged, including data from the other stocks.
- The 501 one-session and 485 five-session origins per stock match the scorecard. Each earlier label must be complete before the next partition begins. Boundaries and tuning parameters are logged per fit. The [scores](scores.csv) include paired ten- and twenty-date block intervals resampled within each half, conditional on the sampled groups and fitted models. These six rotations are a sensitivity check. They cover fewer combinations than the balanced ridge grid, so their intervals cannot represent all possible stock groupings.

## Results

Entries show percentage reductions in mean squared error. Positive means lower error at the larger width. The first two sets of columns compare Fisher z errors. The next column checks the separate model on raw correlations. The final column compares the separate model with pooled at the same six-name width using Fisher z.

| Sessions and target | Pooled 2→6 | Partial 2→6 | Separate 2→6 | Pooled 4→6 | Partial 4→6 | Separate 4→6 | Separate 2→6 raw | Separate vs pooled at 6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 ETF | +0.25 | +0.08 | +0.41 | +0.02 | +0.02 | +0.25 | -0.26 | +0.71 |
| 1 LOO | +0.07 | +0.05 | +1.05 | -0.14 | -0.11 | +0.25 | +0.54 | +0.67 |
| 5 ETF | -0.04 | -0.13 | +1.19 | -0.23 | -0.24 | +0.33 | +1.34 | +2.84 |
| 5 LOO | +0.68 | +0.38 | +1.26 | +0.17 | +0.15 | +0.26 | +1.09 | +2.56 |

The separate fits gained the most from adding stocks. For one-session LOO and five-session ETF, six names beat two in every half-year on Fisher z. Their respective pointwise 95% intervals were +0.54 to +1.94% and +0.63 to +1.99% using ten-date blocks. For five-session LOO the interval was wider at −0.02 to +2.79%. One-session ETF showed the least evidence of a benefit and its raw error increased.

Going from four to six produced smaller gains for the independent models. Only the one-session LOO interval excluded zero on Fisher z (+0.04 to +0.59%). Five-session ETF pooled and partial fits both worsened slightly on this step. These comparisons cannot establish the benefit of expanding past six, or how much of each gain survives forecast calibration.

## Reproduction

From the repository root, use the existing v2 panel, short-history features and the native all-history forecast files. The [script](../../../../scripts/learning_width.py) writes the fits, losses, scores and [file hashes](audit.json). Use the optional `--score-only` switch to recompute the scores from saved loss panels.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.learning_width
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_learning_width.py'
```
