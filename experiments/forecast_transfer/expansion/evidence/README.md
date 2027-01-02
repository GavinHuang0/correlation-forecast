# Scoring the training-only expansion

The [scoring script](../../../../scripts/expansion_evidence.py) compares each model on exactly the same 30 stocks as the [earlier experiment](../../learning/README.md). The [audit](audit.json) records the input hashes, row counts, dates and earnings protection counts. Reproduce from the repository root with `.\.venv-training\Scripts\python.exe -m scripts.expansion_evidence` after generating all four final forecast files.

## Reading the files

- [Scores](scores.csv) report percentage reductions in mean squared error. Positive values favor the model over the reference. The calculation is `100 × (1 − model MSE / reference MSE)`. The four fold columns are half-year gains from 2024 H2 through 2026 H1. Wins count positive gains. Stock and industry counts compare each group's pooled loss over all dates.
- [Metrics](metrics.csv) report MSE, RMSE, mean error (prediction minus observation) and mean absolute error. The `z` scale uses Fisher-transformed correlations. On the `rho` scale each forecast is converted back to correlation before computing errors.
- [Segment results](segments.csv) repeat the comparisons by industry, stock, earnings status, broad correlation jumps, exclusions and five-session starting offset. The ordinary subset excludes all protected earnings rows. Event and post are narrower flags and need not exhaust the protected subset. Excluding 7 April 2025 removes every window containing that session. These are descriptive splits, with no model refitting or retuning.

## Comparisons

Both the underlying forecasts (`base`) and the corrected forecasts (`final`) are scored. The digits in each model name give the number of training stocks per industry. Partial fits blend 75% pooled with 25% industry forecasts in Fisher z before corrections. For width eight, the two complementary sets of additional stocks are scored independently. The combined width-eight MSE is the mean of their squared losses on each stock-date, and RMSE is its square root. This represents average performance across the two configurations without creating an ensemble.

| Family | Question |
|---|---|
| `width` | How do eight and ten training stocks perform versus six under the same fitting procedure? |
| `composition` | How does each eight-stock selection perform on its own versus six? |
| `increment` | How do ten stocks compare with the average of the two eight-stock selections? |
| `fixed` | How do ten stocks compare with six when both use the six-stock hyperparameters? |
| `tuning` | Does retuning on ten stocks help relative to the same ten stocks with six-stock hyperparameters (`10fixed`)? |
| `pooling` | How does changing the industry share affect performance at the same training width? |
| `vs_blend` | Do wider pooled or separate models outperform the six-stock blend? |
| `prior` | Does the model improve on the archived 25% industry blend with independent industry tuning? |

The previous one-session reference uses the wider tuning search from the [industry study](../../industry/README.md). Its five-session counterpart matches the six-stock control. Use `width` to evaluate the full effect of expansion, including validation choices. Use `fixed` to isolate the effect of fitting with additional labels while keeping those choices fixed.

## Uncertainty

All intervals use paired moving blocks of forecast dates within each half-year, keeping all 30 stocks together. The 2,000 resamples share the same dates across candidates. The intervals are conditional on the forecast fits and selected companies.

- `lo` and `hi` give pointwise 95% bounds with ten-date blocks. `lo20` and `hi20` repeat the calculation using twenty-date blocks.
- `sim_lo` and `sim_hi` give approximate simultaneous 95% bounds for the two width comparisons at the same target, model type, stage and scale. They use maximum standardized bootstrap deviations.
- `four_lo` and `four_hi` use a Bonferroni adjustment over the four forecasts for a fixed comparison, stage and scale. No adjustment covers every exploratory comparison.
