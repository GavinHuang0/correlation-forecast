# Correlation forecast research roadmap

The [research summary](forecast_progress.md) covers the earnings calendar, calibration, training history, overnight shocks, macro releases, quantitative selection and the 5A–5B news audit. The main open question is whether a timely account of a new event can reduce the large errors when correlations jump together.

## Reference for all tests

Keep the [four v1 forecasts](../experiments/forecast_transfer/selection/frozen/v1/manifest.json) fixed. Evaluate the same 30 stocks against their industry ETF and leave-one-out peer basket at one and five sessions. Preserve the 09:00 New York cutoff, days without news and the 2027 holdout. Historical publication times give only an upper bound on available coverage when first receipt and earlier versions are unknown.

## News experiments

| Stage | Status | Question and decision |
|---|---|---|
| [5A](../experiments/forecast_transfer/news/coverage/README.md) | Complete | Can the extractor see the relevant event? Company mentions are scarce and uneven. Check event timing independently of topic labels. |
| [5B](../experiments/forecast_transfer/news/README.md) | Complete | Can local models classify articles better? Advance Qwen3 4B for event probabilities and the 0.6B encoder for speed. Retain FLAN and simple text controls. |
| 5C | Next | Restore SPY-only stories and preserve company and peer evidence in shared articles. Reconcile counts to the old router, avoid duplicate weights and measure coverage on both grids. |
| 5D | Next | Build a broader, time-ordered reference for novelty, surprise, materiality and repetition. Include previews, conflicts and unknowns. Preserve the evidence for each decision and isolate related stories across splits. |
| 5E | Planned | Compare extraction methods on fresh labels. Fit and calibrate using earlier evidence only. Report per-class performance, probability error and sensitivity to publisher, industry and missing evidence. |
| 5F | Planned | Compare complementary free feeds on matched dates and stocks, including thinly covered names. Measure timely additional evidence after deduplication before considering a large backfill. |
| 5G | Planned | Test the incremental forecast value of the surviving features on all four matched panels. Compare against metadata, simple words, delayed articles, shuffled dates and wrong-company controls. |

## Decision criteria

1. Validate article attribution and timestamps before using an article as evidence. Keep provider tags, direct text and indirect exposure distinct. Retain uncertain and conflicting reports for audit. Never infer surprise from the subsequent price move.
2. Keep reference judgments independent of the extractors under evaluation. Separate human review, rules and model-assisted labels. Log disagreements. Do not count a repeated story as a fresh shock.
3. Measure paired changes in Fisher-z and raw correlation error, including uncertainty across dates and sensitivity to overlapping horizons. Show ordinary mornings, earnings, market jumps and the spring 2025 episode separately. Check whether effects survive removing a major episode.
4. Document which model weights, labels and article versions were available at each date. Treat retrospective analyses as development evidence. Require prospective confirmation before a registry change.

[Trading remains paused](trading_checkpoint.md). Keep its independent evaluation separate from the forecast experiments.
