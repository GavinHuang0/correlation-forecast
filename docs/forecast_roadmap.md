# Correlation forecast research roadmap

The [research summary](forecast_progress.md) covers the earnings calendar, calibration, training history, overnight shocks, macro releases, quantitative selection and the news studies through 5D. The main open question is whether a timely account of a new event can reduce the large errors when correlations jump together.

## Reference for all tests

Keep the [four v1 forecasts](../experiments/forecast_transfer/selection/frozen/v1/manifest.json) fixed. Evaluate the same 30 stocks against their industry ETF and leave-one-out peer basket at one and five sessions. Preserve the 09:00 New York cutoff, days without news and the 2027 holdout. Historical publication times give only an upper bound on available coverage when first receipt and earlier versions are unknown.

## News experiments

| Stage | Status | Question and decision |
|---|---|---|
| [5A](../experiments/forecast_transfer/news/coverage/README.md) | Complete | Can the extractor see the relevant event? Company mentions are scarce and uneven. Check event timing independently of topic labels. |
| [5B](../experiments/forecast_transfer/news/README.md) | Complete | Can local models classify articles better? Advance Qwen3 4B for event probabilities and the 0.6B encoder for speed. Retain FLAN and simple text controls. |
| [5C](../experiments/forecast_transfer/news/routing/README.md) | Complete | Retain named company and peer evidence within shared stories and a separate SPY review queue. Keep the original cap as the main comparison. |
| [5D](../experiments/forecast_transfer/news/reference/README.md) | Complete | Use the new 320-article chronological reference and separate release cases. Keep novelty conditional on earlier reports. Materiality needs further review. |
| 5E | Next | Refit Qwen3 4B and the 0.6B encoder on earlier labels only. Compare FLAN, OLMo and simple controls on the [locked partition](../experiments/forecast_transfer/news/reference/partition.csv). Test central company involvement, event type, status, scope and repetition. Report per-class performance, probability error, abstention and publisher sensitivity. |
| 5F | Planned | Compare complementary free feeds on matched dates and stocks, including thinly covered names. Measure timely additional evidence after deduplication before considering a large backfill. |
| 5G | Planned | Test the incremental forecast value of the surviving features on all four matched panels. Compare against metadata, simple words, delayed articles, shuffled dates and wrong-company controls. |

## Decision criteria

1. Validate article attribution and timestamps before using an article as evidence. Keep provider tags, direct text and indirect exposure distinct. Retain uncertain and conflicting reports for audit. Never infer surprise from the subsequent price move.
2. Keep reference judgments independent of the extractors under evaluation. Separate human review, rules and model-assisted labels. Log disagreements. Do not count a repeated story as a fresh shock.
3. Measure paired changes in Fisher-z and raw correlation error, including uncertainty across dates and sensitivity to overlapping horizons. Show ordinary mornings, earnings, market jumps and the spring 2025 episode separately. Check whether effects survive removing a major episode.
4. Document which model weights, labels and article versions were available at each date. Treat retrospective analyses as development evidence. Require prospective confirmation before a registry change.

[Trading remains paused](trading_checkpoint.md). Keep its independent evaluation separate from the forecast experiments.
