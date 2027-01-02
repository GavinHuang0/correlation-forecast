# Correlation forecast research roadmap

The [research summary](forecast_progress.md) covers quantitative selection and the news experiments through 5H.5 and the historical timing audit. Keep all four v1 forecasts. The next priority is an independently timestamped news archive.

## Reference for all tests

Keep the [four v1 forecasts](../experiments/forecast_transfer/selection/frozen/v1/manifest.json) fixed. Evaluate the same 30 stocks against their industry ETF and leave-one-out peer basket at one and five sessions. Preserve the 09:00 New York cutoff, days without news and the 2027 holdout. Historical publication times give only an upper bound on available coverage when first receipt and earlier versions are unknown.

## News experiments

| Stage | Status | Question and decision |
|---|---|---|
| [5A](../experiments/forecast_transfer/news/coverage/README.md) | Complete | Can the extractor see the relevant event? Company mentions are scarce and uneven. Check event timing independently of topic labels. |
| [5B](../experiments/forecast_transfer/news/README.md) | Complete | Can local models classify articles better? Advance Qwen3 4B for event probabilities and the 0.6B encoder for speed. Retain FLAN and simple text controls. |
| [5C](../experiments/forecast_transfer/news/routing/README.md) | Complete | Retain named company and peer evidence within shared stories and a separate SPY review queue. Keep the original cap as the main comparison. |
| [5D](../experiments/forecast_transfer/news/reference/README.md) | Complete | Use the new 320-article chronological reference and separate release cases. Keep novelty conditional on earlier reports. Materiality needs further review. |
| [5E](../experiments/forecast_transfer/news/extractors/README.md) | Complete | Use Qwen3 4B for event type and compare a fixed average with the 0.6B encoder for scope, factual status and company relevance. Keep uncertain repeat, preview and surprise labels out of the main test. |
| [5F](../experiments/forecast_transfer/news/providers/README.md) | Complete | Test non-earnings 8-K evidence on the full grid. Fiscal.ai improves short-period name coverage, with significant timing concerns. Defer a paid backfill. |
| [5G](../experiments/forecast_transfer/news/forecast/README.md) | Complete | Keep v1 on all four targets. Current news failed to beat v1 or delayed news reliably. The largest five-session losses came from differences in industry corrections. |
| [5H.1](../experiments/forecast_transfer/news/relative/README.md) | Complete | Measuring coverage relative to the prior 63 sessions improved on level features. Both direct and hybrid relative designs still lost to v1 on every target. |
| [5H.2](../experiments/forecast_transfer/news/relative/BREADTH.md) | Complete | Shared, isolated and industry-wide exposure provided no reliable improvement. Combining breadth with unusual activity hurt both five-session targets. |
| [5H.3](../experiments/forecast_transfer/news/relative/README.md) | Complete | Adding today's full inputs to yesterday's increased Fisher-z error in all four direct and all four hybrid comparisons. |
| [Historical timing](../experiments/forecast_transfer/news/timing/README.md) | Complete | Verified selected publication clocks, SEC disclosures and archived pages. Historical feed receipt and full revision histories remain unavailable. |
| [5H.4](../experiments/forecast_transfer/news/timing/PRICE_PLAN.md) | Limited test complete | Same-date non-results filing × overnight peer-relative move. The full correction lost to v1 on all four forecasts. Defer broader article interactions. |
| [5H.5](../experiments/forecast_transfer/news/timing/REGIME_PLAN.md) | Limited test complete | A fixed prior-market warning modestly helped time industry coverage. Wrong industry assignments sometimes performed better. Keep v1. |

## Next research decisions

1. **Collect actual receipt evidence.** Record immutable versions, provider IDs, first local receipt, subsequent changes and unsuccessful polls. Preserve each 09:00 snapshot and pair independently timed company disclosures by issuer and event. Avoid assigning a simulated delay to a real receipt field.
2. **Validate the two five-session signals on fresh observations.** Use yesterday's direct relative industry coverage normally and add today only on the existing 2B prior-market warning. Compare against v1, yesterday alone and every industry rotation. Keep the previous morning's overnight 8-K indicator as a separate diagnostic for five-session LOO. Neither result warrants a model change. Preserve the independent 2027 holdout.
3. **Pause broader news modeling.** Require evidence across both scales, several independent episodes and correct company assignments. Avoid new interaction searches, regime thresholds, paid backfills and further LLM tuning on the same archive.

[Historical sources, tests and results](../experiments/forecast_transfer/news/timing/README.md) · [Reproduction](../experiments/forecast_transfer/news/timing/METHOD.md)

## Decision criteria

1. Validate article attribution and timestamps before using an article as evidence. Keep provider tags, direct text and indirect exposure distinct. Retain uncertain and conflicting reports for audit. Never infer surprise from the subsequent price move.
2. Keep reference judgments independent of the extractors under evaluation. Separate human review, rules and model-assisted labels. Log disagreements. Do not count a repeated story as a fresh shock.
3. Measure paired changes in Fisher-z and raw correlation error, including uncertainty across dates and sensitivity to overlapping horizons. Show ordinary mornings, earnings, market jumps and the spring 2025 episode separately. Check whether effects survive removing a major episode.
4. Document which model weights, labels and article versions were available at each date. Treat retrospective analyses as development evidence. Require prospective confirmation before a registry change.

[Trading remains paused](trading_checkpoint.md). Keep its independent evaluation separate from the forecast experiments.
