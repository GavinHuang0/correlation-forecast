# Correlation forecast research roadmap

The [research summary](forecast_progress.md) covers the earnings calendar, calibration, training history, overnight shocks, macro releases, quantitative selection and the news studies through 5F. The main open question is whether a timely account of a new event can reduce the large errors when correlations jump together.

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
| 5G | Next | Measure changes in all four forecasts when adding news to frozen v1. Separate gains from routing, event extraction and filing coverage. |

## Design for 5G

1. **Establish controls.** On the July 2024–June 2026 grids compare v1, basic news counts, direct company mentions, simple word features and the existing FLAN fields. Keep every stock-day, including no-news mornings. Fit adjustments chronologically with only completed outcomes and preserve the earnings protection rules.
2. **Test the extraction choices.** Add event probabilities from Qwen3 4B, then test the equal-weight Qwen blend for company relevance, scope and factual status. Compare the fast encoder alone. Keep market-wide stories and direct issuer reports separate. Use deterministic duplicate checks. Include delayed stories, shuffled dates and mismatched companies as controls for timing and attribution.
3. **Isolate source value.** Compare the overnight 8-K flag and a broader non-results flag separately and with the text features. Restrict Fiscal.ai to its matched 41 mornings and 37 five-session starts for exploratory work. Check issuer, reporting period and original disclosure time. Treat absent provider history as missing. Record first receipt and revisions prospectively before relying on this source.
4. **Separate historical diagnostics from implementable forecasts.** The 5E classifiers use January–March 2026 labels. Applying them to earlier dates is a retrospective exercise. Show the dates after the training cutoff separately, exclude any overlapping training stories, and document the actual availability of labels and models. The labels were created later, so even the later-date analysis needs prospective confirmation. Freeze choices before independent evaluation.

## Decision criteria

1. Validate article attribution and timestamps before using an article as evidence. Keep provider tags, direct text and indirect exposure distinct. Retain uncertain and conflicting reports for audit. Never infer surprise from the subsequent price move.
2. Keep reference judgments independent of the extractors under evaluation. Separate human review, rules and model-assisted labels. Log disagreements. Do not count a repeated story as a fresh shock.
3. Measure paired changes in Fisher-z and raw correlation error, including uncertainty across dates and sensitivity to overlapping horizons. Show ordinary mornings, earnings, market jumps and the spring 2025 episode separately. Check whether effects survive removing a major episode.
4. Document which model weights, labels and article versions were available at each date. Treat retrospective analyses as development evidence. Require prospective confirmation before a registry change.

[Trading remains paused](trading_checkpoint.md). Keep its independent evaluation separate from the forecast experiments.
