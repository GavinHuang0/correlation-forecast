# Correlation forecast research roadmap

The [research summary](forecast_progress.md) covers the earnings calendar, calibration, training history, overnight shocks, macro releases, quantitative selection and news studies through 5H.3. Keep all four v1 forecasts. The next priority is to establish when new information first reached the archive.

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
| 5H.4 | Defer | News and overnight prices. Reopen if a current signal beats v1, its own lag and assignment controls on fresh data. |
| 5H.5 | Defer | Market-regime adjustments. Only five five-session jump episodes occurred after warm-up. The current hybrid won two on ETF and none on LOO. |

## Next research decisions

1. **Establish when new information arrived.** Prioritize independently dated first disclosures. Record first receipt, the original text and each revision alongside publication time. Keep company attribution, provider tags and repeat stories separate. Avoid a paid backfill or further extractor tuning until this can be checked.
2. **Validate one narrow hypothesis on fresh data.** Freeze the previous morning's direct measure of unusual industry coverage relative to the other four industries. Compare it with v1, rotated industries and the version that adds today's coverage. On the current archive, the lag alone reduced five-session Fisher-z error by 0.034% for ETF and 0.032% for LOO. The primary intervals crossed zero and a rotation beat the correct assignment. Treat this as a diagnostic only. Keep the sealed 2027 evaluation separate.
3. **Reassess 5H.4 only after independent evidence.** Require a current signal that improves both error scales across periods, survives omission of a major shock and adds value over delayed and misassigned inputs. Then compare prices alone, news alone and a short list of interactions with pre-08:45 SPY moves or peer-relative overnight returns. Keep industry price dispersion as a separate control.
4. **Reassess 5H.5 separately.** Require repeatable gains across independent market shocks and a trigger observable before 09:00. Check ordinary-day cost and performance after leaving out each major episode. Realized jumps are available only afterward.

[5H plan](../experiments/forecast_transfer/news/relative/PLAN.md) · [Methods](../experiments/forecast_transfer/news/relative/METHOD.md) · [Results and decision](../experiments/forecast_transfer/news/relative/README.md)

## Decision criteria

1. Validate article attribution and timestamps before using an article as evidence. Keep provider tags, direct text and indirect exposure distinct. Retain uncertain and conflicting reports for audit. Never infer surprise from the subsequent price move.
2. Keep reference judgments independent of the extractors under evaluation. Separate human review, rules and model-assisted labels. Log disagreements. Do not count a repeated story as a fresh shock.
3. Measure paired changes in Fisher-z and raw correlation error, including uncertainty across dates and sensitivity to overlapping horizons. Show ordinary mornings, earnings, market jumps and the spring 2025 episode separately. Check whether effects survive removing a major episode.
4. Document which model weights, labels and article versions were available at each date. Treat retrospective analyses as development evidence. Require prospective confirmation before a registry change.

[Trading remains paused](trading_checkpoint.md). Keep its independent evaluation separate from the forecast experiments.
