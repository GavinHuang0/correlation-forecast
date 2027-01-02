# Correlation forecast research roadmap

The [research summary](forecast_progress.md) covers the earnings calendar, calibration, training history, overnight shocks, macro releases, quantitative selection and the news studies through 5G. The next question is whether unusual news activity across independent companies tells us anything beyond yesterday's news and overnight price movements.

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
| 5H | Proposed | Test relative intensity and breadth first. Continue to news and price interactions only with a credible candidate. |

## Proposed 5H experiments

1. **5H.1 — Separate unusual coverage from typical coverage.** For each issuer and industry, compare log counts with their previous 63 sessions, with no current-day values in the reference window. Count distinct affected issuers and industries after collapsing repeated stories. Separate the market-wide average, industry deviations and the issuer's deviation from its other five peers. Fit them individually against v1. Record contributions on ordinary and jump days. Start with deterministic mentions and compare the cached 0.6B and 4B probabilities on the same articles.
2. **5H.2 — Test whether the information is timely.** For those same features compare the current morning, the previous morning and both together. Require current information to improve on the delayed version. Repeat with dates drawn from the past, rotated issuers and the earlier cutoff screens. The [5G episode analysis](../experiments/forecast_transfer/news/forecast/episode_summary.csv) shows why the delay is important. A gain confined to jump dates known only afterward cannot trigger a live adjustment.
3. **5H.3 — Conditional on evidence from 5H.1–2, test price interactions.** Compare the same model with overnight price features alone, with news alone and with a few fixed interactions. Test broad participation alongside the pre-08:45 SPY move and issuer-specific activity alongside the stock's overnight move relative to its peers. Control separately for industry price dispersion. Keep outside-earnings evaluation and both forecast horizons. Avoid learning a separate crisis model from eight five-session jump episodes.

**Stopping rule.** Advance a candidate for a target only if it reduces overall Fisher-z MSE versus both v1 and the relevant simpler control, shows compatible raw-correlation results, and remains useful across periods including an exclusion of spring from fitting and scoring. Report paired uncertainty and episode concentration. If these tests fail, pause broad news modeling. Prioritize dated first disclosures, logged receipt times and revision histories before more LLM fitting, a decay search, paid history or learned novelty, preview and surprise features.

The [5G plan](../experiments/forecast_transfer/news/forecast/PLAN.md) and [methods](../experiments/forecast_transfer/news/forecast/METHOD.md) document the historical design. The 5E classifiers use January–March 2026 articles labeled later. Treat the full comparison and even the post-March results as development evidence. Freeze choices before independent evaluation.

## Decision criteria

1. Validate article attribution and timestamps before using an article as evidence. Keep provider tags, direct text and indirect exposure distinct. Retain uncertain and conflicting reports for audit. Never infer surprise from the subsequent price move.
2. Keep reference judgments independent of the extractors under evaluation. Separate human review, rules and model-assisted labels. Log disagreements. Do not count a repeated story as a fresh shock.
3. Measure paired changes in Fisher-z and raw correlation error, including uncertainty across dates and sensitivity to overlapping horizons. Show ordinary mornings, earnings, market jumps and the spring 2025 episode separately. Check whether effects survive removing a major episode.
4. Document which model weights, labels and article versions were available at each date. Treat retrospective analyses as development evidence. Require prospective confirmation before a registry change.

[Trading remains paused](trading_checkpoint.md). Keep its independent evaluation separate from the forecast experiments.
