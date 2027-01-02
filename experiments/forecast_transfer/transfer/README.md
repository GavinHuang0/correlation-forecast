# Experiment 1 • regular-session history on three targets

**Keep regular-session correlation lags.** The original one-session XGBoost models and the five-session ETF ensemble improved in every recent half-year and each sector. The input-only comparison uses the same calendar, company effects and post-earnings terms on both sides. Fiscal reports affect day 0. Post windows cover forecast origins on days +1 and +2 for one-session forecasts and +1 for five-session forecasts.

## Controlled result

Each entry is a percentage reduction in mean squared error against the [prior earnings benchmark](../calibration/README.md). Positive values are improvements. The primary test adds correlations over 1, 5, 10, 21, 63 and 126 completed regular sessions and applies the Fisher transform to correlation inputs. Intervals are paired pointwise 95% intervals. The older column scores the same input change on the underlying forecasts without any fitted calendar correction.

| Target | Recent Fisher z, 2024 H1–2026 H1 | Recent raw correlation | Earlier z, 2021–2023 | Omit 2025 H1, recent z |
|---|---:|---:|---:|---:|
| [One session, ETF](t1_etf/scores.csv) | 2.39% [1.68%, 3.10%] | 2.27% | 2.80% | 2.46% |
| [One session, peers](t1_loo/scores.csv) | 2.73% [1.96%, 3.42%] | 2.19% | 3.55% | 2.74% |
| [Five sessions, ETF](t2_etf/scores.csv) | 5.44% [3.80%, 7.56%] | 7.93% | 8.82% | 7.11% |

- The 1/5/21 regular-session inputs alone improved the incumbent models by 2.15%, 2.57% and 4.35%. The six raw lags gained 2.34%, 2.72% and 4.84%. The transform alone contributed little on the tree routes. Monotonic transformations preserve the ordering used by most tree splits.
- The [lag-by-lag follow-up](windows.csv) estimated separate linear corrections from the difference between each lagged Fisher z and the active forecast. The 5–21 day lags gave the most consistent results. That check uses an additional common intercept on both sides.
- Adding all completed overnight histories to the primary model changed error reductions by +0.06%, +0.12% and −0.06% relative to the primary model. All intervals spanned zero. Prior close-to-open series end at the previous session's open. The active models' existing premarket fields remain available.
- Adding the post window after the primary refit gained another 0.20%, 0.21% and 0.09% versus controls without the post term. These effects are already included in the table on both sides.
- Choosing among 56 no-lookahead candidates plus the previous benchmark using only earlier test halves gained 2.59%, 2.45% and 4.65% in the four subsequent halves, winning each one. The candidate list itself was developed retrospectively.

## Stronger reference for later studies

Use the shorter 1/5/21 transformed variant with a blend of Elastic Net and XGBoost for the two one-session forecasts, and the core Lasso for five sessions. Fit stock, sector, calendar, peer count and post terms jointly. This keeps the same structure across reference types and carries the [existing five-session peer benchmark](../../earnings_calendar/peer_bias/README.md) forward unchanged. Treat this as an exploratory choice made after the primary test. The Lasso input set contains the 22 core correlations plus the three regular-session lags. The blended models keep the other original contextual features.

| Candidate | Recent gain vs previous calendar | Gain vs registered model | Half-years won vs calendar |
|---|---:|---:|---:|
| One session, ETF | 3.11% | 3.47% | 5/5 |
| One session, peers | 3.24% | 4.01% | 5/5 |
| Five sessions, ETF | 6.59% | 11.54% | 5/5 |

## Implementation

The [refit](../../../scripts/forecast_transfer.py) replays the original v2 masks and holds the archived validation-selected tree parameters, Elastic Net penalty and blend weight fixed within each fold. Blend weights can equal zero or one. Every relevant unchanged registered forecast is checked before scoring. Core Lasso penalties are selected from the original grid on the preceding validation half. Historical inputs are reconstructed on the [full exchange calendar](../history/README.md), with training-only imputation for incomplete linear inputs and native missing-value handling for trees.

Each target folder includes scores, metrics, historical comparisons, subset losses and chronological selection records. The model name combines a block, estimator and optional calibration suffix. Blocks are unchanged (`orig`), transformed (`fisher`), three regular lags (`short`), three plus transform (`brief`), six regular lags (`regular`), six plus transform (`both`), and that set plus overnight inputs (`night`). Estimators are `tree`, `enet`, `mix` and `lasso`. See the [calibration design](../calibration/README.md) for suffixes. The three primary tests use `both_tree_post` or `both_mix_post`.
