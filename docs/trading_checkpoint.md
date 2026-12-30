# Trading checkpoint · December 30, 2026

**Trading research is paused.** Work resumes on stock–sector correlation
forecasting. Keep A, B and H fixed as downstream baselines. H is the leading
research candidate, with no strategy promoted. The [forecast registry](../models/active/registry.json)
still defines the four quantitative baselines and the separate news overlay.

The main open question is **whether better correlation forecasts improve
hedging and risk estimates**. Most of the spread experiments asked whether
adding two correlation features improves forecasts of *relative returns*.
Even an accurate correlation forecast gives no direction for expected returns
on its own. It enters a covariance estimate directly when combined with
volatility forecasts. A weak return-ranking result leaves that use open.

## What to keep fixed

| Strategy | Select three sectors by expected net return | Choose the long, short and corresponding ETF hedge |
|---|---|---|
| A, reference | A | A |
| B, forecast features | B | B |
| H, hybrid | A | B, keeping A's sectors and ranks |

Each stock picker combines separate intraday and overnight pairwise logistic
rankings. A already includes historical correlation. B adds the forecast
change from trailing five-session correlation and that change times return
divergence. H has no separate coefficients. H minus A changes the picker
on the same sectors. H minus B changes the sectors with B's pairs fixed.

The original 30-stock rankers use February 2, 2023 through December 31, 2025
for training and January through June 2026 for calibration. Their intraday
weights are 41.78% for A and 38.73% for B. The upstream T2 ETF forecast
averages Elastic Net and XGBoost in Fisher-z space, then applies tanh.
That ensemble was refit through June 30, 2026. B uses no RRES-C6 overlay.

At 09:00 New York time, allocate 10% of fixed reference capital per day,
split equally across the three sectors including hedge dollars. For each
long dollar, short one stock dollar and hold ETF dollars equal to
`beta_short - beta_long`. Both pickers use lagged 252-session regular-hours
betas, with 126 observations required and estimates clipped to [0, 3].
Hold fixed shares from the opening auction to the fifth close, including
four nights. Net by symbol within each auction. Charge 2 bp per side
(5 bp stress) and 1% annual borrow on net shorts for actual calendar days.

## Evidence at the pause

These are **cumulative net returns over the same 103 sessions**, August 3
through December 28, 2026. Changing the universe reuses the same market history.

| [Replay](../experiments/spread_return/v12/replay/overview.csv) | A | B | H |
|---|---:|---:|---:|
| Prior 50 stocks | +1.82% | +2.67% | +3.32% |
| Expanded 75 | +0.18% | +0.33% | +1.76% |
| 20 unfamiliar additions only | −1.45% | −2.39% | −1.90% |

On 75 stocks, H earned +1.16% under cost stress and lost 1.66% excluding
energy and semiconductors at unchanged weights. September contributed
more than the entire gain. H's nominal 95% net interval was [−1.74%, +6.83%].
Its lead over A was +1.58 percentage points [+0.30, +2.52] and over B was
+1.43 [−0.17, +3.55] under the primary ten-session block test. H beat
only two of seven controls with positive lower bounds. None of the stock
controls cleared that threshold. See the [paired estimates](../experiments/spread_return/v12/replay/comparisons.csv)
and [v12 decision](../experiments/spread_return/v12/README.md).

The [experiment index](../experiments/README.md#direct-spread-return-forecasts)
preserves v1–v12 and both earlier convergence studies. In particular,
[v3](../experiments/spread_return/v3/README.md) varied historical hedge updates,
[v6](../experiments/spread_return/v6/README.md) penalized lagged risk in selection
and [v7](../experiments/spread_return/v7/README.md) tried capped inverse-risk sizing.
None established a stable improvement over the fixed hedge and equal
sector budgets. Forward covariance and forecast uncertainty remain open.
The short replay, repeated model comparisons, sector concentration and
assumed auction fills and borrow rates all limit how far the results generalize.

## Pending independent test

Preserve the [v12 protocol](../config/spread_return_v12.json) and
[dated roster](../config/spread_return_v12_forward_membership.csv) unchanged.
The December 29 signal with scheduled January 5 exit is an unscored audit.

1. Use January 4–February 1, 2027 for 20 sessions of benchmark history.
   Start flat on February 2. Enter through June 24 and finish on June 30
   (99 entry dates and 103 evaluation sessions).
2. **No interim scores.** Run the [original forward commands](../experiments/spread_return/v12/README.md#reproduction)
   only after June 30 has fully elapsed in New York. Keep the original fits
   and calendar checks. Reserve these dates from forecast tuning, strategy
   selection and pooled comparisons with the replay.
3. Require positive net and strictly positive paired 95% lower bounds against
   random, momentum and reversal stock choices and random, trailing-profit,
   momentum and reversal sector choices. H must also clear A and B separately.
   Use the locked 5,000 paired draws of ten-session blocks and 20-session sensitivity.
4. Retain the cost stress and fixed-weight sector exclusions. Track unfamiliar
   names separately as a diagnostic. The 20-name replay is outside the forward
   promotion rule. Keep timestamped forecasts, observed fills and borrow costs,
   lower-turnover execution and position caps on the research backlog.

## After revising the correlation forecasts

First compare the revised T2 ETF forecasts with the frozen ensemble and
persistence on matched, chronological out-of-sample rows. Preserve the
09:00 cutoff, prior-session features and purged five-session labels. Report
Fisher-z error and raw correlation error by fold and sector. Version new
panels, forecasts, parameters and results separately.

For the risk experiments, match the horizon before combining forecasts.
T2 ETF measures regular-session co-movement. The trade includes four
overnight gaps. Model the gaps and their contribution to total covariance
or start with a clearly labeled intraday-only comparison. A stock–ETF
correlation for each leg alone leaves the long–short covariance unidentified.

| Proposed test | Hold fixed and measure |
|---|---|
| Forward-looking hedge ratios | On identical pairs and dates estimate each stock beta as predicted stock–ETF correlation times stock volatility divided by ETF volatility. Compare the resulting hedge with the lagged hedge on residual variance, turnover and costs. |
| Spread risk forecasting | For long, short and ETF weights `w = (1, −1, h)`, forecast variance as `wᵀ Σ̂ w` using all three covariances and variances. Check calibration against realized risk and compare with lagged covariance. |
| Trade selection | Hold the expected net profit model fixed. Rank by expected net profit per unit of predicted residual volatility, then compare with the existing expected-net ranking at matched gross exposure. |
| Portfolio optimization | Build a positive semidefinite covariance matrix covering stocks, ETFs and overlapping positions across sectors. Compare constrained portfolio weights with equal budgets at matched leverage, costs and turnover limits. |
| Position sizing | Hold picks fixed. Compare capped sizing based on predicted residual volatility with and without a discount for forecast uncertainty estimated from prior out-of-sample errors. Check drawdown, risk calibration and concentration. |

Change one component at a time. In particular, compare forecast versus
lagged correlation at fixed volatility before crediting correlation for a
joint improvement. Freeze a separate protocol and fresh evaluation period
for revised strategies.

## Restore and verify

The last experiment commit was `59aff115802e9b4800d24a1f2d0fb0255a03f907`.
The [v10 fit](../experiments/spread_return/v10/summary.json) contains all four
ranking coefficient vectors, feature orders, medians, scales and mixing weights.
The [checkpoint](../models/trading/v12/checkpoint.json) adds full-precision
day/night calibration, Elastic Net preprocessing and coefficients, package
versions and hashes. The [227-tree XGBoost model](../models/trading/v12/t2_etf_tree.json)
uses native JSON. The checkpoint was reconstructed from the original
panels with `scripts.hybrid_experiment.fit` and matched the stored v10
diagnostics. Call `scripts.trading_checkpoint.load_checkpoint()` to restore
the spread rankers, correlation ensemble and calibration without training data.
The original v12 runner still refits and verifies the locked v10 diagnostics.

From the repository root with the quantitative dependencies installed, run
the first command on any checkout. The second requires the local replay cache.

```powershell
$py = ".\.venv-training\Scripts\python.exe"
& $py -B -W error -m unittest tests.test_trading_checkpoint
& $py -B -W error -m scripts.trading_checkpoint
```

The [read-only verifier](../scripts/trading_checkpoint.py) checks 18,150
stock scores, 1,210 candidate pairs and 891 selected entries across A, B and H.
It uses pre-open inputs and scheduled exits without scoring returns or writing
results. It never opens the forward sample.

For a later comparison, `replay_candidates()` restores the baseline. Pass
`replay_candidates(forecasts)` a DataFrame with exactly `forecast_date`,
`sector`, `stock`, `benchmark`, `asof_session` and `predicted_correlation`
(raw rho). Supply all 9,075 stock-date rows including warmup, July 1 through
December 21, 2026. It returns stock scores, A/B candidate pairs and H pairs.
A should stay unchanged. This measures a forecast substitution with B's
coefficients fixed. A retrained B needs a new historical panel of chronological
out-of-sample predictions, fresh calibration and separate evaluation.

The [private archive instructions](reproducibility.md#trading-archive)
cover replay inputs and original refits.
