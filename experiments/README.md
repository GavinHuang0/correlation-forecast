# Experiment index

Experiment directories preserve protocols, result summaries, controls,
reviews, and artifact pointers. Forecast selection status is defined only by
the [`active model registry`](../models/active/registry.json); directories not
listed there are not implicitly active.

## Forecast research

The [progress summary](../docs/forecast_progress.md) connects the studies
below to [quantitative model selection](forecast_transfer/selection/README.md)
and the [news experiments](forecast_transfer/news/README.md). The
[roadmap](../docs/forecast_roadmap.md) tracks the next tests.

The [three-stage forecast study](forecast_transfer/README.md) compares
regular-session and overnight histories, covariance and variance models,
and market conditions and recency weighting. The registered forecasts
remain unchanged.

## Earnings calendar

The [30-stock earnings study](earnings_calendar/README.md) checks historical
publication times, replays dated issuer schedules and overnight filings,
and compares them with projections from earlier reports. These forecasts
remain experimental.

## Correlation forecast review

The [December 2026 review](forecast_review/README.md) tests the selected
forecasts and their news correction on matched dates. It includes new C6
controls, a local Qwen extractor comparison, earnings timing, stock bias
and raw-correlation calibration. All candidates remain experimental.

## Direct spread-return forecasts

**Paused December 30, 2026.** The [trading checkpoint](../docs/trading_checkpoint.md)
explains how to recover A, B and H, reuse the rankings with revised T2 ETF
forecasts and keep the 2027 test independent. The next research focus is
correlation forecasting.

[Experiment 12](spread_return/v12/README.md) compares A, B and the hybrid
using A's sectors with B's stocks. The 75-stock replay of the previously
studied dates returned +0.18%, +0.33% and +1.76% after costs. All three
lost money on the 20 unfamiliar additions. The independent test is frozen
for February 2 through June 30, 2027, with January signal history.

The [sector ranking benchmarks](spread_return/v11/README.md) held each
model's stock pairs and entry budgets fixed. A and B beat random sector
selection and shuffled timing in the 50-stock sample. Their advantages over
trailing profit and momentum were uncertain, and the lead over momentum
almost disappeared on new companies.

The [50-stock holdout](spread_return/v10/README.md) tested 103 previously
unused sessions from August through December 2026. The top-three portfolios
earned +1.82% for A and +2.67% for B after costs. Both beat all three
benchmarks on average with wide intervals. B's advantage on common selected
sectors disappeared when the choices were restricted to new stocks.

The [stock selection study](spread_return/v9/README.md) held dates, sectors
and entry budgets fixed. A and B beat random picks, mean reversion and
momentum on average. Neither established a reliable lead over mean
reversion. B's correlation inputs produced no clear gain over A on
common sectors.

The [training-history check](spread_return/v8/README.md) compared expanding
and rolling two-year fits on the same dates. Rolling training lost money
over July 2021–June 2026. Expanding training depended on the final half-year
for its positive net return.

The [risk sizing follow-up](spread_return/v7/README.md) kept the same
three sector trades. Inverse volatility reduced main-sample volatility
and drawdowns, with lower net returns and no clear Sharpe improvement.

The [risk-adjusted sector ranking study](spread_return/v6/README.md)
found that the combined risk adjustment reduced returns and Sharpe ratios
for both models. B earned +4.10% with a hedge-size penalty in the main
test, but its advantage disappeared on longer history.

The [sector selection study](spread_return/v5/README.md) holds the daily
entry budget constant. Trading the two highest-ranked sectors earned less
than trading all five and increased risk for both models. The three-sector
alternative earned +3.60% for A and +3.76% for B annualized after costs,
with uncertain advantages over all sectors and random three-sector choices.

The [matched-exposure forecast comparison](spread_return/v4/README.md)
tests intraday, overnight and combined signals with fixed five-session
holdings. The stabilized combination earned +0.69% for A and +1.31% for B
annualized after costs, but lost money on the longer history. Using only
the latest half-year to set weights performed better in both linear tests.

The [intraday and overnight A/B study](spread_return/v3/README.md) keeps
five-session stock holdings and compares fixed, daily and session-specific
ETF hedges. Separate forecasts with a fixed hedge earned +3.98% for A and
+3.84% for B annualized after costs. The planned session-specific hedge
failed to improve reliably on either prior portfolio. Much of the profit
came in the first half of 2026.

The [continuous five-session A/B study](spread_return/v2/README.md) compares
holding the original picks overnight, directly ranking stocks within sectors,
and trading only when expected gains exceed costs. The main screened portfolios
returned +2.35% for A and −0.71% for B annualized. Neither result was
reliable across periods.

The [five-session A/B/C experiment](spread_return/v1/README.md) tests whether
correlation forecasts and news improve predictions of ETF-hedged returns.
The models did not beat a zero forecast on pooled squared error. All three
portfolios lost money at 2 basis points per side.

## Active forecast evidence

| Experiment | Role | Status |
|---|---|---|
| [`quant_training/v2/`](quant_training/v2/README.md) | Source experiment for the four target-specific long-Q winners | Selected quantitative family |
| [`quant_deterministic_news/v4/`](quant_deterministic_news/v4/README.md) | Source experiment for RRES-C6 and the newest Q+L controls | RRES-C6 selected only for T2 ETF; other forecast candidates archived |

## Archived forecast experiments

| Experiment | Status |
|---|---|
| [`quant_training/v1/`](quant_training/v1/README.md) | Superseded by the longer quant-v2 evaluation |
| [`quant_deterministic_news/v1/`](quant_deterministic_news/v1/README.md) | Archived deterministic-news forecast experiment |
| [`quant_deterministic_news/v2/`](quant_deterministic_news/v2/README.md) | Archived normalized D2 and semantic design experiment |
| [`quant_deterministic_news/v3/`](quant_deterministic_news/v3/README.md) | Archived W17-Lite Q+L/Q+D+L experiment |

## Extractor and data-source research

The FLAN and Llama directories evaluate semantic extraction rather than final
correlation forecasts. Their active status is governed separately by
[`active_extractor.json`](active_extractor.json). News-provider and
stock/ETF-spread directories retain data-source and downstream economic-test
research.

## Downstream economic experiments

| Experiment | Scope | Outcome |
|---|---|---|
| [`stock_etf_spread/v1/`](stock_etf_spread/v1/README.md) | Correlation-gated convergence on the shorter-history XGBoost forecasts | Initial development backtest; cost and stability improvements needed |
| [`stock_etf_spread/v2/`](stock_etf_spread/v2/README.md) | Same strategy applied to the full-history quant ensemble | Unprofitable before costs over the full sample; strategy redesign pending |

Original paths are intentionally stable. Moving old evidence into new folders
would invalidate embedded paths and make historical manifests harder to
audit; archive status is therefore expressed through the public registries
and this index.
