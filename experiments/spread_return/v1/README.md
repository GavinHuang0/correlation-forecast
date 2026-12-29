# Do stock–ETF correlation forecasts help predict five-session spread returns?

**Decision — keep A as the research benchmark.** Adding predicted correlation
to A reduced mean squared error (MSE) by just **0.0018%**. The paired 95%
interval spans **−0.0081% to +0.0103%**. B won four of five half-years, but
the interval failed the positive-lower-bound requirement in the
[locked design](../../../config/spread_return_v1.json). None of A, B or C
beat a constant zero-return forecast on pooled MSE.

The most promising observation was a small improvement in B's ranking of
stocks within sectors. That advantage disappeared over the longer history.
All three portfolios lost money at the primary cost assumption. No model
was promoted for trading.

## Matched results

The primary study has 18,150 forecasts per model across 605 entry dates,
30 stocks and five sectors. The five test blocks cover January 2024 through
June 2026. Every arm has identical training, validation and test observations.
All errors below are in basis points of the five-session spread per dollar
of stock. The last column averages Spearman correlations between predicted
and realized rankings across 3,025 sector-date groups.

| Forecast | RMSE | Mean absolute error | MSE reduction vs zero | Correct sign | Mean rank correlation |
|---|---:|---:|---:|---:|---:|
| Zero return | 273.773 | — | — | — | — |
| A · Market and spread history | 273.816 | 200.582 | −0.0310% | 50.12% | 0.0309 |
| B · A plus correlation forecasts | 273.813 | 200.584 | −0.0292% | 50.08% | 0.0359 |
| C · B plus news | 273.790 | 200.569 | −0.0120% | 49.95% | 0.0244 |

| Comparison | MSE reduction | Paired 95% interval | Half-years improved | Annualized net return change at 2 bp per side | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| B vs A | +0.0018% | [−0.0081%, +0.0103%] | 4/5 | +1.35 pp | [−0.45, +3.43] pp |
| C vs B | +0.0172% | [−0.0343%, +0.0803%] | 2/5 | −2.29 pp | [−4.65, −0.06] pp |
| C vs A | +0.0190% | [−0.0308%, +0.0799%] | 3/5 | −0.95 pp | [−3.39, +1.65] pp |

Here pp means percentage points. A positive change favors the first model.
The primary comparison measures the incremental value of the saved
correlation forecast conditional on recent realized correlation. C tests the
news features on top of B. Its apparent trading disadvantage versus B is
sensitive to the block length. The 20-session interval is [−5.13, +0.03] pp.

### Turnover and profitability

Returns below are annualized arithmetic means over 625 trading days.
Costs are linear per side on netted daily positions, with cash earning zero.

| Model | Gross | 1 bp | 2 bp | 5 bp | Net Sharpe at 2 bp | Max drawdown at 2 bp | Break-even per side |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | +3.25% | −1.51% | −6.26% | −20.53% | −1.32 | −17.12% | 0.68 bp |
| B | +4.57% | −0.17% | −4.92% | −19.15% | −1.04 | −14.78% | 0.96 bp |
| C | +1.95% | −2.63% | −7.21% | −20.96% | −1.59 | −19.40% | 0.43 bp |

B earned a positive gross return in all five half-years. Daily entry and exit
generated annual traded notional of 474.55 times capital, counting both sides.
At 2 bp per side, this cost 9.49 percentage points per year. All three models
were profitable after those costs only in the second half of 2024.

| Period | B gross | A net | B net | C net |
|---|---:|---:|---:|---:|
| 2024 H1 | +1.09% | −9.82% | −8.04% | −11.13% |
| 2024 H2 | +12.90% | +2.09% | +3.45% | +1.86% |
| 2025 H1 | +5.01% | −4.50% | −4.62% | −10.43% |
| 2025 H2 | +1.67% | −9.09% | −8.01% | −8.96% |
| 2026 H1 | +2.01% | −10.18% | −7.56% | −7.68% |

### Robustness

| Planned check | B vs A MSE reduction | 95% interval | B vs A net change | B net at 2 bp |
|---|---:|---:|---:|---:|
| Primary ridge, 20-session blocks | +0.0018% | [−0.0079%, +0.0103%] | +1.35 pp | −4.92% |
| Shallow XGBoost on matched A/B/C dates | +0.0567% | [−0.0960%, +0.2585%] | +1.59 pp | −3.44% |
| Longer A/B ridge, July 2021 to June 2026 | +0.00015% | [−0.00847%, +0.00899%] | −0.09 pp | −7.41% |

The longer study has 32,364 stock-date rows over 1,214 forecast dates.
B improves MSE in four of ten blocks. Mean rank correlation falls from
0.0131 for A to 0.0110 for B. This check changes both the training history
and the evaluation period and shares dates with the main study. Coverage in
the early years varies by sector. The archived forecast stream also requires
complete future labels, which affects early eligibility. The matched primary
panel has all 30 stocks on every scheduled entry date.

The nonlinear B portfolio has a positive +1.12% annualized result at 1 bp
per side. Its 2 bp return remains negative and the paired B versus A
interval includes zero. The experiment retains the original cost assumption.

## Design and timing

The earlier [convergence study](../../stock_etf_spread/v2/README.md) filtered
an assumed reversal trade. This experiment estimates a signed return directly.
For a forecast before the open on day t, define the response as

$$
y_{i,t}=\sum_{j=0}^{4}\left(r_{i,t+j}-\beta_{i,t}r_{E,t+j}\right).
$$

Each return is a simple open-to-close return on an official session. Stock
notional resets daily and each sleeve fixes its beta at entry. Beta is
the trailing covariance of stock and sector ETF log returns divided by ETF
variance, using up to 252 prior sessions with at least 126 pairs and clipping
to [0, 3]. No overnight return enters the target. Eligibility and the last
four purged starts per half-year follow the archived T2 ETF forecasts.

- **A** uses lagged stock and ETF returns, prior five-session returns, beta,
  beta-adjusted divergence, volatility, volume, sector dispersion, VIX,
  10-year yield changes, scheduled macro events, trailing five-session
  realized correlation and its interaction with divergence.
- **B** adds the saved out-of-sample T2 ETF ensemble forecast minus trailing
  correlation and the product of that change with divergence. A's trailing
  level plus this change recovers the forecast level. The tree check also
  receives the level explicitly.
- **C** adds six [Coupling6](../../quant_deterministic_news/v4/training/README.md)
  news measures and their interactions with divergence. Three event families
  contribute current common-minus-stock-and-peer scores and deviations from
  prior baselines. C uses no fitted news-model predictions or future errors.

The cutoff is 09:00 ET. The first common input date, February 2, 2023,
follows the news innovation warm-up. Each half-year test uses earlier data
only. Ridge regression fits standardized predictors and chooses its penalty
by MSE on the preceding half-year, then refits including validation. The
first split has 2,970 training rows and 3,660 validation rows. The largest
penalty was chosen in 9 of the 15 primary fits, so many point forecasts
were close to the fitted mean. The nonlinear check uses 40 depth-two trees
with fixed settings. No arm receives test labels during fitting.

Inference uses 5,000 paired moving-block resamples of entire dates within
each half-year. Ten sessions is the primary block length, with 20 as a
sensitivity check. This keeps stocks together and accounts for overlapping
five-session windows. The reported intervals condition on the fitted
forecasts. Secondary comparisons are exploratory, with no multiplicity
adjustment.

Each day, each sector buys the highest forecast and sells the lowest short,
initially at 10% of sleeve capital per stock. A sector with no score variation
or fewer than two names holds cash. Ties break alphabetically. The ETF offsets
the sector's estimated beta. Combined gross is scaled down to 100% when
needed. One fifth of capital goes to each new five-session sleeve. Positions
net before trading and close each evening. The strategy uses rankings even
when the predicted gains are tiny. Borrow, market impact and execution
uncertainty are not separately estimated.

### Implication for the next test

Freeze these results. A useful follow-up would compare A and B on **net
within-sector ranking performance** with explicit permission to hold cash.
Define the cost hurdle before evaluating it. Carrying positions overnight
would require a new target that includes overnight returns and financing.
Reserve new, unseen dates for confirmation. This sample has already informed
model selection, uses a fixed universe, and cannot establish which article
versions were visible in real time.

## Evidence and reproduction

- [Protocol](../../../config/spread_return_v1.json) and [pre-run SHA-256](../../../config/spread_return_v1.sha256)
- [Forecast scores](prediction_metrics.csv), [portfolio metrics](portfolio_metrics.csv) and [paired comparisons](comparisons.csv)
- [Summary](summary.json) and [source, environment and output hashes](manifest.json)
- [Dataset construction](../../../scripts/spread_return_data.py), [training](../../../scripts/spread_return_experiment.py), [portfolio](../../../scripts/spread_return_portfolio.py) and [inference](../../../scripts/spread_return_inference.py)

From the repository root, with the archived v2 forecast stream, v2 market
panel, v4 semantic panel and original price archive available locally, run

```powershell
.\.venv-training\Scripts\python.exe -m scripts.spread_return_experiment
.\.venv-training\Scripts\python.exe -m unittest tests.test_spread_return_experiment tests.test_spread_return_portfolio tests.test_spread_return_inference
```

The runner verifies source hashes and caches daily prices under
`outputs/spread_return/v1/`. The `primary`, `nonlinear` and `long_ab`
subdirectories hold fit diagnostics, predictions, positions and daily
returns. The CSV and JSON results express returns and improvements as
decimals. The unit tests use synthetic data and compact evidence only.
