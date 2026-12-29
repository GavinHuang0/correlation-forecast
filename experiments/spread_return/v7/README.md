# Using risk to size the same three trades

**Inverse volatility reduced volatility and drawdowns in the main test,
with lower profits for both models.** The Sharpe change was small and
uncertain. Both alternatives also lost money through 2025 in the longer
study. Equal allocations remain the benchmark.

This follow-up was [specified](../../../config/spread_return_v7.json)
after [v6](../v6/README.md) showed that risk adjustments changed the
sector mix and often removed profitable trades. Here each model keeps
every stock pair, ETF hedge ratio, entry date and sector from its original
expected-net top three. All variants allocate the same total gross each
morning. The only change is how much goes to each sector.

## Main results

Annualized net returns and volatility cover January 2024 through June 2026.
Drawdown is measured against fixed reference capital. Downside deviation
is the annualized root mean square of daily losses with gains set to zero.

| Model and allocation | Net | Volatility | Downside deviation | Sharpe | Worst drawdown |
|---|---:|---:|---:|---:|---:|
| A equal | +3.60% | 3.31% | 2.13% | 1.09 | −3.18% |
| A inverse volatility | +3.23% | 2.85% | 1.81% | 1.13 | −2.83% |
| A inverse downside | +3.16% | 2.88% | 1.85% | 1.09 | −2.79% |
| B equal | +3.76% | 3.18% | 2.02% | 1.18 | −2.31% |
| B inverse volatility | +3.22% | 2.87% | 1.83% | 1.12 | −2.07% |
| B inverse downside | +3.11% | 2.93% | 1.90% | 1.06 | −2.15% |

We allocated in proportion to the inverse of each hedged pair's historical
five-session volatility, with inverse downside deviation as a secondary
test. Risk uses up to 126 overlapping five-session windows ending before
entry. A sector can receive at most half the daily budget when three are
available. Shares above the cap are redistributed proportionally among
the others. Fewer than three choices or unusable risk inputs trigger equal
weights. Stock and ETF shares stay fixed through the fifth close.

The simulation applies v6's 2 bp per side to actual trades and 1% annual
borrow to overnight shorts. At 5 bp with the same trades, inverse volatility
earned +1.76% for A and +1.75% for B, versus +2.13% and +2.29% with equal
weights.

## Does the risk estimate add value?

Against equal weights, inverse volatility changed A's Sharpe by +0.05
with a 95% interval of [−0.31, +0.36] and B's by −0.06 [−0.44, +0.21].
The annual net differences were −0.37 percentage points for A
[−1.71, +0.72] and −0.54 for B [−1.91, +0.36]. Neither passed the
[locked](../../../config/spread_return_v7.sha256) test for a positive
lower bound on Sharpe improvement. Intervals use 5,000 paired ten-session
blocks within half-years. Twenty-session sensitivity results are included.

We randomly reassigned the same three sector budgets to the same three
trades on each date, holding dollar concentration fixed. Across 1,000
separately costed paths the mean returns were +3.61% for A and +3.77% for B.
Inverse volatility beat 18.7% and 8.2% of these paths. The mean path
volatilities were 3.38% and 3.25%, higher than using the actual risk
estimates. This suggests real risk reduction accompanied by a return cost.
In these files `random3` denotes permutations of sizes on fixed trades.

## Stability

| Allocation | Longer A | Longer B | Longer A through 2025 | Longer B through 2025 | Tree A | Tree B |
|---|---:|---:|---:|---:|---:|---:|
| Equal | +1.01% | +1.16% | −0.65% | −0.52% | +1.32% | +0.98% |
| Inverse volatility | +0.48% | +0.71% | −1.10% | −0.86% | +0.81% | +1.01% |
| Inverse downside | +0.60% | +0.66% | −1.11% | −1.05% | +0.86% | +1.36% |

The longer study uses expanding training from 2020 and tests July 2021
through June 2026. The tree study uses the main dates. These comparisons
reuse earlier data. The fixed universe, assumed opening and closing fills,
flat charges and absence of a fresh holdout still limit the evidence.

## Reproduction

Run from the repository root with the v6 archives available.

```powershell
.\.venv-training\Scripts\python.exe -B -W error -m scripts.sector_sizing_experiment
.\.venv-training\Scripts\python.exe -B -W error -m unittest tests.test_sector_sizing_experiment
```

[Runner](../../../scripts/sector_sizing_experiment.py) · [Overview](overview.csv) · [Costs and periods](portfolio.csv) · [Paired intervals](comparisons.csv) · [Weight controls](controls.csv) · [Exposures](selection.csv) · [Attribution](sectors.csv) · [Checks](summary.json) · [Hashes](manifest.json)

Returns and weights in the files are decimals. Local orders, positions
and daily returns remain under `outputs/spread_return/v7/`.
