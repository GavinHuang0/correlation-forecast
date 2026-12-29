# Experiment 9 · Do the models pick better stocks?

**Both models beat random selection and the two simple rules on average. Neither passed the full test for a reliable advantage over all three.** The clearest evidence is against random picks. Model B's correlation inputs did not produce a consistent gain over A when the two traded the same sectors.

## Annualized net returns

January 2, 2024 through June 30, 2026 covers 625 sessions, 605 entry dates and 30 stocks. Read **down a column** to compare stock selection with identical dates, sectors and entry budgets. Each model's original top-three result is bold. Returns are 252 times mean daily profit on fixed reference capital after 2 basis points per side and 1% annual short borrow, including idle days.

| Stock selection | A's three sectors | B's three sectors | All five sectors |
|---|---:|---:|---:|
| A | **+3.60%** | +3.54% | +2.55% |
| B | +4.28% | **+3.76%** | +2.45% |
| Random, mean of 1,000 portfolios | −1.10% | −1.07% | −1.08% |
| Five-session mean reversion | −0.44% | −2.02% | −0.80% |
| Five-session momentum | −1.88% | −0.31% | −1.52% |

A uses market and spread history. B adds the forecast change in stock–ETF correlation and its interaction with return divergence. Both use the [latest half-year calibration](../v4/README.md). We froze their stock pairs and [expected net return rankings](../v6/README.md) before replacing the stock picks. A and B chose different sector sets on 284 of 605 dates, sharing 1,465 of 1,815 sector entries. The all-sector test removes the choice of sectors. Both models still led every benchmark.

## How strong is the evidence?

The [design](../../../config/spread_return_v9.json) and [digest](../../../config/spread_return_v9.sha256) were fixed before measuring the new benchmarks. We already knew each model's own results. For a model to pass, its lead on its own sectors must have a positive lower 95% bound and be positive in at least three of five half-years **against each benchmark**.

| Model on its own sectors | Benchmark | Net lead, percentage points per year | Paired 95% interval | Half-years ahead |
|---|---|---:|---:|---:|
| A | Random mean | +4.70 | [+1.28, +8.80] | 4/5 |
| A | Mean reversion | +4.04 | [−1.79, +9.78] | 4/5 |
| A | Momentum | +5.48 | [+0.32, +12.07] | 4/5 |
| B | Random mean | +4.82 | [+1.46, +9.17] | 5/5 |
| B | Mean reversion | +5.77 | [−0.78, +12.38] | 5/5 |
| B | Momentum | +4.06 | [−0.21, +10.08] | 3/5 |

Both models cleared the random comparison. Neither cleared mean reversion. B's momentum comparison also missed the primary threshold. With 20-session blocks, both cleared momentum and neither cleared mean reversion. For absolute net returns the primary intervals were [+0.13%, +7.67%] for A and [+0.35%, +8.10%] for B.

The estimates use unrounded returns. We resampled complete dates together in 5,000 draws of ten-session moving blocks within half-years to retain dependence across sectors and overlapping holdings. The intervals condition on existing forecasts and the random portfolios' daily mean. They omit model selection and multiple-testing uncertainty.

## Does B improve stock selection?

| Same sectors for A and B | B minus A, points per year | Paired 95% interval | Identical ordered pair |
|---|---:|---:|---:|
| A's three | +0.68 | [−2.29, +4.41] | 63.7% |
| B's three | +0.21 | [−2.19, +2.70] | 62.3% |
| All five | −0.10 | [−2.36, +2.41] | 57.6% |

The best observed combination, B picking stocks in A's sectors, earned +4.28%. Its advantage over A is uncertain. In the second half of 2025 both of B's calibration slopes were zero. Its fallback gave equal weight to standardized component scores and ranked sectors by cost alone. As an exploratory check, excluding that half-year from the [daily-weighted period results](portfolio.csv) changes B minus A to −0.56, −0.04 and −0.86 points respectively. The full period remains primary.

## Exposure and costs

We assigned 2% of reference capital per available sector each entry day. With five sectors that gives 10% new gross, divided equally among three or five scheduled sectors. We bought one stock, shorted a distinct stock for the same dollars and hedged with the sector ETF. The hedge per long dollar was the short stock's lagged beta minus the long stock's lagged beta. Each stock's dollar amount was `sector budget / (2 + |hedge|)`. We fixed shares from the first open through the fifth close, including four nights.

We netted positions by symbol, charged costs on trades at each open and close and charged borrow on closing net shorts for actual calendar days. Cash earned zero. Turnover averaged about 49 times reference capital a year across the main top-three portfolios. Opposite positions from overlapping entry dates can cancel, so realized gross differs even with identical entry budgets.

| Original sector choices | Gross return | Trading cost | Borrow cost | Mean realized gross | Net volatility | Net Sharpe | Worst drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | +4.77% | 0.98% | 0.19% | 45.86% | 3.31% | 1.09 | −3.18% |
| B | +4.92% | 0.98% | 0.19% | 45.68% | 3.18% | 1.18 | −2.31% |

- **Mean reversion and momentum** use the prior five completed sessions. The signal is the stock's simple return from the first open through yesterday's close less the ETF return times the stock's lagged beta. Momentum buys the largest signal and shorts the smallest among six stocks. Mean reversion reverses both positions. The rules have opposite gross profit, equal turnover and realized gross of 43.86% on A's sectors and 43.91% on B's. Borrow differs slightly. The best simple alternative across the three schedules using 20 sessions or the existing intraday divergence earned +0.28% (20-session momentum on B's sectors).
- **Independent random picks** draw uniformly from 30 ordered pairs per sector and date with seed 92026, sharing draws across schedules. Each path receives its own hedge, netting and charges. A beat 999 of 1,000 paths and B beat 1,000 of 1,000 on their respective sectors. Random positions offset more often, leaving mean gross of 31.57% and 31.90%. Mean annual gross profit was only +0.02% and +0.05% before costs.
- **Supplementary exposure check.** After seeing this difference, we randomly reassigned the six stock names once per sector per path for the entire history. This preserves every repeated pick and switch of direction. We recalculated hedges and costs. Average realized gross reached 45.68% and 45.45%, with average annual volatility of 3.29% and 3.11%. A beat 988 of 1,000 portfolios and B beat 997, unchanged when comparing net profit per unit of realized gross. These ranks describe the observed history. They do not measure the probability of future outperformance.

## Durability

| Study on each model's own sectors | A net | B net |
|---|---:|---:|
| Main through December 2025 | +2.62% | +2.32% |
| Main at 5 bp per side | +2.13% | +2.29% |
| July 2021–June 2026, expanding training | +1.01% | +1.16% |
| Same longer history through December 2025 | −0.65% | −0.52% |
| Same longer history at 5 bp per side | −0.30% | −0.14% |
| Tree models on main dates | +1.32% | +0.98% |

The longer study overlaps the main period and has uneven sector coverage early on. Across its ten half-years, A was profitable in two and B in three. Their leads over random averaged +1.96 and +2.12 points, with intervals of [−0.34, +4.57] and [−0.33, +4.73]. Simple momentum earned +0.05% and +0.09% on their respective sectors through 2025 in this longer study. Cost stresses hold the original trades fixed and retain 1% borrow.

Health care and semiconductors together contributed 2.70 points of A's 3.60% main return and 3.89 points of B's 3.76%. B lost money across the other three sectors combined. These are contributions at the original weights. The small fixed universe, adjusted auction prices, assumed borrowing availability and repeated use of the same dates limit conclusions about live profitability.

**Next experiment.** Keep A as the simpler reference and B as a challenger. Freeze both and evaluate a broader universe with membership determined from information available on each date. Use the same sector budgets, both simple benchmarks and the random control that preserves repeated picks. Reserve untouched dates for one final comparison, including cost stress and results excluding health care and semiconductors. Require a reliable gain on common sectors before crediting the correlation forecast.

## Reproduction

From the repository root with the prior data and v6 archives available, run

```powershell
.\.venv-training\Scripts\python.exe -B -W error -m scripts.stock_benchmark_experiment
.\.venv-training\Scripts\python.exe -B -W error -m unittest discover -s tests -p "test_stock_benchmark*.py"
```

The original daily portfolios matched v6 exactly. Replaying one random portfolio per schedule and study through the original accounting agreed within floating-point rounding. The runner verifies the lagged inputs, entry budgets, opposite trades and sector attribution. Detailed signals, orders and daily returns stay under `outputs/spread_return/v9/`. Returns and weights in the tables are decimals. The independent random portfolio's daily average has no reported Sharpe because averaging many portfolios reduces volatility.

- [Overview](overview.csv) · [Costs and half-years](portfolio.csv) · [Paired comparisons](comparisons.csv) · [Sector contributions](sectors.csv)
- [Random selections](random.csv) · [Repeated-pick control](persistence.csv) · [Pair overlap](overlap.csv) · [Checks and decision](summary.json) · [Hashes](manifest.json)
- [Runner](../../../scripts/stock_benchmark_experiment.py) · [Trading rules](../../../scripts/stock_benchmark_rules.py) · [Simulation](../../../scripts/stock_benchmark_random.py) · [Inference](../../../scripts/stock_benchmark_inference.py)
