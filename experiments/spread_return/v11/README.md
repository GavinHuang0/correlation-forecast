# Experiment 11 · Which three sectors should the models trade?

**The model rankings beat random sector selection convincingly in the 50-stock sample. Their leads over momentum and trailing profitability were less certain.** Matching each model's stock picks and changing only the sector selection gave the model portfolios +1.82% for A and +2.67% for B after costs. Neither passed the full test against all four benchmarks.

## Returns with the same stocks and hedges

These are cumulative net returns from August 3 through December 28, 2026, covering 103 trading sessions and 99 entry dates. Within each column, every method had the same five candidate pairs on a date, including the same long stock, short stock and ETF hedge. The first five rows trade exactly three sectors. The model row uses each model's own forecast of net return.

| Sector selection | A's stock pairs | B's stock pairs |
|---|---:|---:|
| **Model forecast** | **+1.82%** | **+2.67%** |
| Random three, mean of 1,000 portfolios | −0.31% | +0.60% |
| Trailing 20-session strategy profit | +0.46% | +1.19% |
| 20-session ETF momentum | +0.64% | +1.56% |
| 20-session ETF mean reversion | −1.36% | +0.09% |
| All five, same total entry budget | −0.32% | +0.58% |

The [protocol](../../../config/spread_return_v11.json) and [checksum](../../../config/spread_return_v11.sha256) were fixed before computing the new benchmark returns. These dates and the original portfolios were already examined in [Experiment 10](../v10/README.md). This is a retrospective test of how sector selection contributed to those results.

### What the differences tell us

The table shows model profit minus benchmark profit in percentage points of fixed reference capital over the period. Intervals come from paired resampling of whole trading dates.

| Benchmark | A lead | A 95% interval | B lead | B 95% interval |
|---|---:|---:|---:|---:|
| Random selection | +2.13 | [+1.01, +3.96] | +2.07 | [+0.72, +4.07] |
| Trailing profit | +1.36 | [−0.58, +4.01] | +1.48 | [−0.78, +4.42] |
| Momentum | +1.18 | [−1.78, +4.94] | +1.11 | [−1.02, +4.28] |
| Mean reversion | +3.18 | [+0.81, +6.43] | +2.57 | [−0.15, +6.04] |

Each model needed positive net profit and a positive lower bound against every primary benchmark. A cleared random selection and mean reversion. B cleared random selection. Neither cleared momentum or trailing profitability. Doubling the resampling block length to 20 sessions leaves the full decision unchanged. Absolute net profit also has wide primary intervals of [−1.29%, +7.15%] for A and [−0.60%, +7.72%] for B.

- **Concentration alone explains little.** A beat 997 of 1,000 random selections, and B beat 995. The random mean was within 0.02 percentage points of trading all five for each model. Gross exposure averaged 47.68% for A and 47.65% for B, close to 47.74% and 47.50% for their random controls.
- **Timing contributed.** A second test shuffled each model's actual three-sector sets across dates, preserving sector frequencies and which sectors occurred together. A's shuffled portfolios averaged −0.73% and B's averaged approximately zero. Both models beat all 1,000 shuffles. The paired gains were +2.55 points for A [+1.54, +4.21] and +2.67 for B [+1.40, +4.60]. This test uses full-period sector frequencies solely for attribution.
- **The lead over momentum depended on a few sectors.** Semiconductors contributed 0.83 points of A's 1.18-point lead and 0.89 points of B's 1.11-point lead. Energy added 0.06 and 0.53 points respectively. For B, the other three sectors together trailed momentum by 0.31 points. Contributions use the actual positions without reallocating capital.
- **Costs were similar.** Annual turnover was about 48.4 times reference capital across the main deterministic strategies. With the original trades repriced at 5 bp per side, A earned +1.23% and B +2.07%, compared with +0.05% and +0.96% for momentum. Momentum had smaller drawdowns at the primary costs, −1.63% versus −1.83% for A and −1.52% versus −1.86% for B.

### Does B pick better sectors than A?

The +0.85-point difference between the original portfolios mixes stock and sector choices. Its interval is [−1.11, +2.47]. For a direct comparison, [Experiment 10's crossover](../v10/overview.csv) holds each model's stocks fixed and switches the sector schedule. A's sector choices returned +1.82% versus +1.14% with A's stocks, and +3.32% versus +2.67% with B's stocks. A's schedule led under either stock picker on these dates. The two schedules shared 267 of 297 entries. This comparison does not establish that B's added correlation inputs improve sector ranking.

## Do the conclusions transfer?

The 20-stock check uses only companies absent from the original training universe, with four stocks per sector. The earlier 30-stock check runs from January 31, 2024 through June 30, 2026, using 605 trading sessions and 585 entry dates after reserving the first 20 sessions of January for history. The two samples have different lengths and universes.

| Sector selection | New stocks A, period | New stocks B, period | Earlier A, annualized | Earlier B, annualized |
|---|---:|---:|---:|---:|
| Model forecast | +1.60% | +1.59% | +3.93% | +3.89% |
| Random three | −0.41% | −0.17% | +2.89% | +2.61% |
| Trailing profit | −1.72% | −0.60% | +3.09% | +3.31% |
| Momentum | +1.51% | +1.46% | +0.67% | +0.29% |
| Mean reversion | −1.35% | −1.21% | +3.97% | +3.13% |

On new companies, the lead over momentum narrowed to 0.09 points for A and 0.14 for B. On the earlier history, mean reversion narrowly beat A and the annualized leads over random were +1.04 points [−0.90, +3.05] for A and +1.29 [−0.50, +3.34] for B. The recent strong timing result therefore remains sample-dependent.

The preplanned five-session lookbacks also changed the order of the benchmarks. On the 50-stock sample, five-session momentum earned +1.15% and +0.57% for A and B, trailing profit −0.55% and +0.95%, and mean reversion −1.90% and +0.08%. In the earlier period, five-session trailing profit with B's picks earned +3.81% annualized, close to B's +3.89%.

**Next test.** Keep the original models and 20-session benchmarks frozen for a new, non-overlapping cohort and time period. Measure the same paired differences, including A's sector ranking with B's stocks, before choosing a preferred combination. Report results both with and without the two largest contributors, energy and semiconductors, at the original weights.

## Method and audit

1. **Freeze the candidates.** Use the [50-stock and new-company portfolios](../v10/README.md) and the [earlier 30-stock study](../v6/README.md). Model A uses market and spread history. B adds predicted stock–ETF correlation changes and their interaction with spread divergence. The archived expected net return per dollar of gross exposure determines the original ranking. B's known 124-date fallback in 2025 H2 retains its cost-only sector ranking.
2. **Build comparable histories.** Simulate each model's five sectors continuously, allocating 2% new gross per sector at each entry. Rank sectors by the last 20 official sessions of marked daily profit after costs and borrow through yesterday's close. This includes partial gains on open trades and results from sectors the model skipped. July 2026 supplied 22 prior sessions using the frozen models trained and calibrated through June. The earlier study uses its own first 20 sessions. Every evaluated portfolio starts flat. No warmup position earns profit in an evaluated portfolio.
3. **Rank ETF returns.** Momentum chooses the largest adjusted ETF close-to-close returns from the close 21 sessions before entry through yesterday's close. Mean reversion chooses the smallest. Break ties alphabetically. Repeat with five sessions. Neither rule changes stock direction.
4. **Match trading.** Divide 10% new gross equally among three sectors, including ETF hedge dollars. Buy and short equal stock dollars and size the ETF using the difference in lagged stock betas. Keep shares fixed from the first open through the fifth close, including four nights. Net by symbol within each auction. Charge 2 bp per side and 1% annual borrow on closing net shorts for actual calendar days. Cash earns zero. Realized gross can vary slightly after netting. The all-five reference uses 2% per sector.
5. **Simulate and compare.** Draw three sectors uniformly without replacement per date, pairing draws across models. Independently shuffle actual subsets within each half-year for the timing check. Reprice every simulation before averaging. Path ranks describe the observed price history. The 95% intervals use 5,000 paired moving-block draws of ten consecutive sessions within each fold and condition on the fitted models and daily random means. They omit multiple-testing and model-selection uncertainty. Annualized results use 252 times mean daily profit on fixed capital.
6. **Reconcile.** All 4,950 archived correlation forecasts and 1,980 sector-level candidate pairs across the two recent studies matched the replay. Daily cash flows and exposures matched the original portfolios exactly before any historical warmup trimming. A separate batch engine reconciled the deterministic portfolios to rounding error.

## Reproduction

From the repository root with the original v6 and v10 archives and v10 data snapshot available, run

```powershell
.\.venv-training\Scripts\python.exe -B -W error -m scripts.sector_benchmark_experiment
.\.venv-training\Scripts\python.exe -B -W error -m unittest discover -s tests -p "test_sector_benchmark*.py"
```

The first run builds the July inputs. Subsequent runs verify the cache. The full local ranks, weights and daily results stay in `outputs/spread_return/v11/`. Returns in CSV files are decimals. Use `total_net` in the overview and `mean_net` in the random controls for period returns. The comparisons file gives both period differences and annualized differences.

- [Overview](overview.csv) · [Paired comparisons](comparisons.csv) · [Random portfolios](controls.csv) · [Costs and half-years](portfolio.csv)
- [Sector attribution](sectors.csv) · [Selection overlap](selection.csv) · [Monthly returns](monthly.csv) · [Checks](summary.json) · [Hashes](manifest.json)
- [Input reconstruction](../../../scripts/sector_benchmark_inputs.py) · [Ranking](../../../scripts/sector_benchmark_rules.py) · [Runner](../../../scripts/sector_benchmark_experiment.py) · [Inference](../../../scripts/sector_benchmark_inference.py)
