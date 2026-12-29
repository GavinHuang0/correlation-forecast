# Which forecast helps a five-session spread?

**Combining the two forecasts gave the highest net return of the three
planned approaches in the main test. Neither model established a reliable
advantage over both individual forecasts.** Pooling more calibration data
made the weights steadier, but both models earned more using only the
latest half-year to set weights. On the longer history, both stabilized
portfolios lost money even before costs.

## Main result

Annualized returns after costs, January 2, 2024 through June 30, 2026.
The signal determines which stocks to buy and short. In every row the
portfolio holds fixed stock and sector ETF shares from the first open to
the fifth close, earning **five intraday moves and four overnight gaps**.

| Ranking signal | A net | B net | A mean gross exposure | B mean gross exposure |
|---|---:|---:|---:|---:|
| Intraday only | +0.36% | −0.41% | 44.19% | 44.04% |
| Overnight only | −0.31% | −0.53% | 45.73% | 45.53% |
| **Combined, stabilized calibration** | **+0.69%** | **+1.31%** | **44.08%** | **43.97%** |
| Combined, equal score weights | +0.50% | +0.41% | 44.44% | 44.18% |
| Combined, latest half-year calibration | +2.55% | +2.45% | 44.49% | 43.73% |

Model A uses stock and market history, spread characteristics and trailing
correlations. Model B adds the forecast change in regular-session stock–ETF
correlation and its interaction with return divergence. We reused the
[v3 fixed-hedge inputs and ranking models](../v3/README.md). The main study
uses linear pairwise rankers, 30 stocks, five sectors, 605 entry dates and
625 trading days. Every matched strategy traded all 3,025 sector opportunities.

**Exposure was matched at entry.** Each sector received exactly 2% of
reference capital in gross positions per entry date, including the ETF.
For a net hedge ratio equal to short-stock beta minus long-stock beta, the
allocation to each stock was 2% divided by two plus the absolute hedge ratio.
Five sectors and five overlapping cohorts imply a 50% gross budget at full
deployment. Offsetting positions across cohorts, price moves and the days
when positions build up or expire explain the realized figures above.
Dividing net returns by mean gross gives the same ordering of the three
main approaches for each model. We never used future exposure to size trades.

To match opportunities we removed the model-specific cost threshold from
all five rows. The separate v3 reference retained its original screen,
sizing and cash balances. It reproduced +3.98% for A and +3.84% for B at
52.44% and 46.90% mean gross. That comparison changes several decisions
at once and cannot isolate how much value the threshold added.

## What changed with calibration?

For each half-year the models were fitted on earlier history, ending
before the preceding validation half-year. Each component was scaled by
the root mean square of its top-minus-bottom score gaps on validation
data. We measured how much realized component return accompanied one
unit of standardized score gap. Each validation block used the model
trained before that block. No test-period outcomes were used to set weights.

The stabilized rule averages these signed estimates across up to four
distinct validation half-years, starting with one. Negative averages get
zero weight. After normalizing the two weights, the rule moves them halfway
toward 50/50. The latest-only control uses one block without that final
adjustment. Both rules use equal weights when neither estimate is positive.
This fallback applied to the latest-only B control in 2025 H2, when the
original v3 strategy held cash. A positive rescaling of one score alone
does not change which stocks rank first and last.

| Test half-year | A stable day weight | A latest day weight | B stable day weight | B latest day weight | A stable net | B stable net |
|---|---:|---:|---:|---:|---:|---:|
| 2024 H1 | 75% | 100% | 75% | 100% | +0.80% | +1.63% |
| 2024 H2 | 75% | 100% | 75% | 100% | −0.12% | −0.36% |
| 2025 H1 | 75% | 75.3% | 75% | 74.9% | +2.22% | +1.07% |
| 2025 H2 | 75% | 100% | 75% | 50% | +1.85% | +3.09% |
| 2026 H1 | 75% | 0% | 50% | 0% | −1.28% | +1.12% |

The mean absolute change in the intraday weight fell from 37.4 to 0
percentage points for A and from 25.0 to 6.25 for B. The latest-only rule
switched entirely to the overnight signal in 2026 H1. That signal earned
+6.55% and +5.55% annualized that half-year, after losing 8.69% and 9.01%
annualized in 2025 H1. Through 2025 the latest-only control led the stable
rule by just 0.40 and 0.33 points annually. The final half-year widened
those leads to 1.86 and 1.14 points over the full test.

## Where the profits came from

Day and night contributions below are annualized before costs. The
simulation charges 2 basis points per side on each stock and ETF trade,
plus 1% annual borrow on net short positions per calendar day. Cash earns
zero. Annualized net equals 252 times mean daily profit on fixed reference
capital. Figures are rounded.

| Model and signal | Day | Night | Costs | Net Sharpe | Worst drawdown |
|---|---:|---:|---:|---:|---:|
| A intraday | +1.46% | +0.07% | 1.17% | 0.14 | −3.85% |
| A overnight | +2.12% | −1.28% | 1.16% | −0.12 | −7.50% |
| A stabilized | +2.39% | −0.53% | 1.17% | 0.28 | −2.39% |
| A latest | +2.66% | +1.06% | 1.16% | 1.07 | −2.05% |
| B intraday | +1.02% | −0.27% | 1.17% | −0.16 | −4.15% |
| B overnight | +1.71% | −1.08% | 1.16% | −0.20 | −7.50% |
| B stabilized | +2.38% | +0.10% | 1.17% | 0.53 | −2.61% |
| B latest | +2.69% | +0.92% | 1.16% | 1.03 | −1.52% |

- The overnight-only rankings had negative average rank correlations with
  realized overnight returns (−0.017 for A and −0.019 for B). Both lost
  money overnight. Their positive daytime contribution partly offset that loss.
- The stabilized forecasts correctly ordered 51.18% and 50.98% of full
  five-session stock pairs. For A, the latest-only rule had similar accuracy
  at 51.14%, yet its average realized top-minus-bottom spread was 34.0 bp
  versus 15.9 bp for the stable rule. Getting the largest moves right
  matters more to this portfolio than the average across all pairs.
- At 5 bp per side and 1% borrow, the stabilized portfolios fell to −0.77%
  and −0.15%. The latest-only controls earned +1.09% and +0.99%. These
  scenarios reprice the same trades. Break-even side costs for the stable
  rule were 3.42 bp for A and 4.69 bp for B.
- Removing each sector in turn without reallocating its budget left stable
  annual net returns of +0.11% to +1.08% for A and +0.68% to +1.46% for B.
  Excluding semiconductors reduced the latest-only returns to +1.31% and
  +0.56%, versus +1.08% and +0.88% for the stable rule.

## Statistical decision

The [locked design](../../../config/spread_return_v4.json) required the
stabilized combination to beat each single forecast in at least three of
five half-years and have a positive lower 95% bound against each. **Both
models failed.** Returns against cash also remained uncertain, with 95%
intervals of [−1.82%, +3.74%] for A and [−1.21%, +4.45%] for B.

| Paired difference, annual percentage points | Change | 95% interval | Half-years improved |
|---|---:|---:|---:|
| A stabilized minus intraday | +0.34 | [−1.49, +2.26] | 3/5 |
| A stabilized minus overnight | +1.01 | [−2.57, +5.06] | 2/5 |
| B stabilized minus intraday | +1.72 | [−0.51, +4.09] | 3/5 |
| B stabilized minus overnight | +1.84 | [−1.73, +5.83] | 3/5 |
| B stabilized minus A stabilized | +0.62 | [−1.01, +2.31] | 3/5 |
| A stabilized minus latest | −1.86 | [−4.52, +0.63] | 1/5 |
| B stabilized minus latest | −1.14 | [−3.42, +1.06] | 1/5 |

We resampled complete trading dates in 5,000 paired draws of consecutive
ten-session blocks within each half-year. Twenty-session blocks gave the
same decision. The latest-only controls had positive nominal intervals
against cash, [+0.16%, +5.44%] and [+0.01%, +5.55%]. Those intervals are
conditional on the fitted portfolios and omit model-selection uncertainty
and adjustment for multiple comparisons. These dates informed earlier
research. The recent control needs independent confirmation.

## Longer history and nonlinear sensitivity

| Signal | Longer linear A | Longer linear B | Main dates, tree A | Main dates, tree B |
|---|---:|---:|---:|---:|
| Intraday | −1.36% | −1.45% | −0.68% | −1.27% |
| Overnight | −1.47% | −0.94% | +1.45% | +1.22% |
| Stabilized | −2.05% | −1.74% | +1.36% | +0.82% |
| Equal | −1.32% | −1.10% | +1.39% | +0.33% |
| Latest | +0.44% | +0.61% | +0.54% | −0.14% |

The longer linear study trains from 2020 and evaluates July 2021 through
June 2026 on 1,254 trading days. It overlaps the main test and changes
both the training history and the set of eligible sectors in earlier years.
Stabilized gross returns were −1.02% and −0.70%. The latest-only rule beat
the stabilized rule in nine of ten half-years for each model, yet through
2025 it still earned −0.67% and −0.53% after costs. The tree sensitivity
reverses the ranking of the calibration rules. Neither approach has
demonstrated dependable profits across these settings.

## Next experiment

Keep the latest-only combination as a research control. Isolate trade
selection by comparing its highest expected **net** spreads against all
sector pairs on the same dates, with the same daily dollar budget, fixed
hedges and five-session holdings. Include a control that chooses the same
number of sectors at random to measure the effect of concentration. A
separate cash-permitted portfolio can measure the benefit of skipping weak
days. Freeze the rules before a fresh evaluation period. The current
backtests use a fixed universe, idealized adjusted opening and closing
prices, constant charges and assumed short availability. Actual execution
and borrow costs remain unverified.

## Reproduction and evidence

From the repository root, with the [v3 local archives](../v3/README.md)
and training environment in place, run

```powershell
.\.venv-training\Scripts\python.exe -B -W error -m scripts.matched_spread_experiment
.\.venv-training\Scripts\python.exe -B -W error -m unittest discover -s tests -p "test_matched_spread*.py"
```

The runner verifies prior hashes, rebuilds validation and test scores,
and checks entry budgets, the v3 reference, fold-level returns and sector
totals. The archived raw scores and screened daily returns matched exactly
across all studies. The latest-only rule recovered all 5,430 main v3
unscreened pairs outside the fallback period. A repeat run reproduced the
CSV results, positions and daily returns byte for byte.

- [Overview](overview.csv) · [Full portfolio and cost grid](portfolio.csv) · [Paired comparisons](comparisons.csv)
- [Weights and validation dates](calibration.csv) · [Ranking accuracy](ranking.csv) · [Sector contributions and exclusions](sectors.csv)
- [Summary and checks](summary.json) · [File hashes](manifest.json) · [Protocol digest](../../../config/spread_return_v4.sha256)
- [Ranking and calibration](../../../scripts/matched_spread_rank.py) · [Runner](../../../scripts/matched_spread_experiment.py) · [Inference](../../../scripts/matched_spread_metrics.py)

CSV and JSON returns and weights are decimals. The full local positions,
entry pairs, raw scores and daily marks remain under `outputs/spread_return/v4/`.
