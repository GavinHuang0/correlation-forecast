# Risk-adjusted ranking of three sector spreads

**Keep ranking by expected net return as the benchmark.** Combining all
three risk adjustments reduced returns and Sharpe ratios for both models.
The strongest individual result was Model B with a penalty for ETF hedge
size. Its +4.10% net return was concentrated in semiconductors and its
advantage disappeared with the longer history.

## Main test

January 2, 2024 through June 30, 2026. Annualized returns include 2 basis
points per side on traded dollars and 1% annual borrow on overnight net
shorts. A uses market and spread history. B adds the predicted change in
stock–ETF correlation and its interaction with return divergence.

| Ranking | A net | B net | A Sharpe | B Sharpe | A worst drawdown | B worst drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Expected net return | +3.60% | +3.76% | 1.09 | 1.18 | −3.18% | −2.31% |
| Sector volatility | +2.13% | +0.76% | 0.67 | 0.27 | −3.29% | −4.09% |
| ETF hedge size | +3.15% | +4.10% | 0.95 | 1.24 | −3.47% | −2.87% |
| Downside risk | +1.94% | +2.03% | 0.62 | 0.71 | −3.08% | −3.32% |
| **Combined risk, primary** | **+2.64%** | **+1.91%** | **0.83** | **0.67** | **−2.78%** | **−3.35%** |
| All five sectors, reference | +2.55% | +2.45% | 1.07 | 1.03 | −2.05% | −1.52% |

The [design](../../../config/spread_return_v6.json) and
[digest](../../../config/spread_return_v6.sha256) were fixed before the
new portfolio results. The primary comparison was combined risk versus
expected net return within each model. Support required positive net profit
and a positive lower 95% bound on the paired Sharpe improvement. Neither
passed. For a promising result we also looked for improved Sharpe without
a worse drawdown and positive net on both histories, including through 2025.

| Paired change vs expected net | Annual net change, percentage points | 95% interval | Sharpe change | 95% interval |
|---|---:|---:|---:|---:|
| A combined | −0.96 | [−2.55, +0.38] | −0.26 | [−0.73, +0.13] |
| B combined | −1.85 | [−4.13, −0.40] | −0.51 | [−1.20, −0.06] |
| A hedge size | −0.45 | [−1.16, +0.19] | −0.14 | [−0.36, +0.06] |
| B hedge size | +0.34 | [−1.13, +1.77] | +0.06 | [−0.39, +0.46] |

With combined risk, B trailed A by 0.74 points, with a paired interval
of −3.62 to +1.93 points. Under the original rule B led by 0.16 points,
with an interval of −2.73 to +3.54. Neither establishes incremental value
from the correlation forecast.

## Why the adjustment fell short

- **Lower volatility came with lower profit.** The combined rule changed
  sector membership on 153 of 605 dates for A and 221 for B. Annualized
  volatility fell from 3.31% to 3.20% and from 3.18% to 2.84%. Downside
  deviation fell from 2.13% to 2.06% and from 2.02% to 1.89%. B's worst
  drawdown still deepened by about one point.
- **Costs changed very little.** Each top-three strategy traded about
  49 times reference capital a year. B's gross return fell from 4.92% to
  3.07%. At 5 bp per side with the same trades and 1% borrow, A and B
  earned +2.13% and +2.29% under plain ranking versus +1.18% and +0.44%
  under combined risk.
- **Sector composition mattered.** B's combined rule cut semiconductor
  entries from 407 to 260. Their annual net contribution fell from 2.20
  to 0.47 points, accounting for 1.73 points of the 1.85-point decline.
  The hedge-size rule made 460 semiconductor entries. Removing that sector
  without reallocating capital left +1.43% for the hedge-size rule versus
  +1.55% for plain B. This reversal weakens the case for the hedge penalty.
- **Calibration mattered too.** In 2025 H2 both component slopes for B
  were zero. As in [v5](../v5/README.md), stock rankings then used equal
  score weights and the expected net return was entirely estimated costs.
  The risk penalties still applied. Excluding that half-year reversed B's
  hedge advantage to +3.70% versus +4.01% for plain ranking.

## Stability and controls

| Ranking | Longer A | Longer B | Longer A through 2025 | Longer B through 2025 | Tree A | Tree B |
|---|---:|---:|---:|---:|---:|---:|
| Expected net return | +1.01% | +1.16% | −0.65% | −0.52% | +1.32% | +0.98% |
| Sector volatility | +1.06% | +1.27% | −0.50% | −0.08% | +1.11% | +0.43% |
| ETF hedge size | +0.85% | +0.91% | −0.76% | −0.71% | +0.27% | +0.69% |
| Downside risk | +0.95% | +1.07% | −0.60% | −0.56% | +0.52% | +0.63% |
| Combined risk | +0.97% | +1.09% | −0.68% | −0.37% | +0.61% | +0.52% |

The longer study begins training in 2020 and evaluates July 2021 through
June 2026 over 1,254 trading days. It overlaps the main sample and has
uneven sector availability early on. The tree study keeps the main dates
and uses v4's pairwise tree models.

Each model faced 1,000 uniform random three-sector portfolios, with costs
and borrowing simulated separately for every path. The combined portfolios
beat 54.6% of paths for A and 24.0% for B, compared with 91.0% and 93.8%
for plain ranking. A second set of 1,000 controls shuffled the combined
rule's selected sector sets across dates within identical half-years and
available sector universes. This held the frequency and co-occurrence of
sectors fixed. The combined rule beat 75.5% and 55.2% of those paths.
These fractions condition on the observed history.

## Implementation

The 30-stock main universe yields 3,025 sector opportunities per model.
We froze the latest-half-year stock picks and the five-session expected
net returns per gross dollar from v5. We changed only the sector ranking.
Each morning the budget equals 2% of reference capital per available
sector. Split the total equally between the top three or all available
if fewer. This includes each pair's net ETF hedge. Full deployment has
five overlapping cohorts. Adjusted shares stay fixed from the first open
through the fifth close. Every selection earns five daytime moves and four
overnight gaps. Actual mean gross after netting and price changes ranged
from 45.2% to 46.0% among the primary sample's top-three portfolios.

All risk data stop at the previous official close.

1. **Sector volatility** uses the sample standard deviation of 63 daily
   close-to-close ETF returns.
2. **Hedge size** uses one plus half the absolute difference between the
   two stock betas. This further penalizes large ETF positions after
   accounting for their trading costs and gross capital requirements.
3. **Downside** replays the proposed long stock, short stock and current
   hedge over 126 completed overlapping five-session windows. It takes
   the root mean square of negative gross returns per dollar, counting
   positive returns as zero. The shortest available history had 121
   valid windows, and all main observations had 126.

Each measure is divided by the median across that model's eligible sectors
on the date. The combined ratio is their geometric mean. Positive estimated
returns are divided by the ratio. Negative ones are multiplied by it so
a higher risk cannot make a projected loss rank better. Zero or missing
risk receives a neutral ratio. No such substitutions were needed.

Annualized return is 252 times mean daily profit on fixed capital, with
zero cash return and no compounding. Sharpe uses daily net sample volatility.
Drawdowns are losses from peak as a fraction of reference capital. Intervals
use 5,000 paired draws of ten-session blocks within each half-year, including
both return moments for Sharpe. Twenty-session blocks give the same primary
decision. Nominal intervals condition on the fitted portfolios and omit
multiple-testing and model-selection uncertainty. No untouched period
remains locally. The fixed universe, idealized adjusted auction prices and
flat borrow assumption limit conclusions about tradability.

## Reproduction

From the project root with the prior study archives in place, run

```powershell
.\.venv-training\Scripts\python.exe -B -W error -m scripts.sector_risk_experiment
.\.venv-training\Scripts\python.exe -B -W error -m unittest discover -s tests -p "test_sector_risk*.py"
```

The v5 baseline and independent share accounting agreed to rounding error.
The runner checks attribution, gross budgets and five-session returns.
Large local files are under `outputs/spread_return/v6/`. Machine-readable
returns and weights are decimals.

- [Overview](overview.csv) · [Costs and periods](portfolio.csv) · [Paired comparisons](comparisons.csv) · [Selection and exposures](selection.csv)
- [Sector contributions](sectors.csv) · [Random controls](controls.csv) · [Checks and decision](summary.json) · [Hashes](manifest.json)
- [Risk inputs](../../../scripts/sector_risk_features.py) · [Ranking](../../../scripts/sector_risk_rank.py) · [Paired inference](../../../scripts/sector_risk_inference.py) · [Runner](../../../scripts/sector_risk_experiment.py)
