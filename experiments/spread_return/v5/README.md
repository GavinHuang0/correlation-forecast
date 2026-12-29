# Does selecting sectors improve five-session spread returns?

**Trading the two highest-ranked sectors lowered net returns and raised
risk for both models.** Neither cleared the planned test against all five
sectors and against random two-sector selections. The three-sector
alternative performed better in the main backtest. Its advantage remains
uncertain, and much of its longer-history profit came in early 2026.

## Main comparison

The January 2024 to June 2026 test uses the same 30 stocks, 605 entry dates,
625 trading days and [latest-half-year calibration](../v4/README.md) as v4.
Model A uses market and spread history. Model B adds the forecast change
in stock–ETF correlation and its interaction with return divergence.
Every strategy holds stock and hedge shares fixed from the first open to
the fifth close, including four overnight gaps.

Returns and volatility are annualized on fixed reference capital. Net
returns include 2 basis points per side on traded dollars and 1% annual
borrow on overnight net shorts. Drawdowns measure losses from the running
peak as a fraction of reference capital.

| Sector rule | A net | B net | A volatility | B volatility | A Sharpe | B Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| All five | +2.55% | +2.45% | 2.39% | 2.39% | 1.07 | 1.03 |
| **Highest two, primary** | **+2.10%** | **+2.17%** | **4.19%** | **3.65%** | **0.50** | **0.60** |
| Highest one | +0.43% | +0.24% | 6.07% | 4.99% | 0.07 | 0.05 |
| Highest three | +3.60% | +3.76% | 3.31% | 3.18% | 1.09 | 1.18 |
| Highest two, skip nonpositive estimates | +1.66% | +2.12% | 3.88% | 3.07% | 0.43 | 0.69 |

**Concentration was costly.** The top-two rule increased the largest
single-symbol exposure from 5.34% to 13.35% for A and 12.71% for B.
Worst drawdowns deepened from −2.05% to −5.19% for A and from −1.52%
to −4.14% for B. The all-sector and top-two portfolios each traded about
49 times reference capital per year. With the same budget, fewer and larger
positions saved almost nothing in trading costs.

**B's incremental benefit was small.** B led A by 0.07 percentage points
with two sectors and 0.16 points with three. The respective paired 95%
intervals were [−4.25, +4.06] and [−2.73, +3.54] points. The experiment
does not establish that including the correlation forecast improves selection.

## Controlling exposure and concentration

Each morning the all-sector rule assigns 2% gross to each available sector,
including the ETF. With five available sectors, the total new gross is 10%.
The top-two rule divides this into two equal 5% allocations. The one- and
three-sector rules divide the same budget by their respective counts.
If fewer sectors are available, the selected count cannot exceed that number.
There is no resizing after entry. Netting across overlapping positions,
price changes and days when positions build up and expire affect realized
gross. Average gross was 44.49% and 43.73% for A and B trading all sectors,
46.30% and 46.24% with two, and 45.86% and 45.68% with three.

We separately simulated and charged costs on **1,000 portfolios per
control and model**, retaining the model's actual stock pair for each date
and sector. Uniform random controls draw distinct sectors every morning
using the same draws across models. The timing control shuffles entire
selected sets across dates within each half-year and available sector
universe. It preserves sector frequencies and which sectors were chosen
together. The shuffle uses historical frequencies, so it serves only as a
diagnostic.

| Two-sector comparison | A | B |
|---|---:|---:|
| Actual net | +2.10% | +2.17% |
| Mean net of uniform random portfolios | +2.59% | +2.45% |
| Fraction of uniform random portfolios beaten | 34.6% | 41.4% |
| Mean net with selected sets shuffled across dates | +2.44% | +3.30% |
| Fraction of shuffled portfolios beaten | 36.5% | 16.3% |
| Mean volatility of uniform random portfolios | 3.03% | 3.06% |
| Mean volatility with selected sets shuffled | 3.73% | 3.38% |

The selected sectors lost ground even to portfolios with the same sector
frequencies. Health care accounted for 1.24 of A's 2.10 net points and
1.74 of B's 2.17 points. Removing it without reallocating capital left
+0.87% and +0.43%. The [sector table](sectors.csv) gives each contribution
and the result excluding that sector.

## How the choices were made

The [protocol](../../../config/spread_return_v5.json) was
[locked](../../../config/spread_return_v5.sha256) before measuring the new
returns. For each sector, we kept v4's latest-calibration long and short
stocks. We subtracted the short stock's calibrated forecast from the long
stock's, adding their intraday and overnight forecast differences. We used
the return estimates in dollars from the previous validation half-year.
The normalized ranking scores alone have no dollar interpretation.

With one dollar per stock, let `h` equal short-stock beta minus long-stock
beta, and let `D` be the calendar days from entry to exit. The formula
ranks expected profit per gross dollar, accounting for different ETF sizes.

```text
gross dollars = 2 + |h|
expected cost = 2 × 0.0002 × gross dollars + 0.01 × D / 365 × (1 + max(−h, 0))
expected net per gross dollar = (forecast difference − expected cost) / gross dollars
```

The selected stock amount is the sector allocation divided by gross dollars.
Each stock amount is paired with an ETF position of that amount times `h`.
No outcomes enter selection. Actual charges use net trades at each auction
and calendar-day borrow on closing short values, including weekends.
Annual net equals 252 times mean daily gains, including days in cash.

The primary rule fills both slots even if the second forecast is negative.
The cash alternative skips nonpositive slots without reallocating them. It
filled 947 of 1,210 slots for A and 744 for B. Uniform draws matching the
cash strategy's exact dates, counts and budgets earned +2.49% and +1.79%.
The cash rule therefore trailed its matched control for A and modestly
outperformed for B. Both differences had intervals spanning zero.

**Calibration exception.** Both B component slopes fell to zero in 2025 H2.
As in v4, equal standardized score weights still determine the stock picks.
With no positive dollar forecast, the mandatory sector ranking then uses
only costs and the cash rule skips all entries. On that half-year B earned
+0.01% annualized with two sectors against +3.38% with all five. Excluding
those 124 entry dates reverses B's comparison to +2.73% versus +2.21%.
A had no such fallback in the main sample. The full sample remains primary.

## Why the third sector mattered

The expected ordering did not carry through to realized gains. The table
shows **five-session basis points per dollar of gross entry exposure**
averaged across 605 dates. The realized column deducts the same estimated
stand-alone costs used for ranking to keep opportunities comparable.
The portfolio tables above use actual simulated trading and borrow charges.

| Rank by expected net | A expected | A realized less estimated cost | B expected | B realized less estimated cost |
|---|---:|---:|---:|---:|
| 1 | 6.29 | 1.74 | 8.18 | 0.97 |
| 2 | 3.10 | 15.46 | 4.54 | 16.83 |
| 3 | 1.28 | 26.99 | 2.48 | 28.33 |
| 4 | −0.10 | 7.89 | 0.74 | 4.96 |
| 5 | −1.49 | 0.04 | −0.90 | −1.06 |

Both models were better at identifying a weak bottom group than at
ordering the leaders in this sample. The three-sector result depends on
including the unusually profitable third-ranked opportunities. Excluding
B's fallback half-year leaves its third rank ahead of its first. This is
a diagnosis of the current scores, and it gives no forward evidence that
rank three itself should be traded preferentially.

## Uncertainty and robustness

The main rule required positive lower paired 95% bounds against both
all sectors and uniform random two, alongside improvements in at least
three of five half-years against each. **Neither model passed.** We used
5,000 paired resamples of complete dates in moving blocks of ten trading
days within each half-year. Twenty-day blocks gave the same decision.
The table reports annual percentage points. Differences use full precision
before rounding.

| Selection minus benchmark | Change | Paired 95% interval | Half-years improved |
|---|---:|---:|---:|
| A two minus all | −0.45 | [−3.43, +2.88] | 3/5 |
| A two minus random two | −0.48 | [−3.45, +2.82] | 3/5 |
| B two minus all | −0.28 | [−3.34, +2.68] | 2/5 |
| B two minus random two | −0.28 | [−3.35, +2.67] | 2/5 |
| A three minus all | +1.04 | [−0.80, +2.98] | 4/5 |
| A three minus random three | +1.04 | [−0.83, +2.95] | 4/5 |
| B three minus all | +1.30 | [−0.39, +3.29] | 4/5 |
| B three minus random three | +1.29 | [−0.41, +3.26] | 4/5 |

The three-sector portfolios beat 91.0% and 93.8% of random portfolios on
the observed dates. Those fractions measure selection variation on a fixed
history. The paired intervals measure uncertainty across dates and include
zero for each advantage over all sectors or random three. The nominal
intervals for three-sector returns against cash were [+0.13%, +7.67%]
and [+0.35%, +8.10%]. At 5 bp per side with 1% borrow, the three-sector
portfolios returned +2.13% and +2.29%, versus +1.09% and +0.99% for all.

### Secondary studies

The longer linear study trains from 2020 and tests July 2021 through June
2026 with uneven sector coverage in earlier years. It overlaps the main
dates. The tree study replaces the linear ranker with the v4 tree model.

| Sample | A all | A two | A three | B all | B two | B three |
|---|---:|---:|---:|---:|---:|---:|
| Main linear | +2.55% | +2.10% | +3.60% | +2.45% | +2.17% | +3.76% |
| Longer linear | +0.44% | +0.87% | +1.01% | +0.61% | +1.03% | +1.16% |
| Tree, main dates | +0.54% | +1.36% | +1.32% | −0.14% | −0.64% | +0.98% |

The main three-sector comparison was a planned sensitivity. We added
[longer-history and tree checks for three sectors](exploratory_top3/overview.csv)
and its [timing controls](exploratory_top3/controls.csv) **after seeing the
main results**. Three sectors beat all in both extensions, but the paired
intervals still span zero. The longer linear study through December 2025
earned −0.65% and −0.52% for three sectors, and −1.19% and −0.98% for two.
The latest half-year materially affects the conclusion.

## Research decision

Keep all sectors as the benchmark. Freeze the three-sector rule as a
candidate for fresh data. Next test whether screening out weak forecasts
helps after accounting for sector volatility and the size of the ETF hedge.
Use the same forecast dates and risk budget for the comparison and assess
whether the largest expected returns actually predict the largest realized
gains. Avoid retuning the sector count on these dates.

These are development backtests on a fixed universe. Confidence intervals
condition on the fitted forecasts and do not adjust for trying multiple
rules on previously examined data. Adjusted auction prices, constant fees
and flat short costs omit real fills, market impact, financing and borrow
availability.

## Reproduction

From the repository root with the v4 archives available, run

```powershell
.\.venv-training\Scripts\python.exe -B -W error -m scripts.sector_selection_experiment
.\.venv-training\Scripts\python.exe -B -W error -m scripts.audit_sector_selection
.\.venv-training\Scripts\python.exe -B -W error -m unittest discover -s tests -p "test_sector_selection*.py"
```

Daily all-sector results reproduced v4 exactly. Separate fixed-share
accounting for the randomized portfolios reproduced the deterministic
strategies within 3 × 10⁻¹⁶. The rerun reproduced all result tables and
positions byte for byte. Large files remain in `outputs/spread_return/v5/`.
Machine-readable returns and weights are decimals.

- [Overview](overview.csv) · [Cost and period breakdown](portfolio.csv) · [Paired intervals](comparisons.csv) · [Random controls](controls.csv)
- [Sector contributions](sectors.csv) · [Opportunity ranking](ranking.csv) · [Summary](summary.json) · [Manifest](manifest.json)
- [Selection](../../../scripts/sector_selection.py) · [Runner](../../../scripts/sector_selection_experiment.py) · [Random draws](../../../scripts/sector_selection_draws.py) · [Accounting](../../../scripts/sector_selection_random.py) · [Inference](../../../scripts/sector_selection_inference.py)
- [Exploratory checks](../../../scripts/audit_sector_selection.py) · [Additional comparisons](exploratory_top3/comparisons.csv) · [Additional manifest](exploratory_top3/manifest.json)
