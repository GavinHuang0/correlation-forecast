# Does older training history explain the instability?

**Limiting the ranking models to two years of training did not solve the
problem.** From July 2021 through June 2026, expanding training earned
+1.01% annually for A and +1.16% for B after costs. Rolling training
lost 0.46% and 0.24%. Both approaches lost money through December 2025.

The [risk ranking](../v6/README.md) and [position sizing](../v7/README.md)
studies left a large gap between the main and longer tests. Those tests
changed both the training data and the dates traded. This follow-up
[fixed a single alternative window](../../../config/spread_return_v8.json)
before running it. We measured the training change on identical trading
dates and split the results by evaluation period.

## Returns on matched dates

Each cell is an annualized net return. The top three sectors are ranked
by expected net return per gross dollar and allocated equal gross amounts.
The periods overlap and are shown for attribution.

| Trading period | A expanding | A rolling | B expanding | B rolling |
|---|---:|---:|---:|---:|
| July 2021–December 2023 | −2.00% | −1.13% | −2.08% | −1.51% |
| January 2024–December 2025 | +1.04% | +0.58% | +1.43% | +0.14% |
| January–June 2026 | +16.29% | −1.34% | +16.67% | +4.75% |
| January 2024–June 2026 | +4.04% | +0.21% | +4.43% | +1.04% |
| July 2021–December 2025 | −0.65% | −0.37% | −0.52% | −0.78% |
| **July 2021–June 2026** | **+1.01%** | **−0.46%** | **+1.16%** | **−0.24%** |

**The latest half-year changes the conclusion.** When trained on expanding
data from 2020, the strong January–June 2026 results more than offset all
prior losses. Rolling training produced smaller losses in 2021–23, then
fell behind. The original v6 main study also used expanding training but
started in February 2023. On the same 2024–26 dates it earned +3.60% and
+3.76%, or +2.62% and +2.32% through 2025. The effect of including earlier
training data therefore depends on the evaluation period.

## Risk and uncertainty

| Model and training | Full net | Sharpe | Worst drawdown | All sectors net |
|---|---:|---:|---:|---:|
| A expanding | +1.01% | 0.34 | −6.44% | +0.44% |
| A rolling | −0.46% | −0.16 | −7.10% | +0.16% |
| B expanding | +1.16% | 0.39 | −5.78% | +0.61% |
| B rolling | −0.24% | −0.08 | −9.02% | +0.50% |

Rolling minus expanding annual returns were −1.47 percentage points for
A with a paired 95% interval of [−4.06, +0.96] and −1.40 for B
[−4.10, +1.12]. The corresponding Sharpe differences were −0.50
[−1.32, +0.33] and −0.47 [−1.31, +0.35]. The point estimates favor
expanding training, but all four intervals include zero.

## What changed

The expanding study uses all eligible ranking data from January 2020.
Rolling training uses at most the four most recent half-years before a
separate half-year used for calibration. We refitted the intraday and
overnight pairwise stock rankers for each test block, retaining the
original out-of-sample correlation forecasts for B. Only the downstream
training history changed. No future outcomes enter fitting, calibration,
hedging or entry decisions. In the first three test blocks both training
histories coincide. The runner verifies their forecasts' selected pairs,
ranks, expected net returns, sizes and daily portfolio marks.

Model A uses market and spread history. B adds the correlation forecast
change and its interaction with divergence. If both calibration slopes
vanish, the original stock-selection fallback and cost-only sector ranking
remain in effect. The number of such blocks can change with the fit.
The [training table](training.csv) records the windows and fallback flags.

The test retains v6's eligible sectors, five-session fixed-share trades,
2 bp per side and 1% annual calendar-day borrow. Early coverage is uneven.
Results use fixed reference capital, include all 1,254 trading days and
use 5,000 paired moving-block samples within half-years, with ten-session
blocks and twenty-session sensitivity. The history has already been
examined and the comparisons are exploratory.

## Research decision

Keep the plain expected-net top-three strategy with equal allocations as
the reference. Do not select a training cutoff or a risk penalty based on
these dates. The next useful evidence is a genuinely unseen period with
timestamped forecasts and observed execution and borrow costs. The
available price, calendar and forecast archives end in June 2026.

## Reproduction

From the repository root with the v6 archives available, run

```powershell
.\.venv-training\Scripts\python.exe -B -W error -m scripts.sector_history_experiment
.\.venv-training\Scripts\python.exe -B -W error -m unittest tests.test_sector_history_experiment
```

[Runner](../../../scripts/sector_history_experiment.py) · [Protocol digest](../../../config/spread_return_v8.sha256) · [Overview](overview.csv) · [Costs and periods](portfolio.csv) · [Paired intervals](comparisons.csv) · [Checks](summary.json) · [Hashes](manifest.json)

The files use decimal returns. Local scores, pairs and daily returns are
under `outputs/spread_return/v8/`.
