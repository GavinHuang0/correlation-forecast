# Five-session spreads with separate daytime and overnight forecasts

**Keep separate forecasts with a fixed ETF hedge as the research benchmark.**
This combination earned **+3.98% for Model A and +3.84% for Model B**
annualized after costs from January 2024 through June 2026. Changing the ETF
hedge at each open and close reduced returns on those same stock picks.
Allowing the models to pick stocks specifically for that hedge reduced
returns further, to **+0.88% and +0.08%**. Neither model passed the
[planned test](../../../config/spread_return_v3.json).

The evidence is exploratory. The longer test earned only +1.26% and +0.98%
with the split forecasts and fixed hedge. Through December 2025 those
longer-history returns were +0.14% and −0.02%. A large fraction of the
apparent profit comes from one recent half-year.

## What changed the result?

Model A ranks stocks using market history, spread behavior and historical
correlation. Model B also uses the saved out-of-sample forecast of how
regular-session stock–ETF correlation will change and its interaction with
return divergence. Each day, each model can buy the highest-ranked stock
and short the lowest-ranked stock in each of five sectors. Every accepted
stock position stays open for five trading sessions, including four nights.

These are annualized net returns on fixed reference capital. The simulation
charges **2 basis points per side** on actual stock and ETF trades plus
**1% annual borrow** on net short positions carried overnight. All 625
trading days enter the average, including days in cash.

| Forecast and selection rule | ETF hedge | A net | B net |
|---|---|---:|---:|
| Prior [v2](../v2/README.md) screened picks | Fixed | +2.35% | −0.71% |
| Same v2 picks and stock sizes | Daily | +2.63% | −0.56% |
| Same v2 picks and stock sizes | Day and night | +2.52% | −0.59% |
| One combined return target, richer inputs | Fixed | −0.53% | +0.53% |
| **Separate day and night forecasts** | **Fixed** | **+3.98%** | **+3.84%** |
| Same split-forecast picks and stock sizes | Daily | +3.82% | +3.61% |
| Same split-forecast picks and stock sizes | Day and night | +3.51% | +3.43% |
| Separate forecasts retrained for daily hedge | Daily | +4.30% | +1.26% |
| **Separate forecasts retrained for day and night hedges, primary test** | **Day and night** | **+0.88%** | **+0.08%** |

**Separating the forecasts helped in the main sample.** Compared with a
single total-return model using identical inputs and the same fixed hedge,
the split approach added 4.51 percentage points for A and 3.31 for B.
The paired 95% intervals were [+0.74, +8.89] and [+0.11, +8.15] points.
This comparison includes the effect of separately calibrating the two
scores on which trades pass the cost screen.

**Switching hedges added costs with little change in risk.** Holding the
split picks fixed, switching between daytime and overnight hedges increased
annual ETF turnover from 7.4× to 24.0× reference capital for A and from
6.5× to 19.9× for B. Net volatility changed by less than 0.02 percentage
points for each. The net cost of the switch was 0.46 points for A and
0.41 for B, including 0.34 and 0.28 points of additional trading and borrow
charges. Both paired intervals included zero. On the prior v2 picks the
same hedge change helped slightly, by 0.17 and 0.12 points.

**Reselecting stocks caused the larger drop.** With the day and night hedge
already in place, retraining on that hedge's returns and adjusting the
screen and sizes reduced annual net returns another 2.64 points for A
and 3.35 for B. For A the daily refit earned +4.30%, but the daily hedge
on unchanged split picks actually cost 0.16 points. The refit improved on
the fixed split portfolio by 0.33 points with a paired interval of
[−2.11, +2.81].

**B's improvement over its own baseline gives little evidence that the
correlation forecast adds value.** Under the fixed split design, B trailed
A by 0.14 points with a paired interval of [−2.89, +2.93]. For context,
the earlier v1 picks held continuously with a fixed hedge earned +2.55%
and +4.55% on these dates. Those controls had roughly 95% average gross
exposure versus 52% and 47% for the new fixed split portfolios.

## Where did the returns come from?

Day and night columns are gross annual contributions from the same continuous
positions. Costs include both execution and borrow, shown as a deduction.
Volatility and Sharpe use daily net returns. Drawdowns measure losses from
the running peak as a fraction of reference capital. Figures are rounded.

| Model and approach | Day | Night | Costs | Net | Volatility | Sharpe | Worst drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · split, fixed | +2.92% | +2.41% | 1.35% | +3.98% | 4.02% | 0.99 | −4.63% |
| B · split, fixed | +4.12% | +0.94% | 1.23% | +3.84% | 3.67% | 1.04 | −2.31% |
| A · daily refit | +3.84% | +1.67% | 1.21% | +4.30% | 3.71% | 1.16 | −2.42% |
| B · daily refit | +2.77% | −0.14% | 1.38% | +1.26% | 4.05% | 0.31 | −6.28% |
| A · day and night refit | +1.17% | +1.12% | 1.41% | +0.88% | 4.14% | 0.21 | −5.25% |
| B · day and night refit | +1.41% | +0.00% | 1.34% | +0.08% | 3.90% | 0.02 | −7.53% |

At 5 bp per side and 3% borrow, the fixed split portfolios still earned
+1.84% and +1.90% on the main dates. The day and night refits fell to
−1.33% and −2.02%. These stress tests reprice the same trades.

## Decision and uncertainty

The [protocol](../../../config/spread_return_v3.json) was
[locked](../../../config/spread_return_v3.sha256) before examining the new
returns. The designated day and night refit had to beat its own v2 screened
portfolio in at least three of five half-years with a positive lower bound
on the paired 95% interval. The table separates profit against cash from
improvement over v2. Changes and their intervals are in annual percentage
points.

| Model and approach | 95% interval for net return | Change vs v2 | Paired 95% interval for change | Half-years improved |
|---|---:|---:|---:|---:|
| **A · day and night refit** | [−3.12%, +5.50%] | −1.47 | [−7.66, +5.23] | 2/5 |
| **B · day and night refit** | [−3.79%, +4.76%] | +0.79 | [−3.86, +6.45] | 2/5 |
| A · split, fixed | [−0.21%, +8.90%] | +1.63 | [−3.97, +8.15] | 3/5 |
| B · split, fixed | [+0.15%, +8.65%] | +4.54 | [+0.71, +9.94] | 3/5 |
| A · daily refit | [+0.64%, +8.91%] | +1.96 | [−3.63, +8.44] | 3/5 |
| B · daily refit | [−2.83%, +6.05%] | +1.96 | [−1.93, +6.73] | 2/5 |

The intervals use 5,000 paired moving-block resamples of whole trading
dates within each half-year. The primary block length is ten sessions.
Twenty-session blocks give the same primary decision. These are nominal
intervals conditional on the fitted strategies. They omit the uncertainty
from trying multiple variants, selecting upstream models and reusing
historical dates. B's fixed split improvement is a promising secondary
finding that requires fresh data.

## How stable were the results?

| Evaluation and training setup | A prior | B prior | A split fixed | B split fixed | A daily refit | B daily refit | A day/night refit | B day/night refit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Main linear, 2024 H1–2026 H1 | +2.35% | −0.71% | +3.98% | +3.84% | +4.30% | +1.26% | +0.88% | +0.08% |
| Longer linear, 2021 H2–2026 H1 | −0.15% | −0.39% | +1.26% | +0.98% | −1.08% | −0.45% | −0.99% | −1.35% |
| Tree model, 2024 H1–2026 H1 | +0.77% | +2.39% | +0.20% | −1.40% | −2.09% | +0.42% | −0.32% | +0.38% |

The longer study starts training in 2020. It covers 32,364 stock-dates
and 1,254 trading days, changes the training sample and overlaps the main
evaluation. The earlier period has uneven sector coverage. Its fixed split
net intervals were [−1.28%, +4.07%] and [−1.89%, +3.56%]. The gross
overnight contributions were −0.04% and −0.10% annually. The tree
sensitivity uses the same dates as the main study and a pairwise XGBoost
ranker with v2 settings.

### Period and sector concentration

These descriptive checks were added after seeing the main results.
Each half-year below shows annualized net returns from split forecasts
with a fixed hedge. Accepted counts are sector pairs, including overlapping
five-session positions.

| Half-year | A net | B net | A pairs | B pairs |
|---|---:|---:|---:|---:|
| 2024 H1 | +3.89% | +5.33% | 558 | 581 |
| 2024 H2 | +0.68% | −0.06% | 12 | 42 |
| 2025 H1 | +4.75% | +2.55% | 388 | 377 |
| 2025 H2 | −2.34% | 0.00% | 289 | 0 |
| 2026 H1 | +13.30% | +11.64% | 485 | 586 |

- **Timing.** The final half-year contributed 66% of A's total net profit
  and 60% of B's in the main test. The main portfolios earned +1.69% and
  +1.92% annualized through 2025. The corresponding figures for the
  longer-trained portfolios through 2025 were +0.14% and −0.02%.
- **Sector exposure.** Industrials and semiconductors contributed 3.39 of
  A's 3.98 annual points and 2.95 of B's 3.84 in the main sample. In the
  longer test, semiconductors alone contributed 1.12 and 1.55 points. The
  remaining sectors combined contributed +0.14 and −0.57 points. The
  [sector table](sector_attribution.csv) allocates each ETF's realized
  trading and borrow costs to its own sector, keeping the original weights.
- **Prediction quality.** In the main fixed split test, the combined scores
  correctly ordered 51.14% of stock pairs for A and 50.85% for B. Mean
  within-sector rank correlations between raw scores and realized returns
  were +0.029 and +0.027 for daytime returns, and −0.017 and −0.019
  overnight. The overnight calibration slope was positive in only two
  half-years for each model. Both models used only the overnight score in
  2026 H1, yet most of their gross gains that half-year accrued during the
  day. Positive overnight portfolio gains alone cannot establish overnight
  prediction skill.

## What to test next

1. Keep five-session stock holdings and the fixed hedge. Compare a daytime
   score alone, an overnight score alone and their calibrated sum, all
   trading the same continuous horizon. Include a comparison at matched
   gross exposure so that time in cash cannot explain the difference.
   Test whether pooling several prior validation windows stabilizes the
   weights compared with the current single half-year calibration.
2. Freeze that comparison before collecting a new evaluation period.
   Report paired net differences, performance by sector and results
   excluding each sector in turn. Track B's incremental value over A
   separately. B currently uses a regular-session correlation forecast,
   which has no explicit overnight target.
3. Before considering deployment, replace assumed charges with observed
   auction execution costs and security-specific borrow availability and
   rates. The universe is fixed, eligibility inherits the earlier complete
   label requirement, and fills at adjusted opening and closing prices are
   idealized. The simulations omit market impact, cash yield and other
   financing costs.

## Design and reproduction

**Estimation.** The balanced test covers 30 stocks across five sectors,
18,150 stock-date forecasts per model, 605 possible entry dates and 625
trading days from January 2, 2024 through June 30, 2026. Training starts
February 2, 2023 and expands by half-year. All five sessions of every label
fit inside its fold. The prior half-year calibrates scores and is excluded
from fitting the ranker. The test half-year supplies no training outcomes.

The new models add the previous completed stock gap, its five-session sum,
21-session volatility, gap beta and close-to-close beta to the respective
v2 inputs. Missing early gap features use training medians. The linear
ranker fits regularized logistic regression on both orientations of all
15 within-sector pairs. Separate models predict the sum of the five
open-to-close contributions and the sum of the four close-to-open
contributions to the same hedged position. For each component the
validation top-minus-bottom return is regressed on its score gap through
the origin, flooring the slope at zero. Those slopes convert the two
scores to comparable units before summing them at the pre-open decision.
The combined-target control uses the same enriched inputs.

**Hedge mechanics.** The three policies all hold adjusted stock shares
constant from the first open through the fifth close. The fixed hedge
holds ETF shares based on the v2 opening allocation and intraday beta.
The daily hedge uses a close-to-close beta at each open. The session
hedge uses an intraday beta at each open and an overnight beta at the
first four closes. Each beta uses the previous 252 sessions of paired log
returns, requires 126 observations and is clipped to [0, 3]. Both updates
use information through the previous trading session for beta estimation.
After entry, morning ETF share orders use the previous close price ratio
and closing orders use that day's opening ratio. All trades in the same
symbol at the same auction are netted across overlapping positions.

**Sizing and selection.** Each stock starts at 2% of reference capital.
Scale each day's candidate group down to a 20% entry gross cap before
screening. Skipped allocations remain idle. Subsequent price changes and
hedge updates can change gross exposure. Comparisons that freeze the picks
also freeze stock sizes. The entry screen estimates the round-trip cost
per dollar of each stock leg using the morning and overnight hedge weights
`h` and `g`, each equal to short-stock beta minus long-stock beta.

```text
cost = 0.0002 × (4 + 2 × |h| + 8 × |g − h|)
       + 0.01 × calendar days / 365 × (1 + max(−g, 0))
```

For daily and fixed hedges set `g = h`. The eight changes represent
entering and leaving four overnight hedges. The expected spread must
exceed this estimate. Realized returns charge all actual rebalances at
traded notionals, plus calendar-day borrow on short values at each close.
Annualized returns are 252 times the average daily profit divided by fixed
reference capital, with no compounding.

**Reproduction.** From the repository root with the [v2 inputs and local
archives](../v2/README.md) available, run

```powershell
.\.venv-training\Scripts\python.exe -B -W error -m scripts.session_hedge_experiment
.\.venv-training\Scripts\python.exe -B -W error -m unittest discover -s tests -p "test_session_hedge*.py"
```

The runner verifies the frozen source hashes, matches all 42,030 fixed
stock-date labels to v2, reconciles gross day and night contributions to
the trades by fold, and checks each sector sum against its portfolio.
The largest discrepancy in matched v2 daily results was below 3 × 10⁻¹⁶.
A repeat run reproduced the original predictions, positions, returns and
summary tables byte for byte. The local files under
`outputs/spread_return/v3/` include hedge paths, scores, fits, candidates,
accepted pairs, positions and daily returns. Machine-readable returns are
decimals.

- [Portfolio and cost scenarios](portfolio.csv) · [Paired intervals](comparisons.csv) · [Ranking and acceptance](ranking.csv) · [Sector contributions](sector_attribution.csv)
- [Summary](summary.json) · [Versions and file hashes](manifest.json) · [Inherited settings](../../../config/spread_return_v2.json)
- [Hedge paths and labels](../../../scripts/session_hedge_data.py) · [Ranking](../../../scripts/session_hedge_rank.py) · [Execution](../../../scripts/session_hedge_execution.py) · [Inference](../../../scripts/session_hedge_metrics.py) · [Runner](../../../scripts/session_hedge_experiment.py)
