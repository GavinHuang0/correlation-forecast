# Five-session holdings, stock rankings and trading costs

**Holding positions continuously reduced costs. The new ranking and trade
selection rules did not establish a dependable profit.** In the main test,
Model A earned **+2.35%** annualized after costs. Model B, which also used the
correlation forecast, lost **0.71%**. Both confidence intervals included
zero and both models lost money on the longer sample.

The [design and decision rule](../../../config/spread_return_v2.json) were
[locked](../../../config/spread_return_v2.sha256) before calculating continuous
returns. All tests are retrospective. The previous intraday study and
correlation model selection used these dates.

## What changed performance?

The matched sample contains 30 stocks across five sectors, 18,150 stock-date
predictions per model, 605 entry dates and 625 trading days from January
2024 through June 2026. The portfolio starts with a new allocation each
eligible day. Each allocation holds fixed adjusted shares from the opening
price on day one through the closing price on day five. The four intervening
overnights count toward returns.

The table shows annualized arithmetic returns after **2 basis points per side**
on traded stock and ETF notional and **1% annual borrow** on overnight short
positions. Turnover counts entry and exit dollars per dollar of reference
capital per year. Idle days earn zero.

| Strategy on the same dates | A net | B net | A turnover | B turnover |
|---|---:|---:|---:|---:|
| Original v1 picks, close and reopen daily | −6.26% | −4.92% | 475.6× | 474.6× |
| Identical v1 picks, hold continuously | +2.55% | **+4.55%** | 97.9× | 97.8× |
| Direct linear ranking, all eligible trades | +2.81% | −0.11% | 97.8× | 97.8× |
| **Direct linear ranking, cost screen (primary)** | **+2.35%** | **−0.71%** | **69.3×** | **53.5×** |
| Direct tree ranking, cost screen (secondary) | +0.77% | +2.39% | 39.4× | 41.6× |

For the original B picks, continuous execution reduced turnover by 79.4%.
The annual net improvement of **9.46 percentage points** consists of 7.10
points of lower total costs and 2.37 points of higher gross returns, rounded.
The gross change includes both overnight moves and exposure changes from
holding fixed shares. B's net improvement over daily reopening had a paired
95% interval of +5.99 to +13.03 percentage points. The continuous B replay's
own net return interval was much wider, from −2.94% to +11.62%.

The cost screen reduced the new linear ranking portfolios' returns by 0.46
percentage points for A and 0.60 for B on these dates. Scaling down exposure
when trades fail the screen is part of this comparison. No capital was
reallocated to surviving picks.

## Main comparison

| Measure | Model A | Model B |
|---|---:|---:|
| Gross annual return | +4.01% | +0.57% |
| Intraday / overnight contributions | +1.95% / +2.06% | +1.31% / −0.73% |
| Annual trading / borrow costs | 1.39% / 0.27% | 1.07% / 0.21% |
| Net annual return | +2.35% | −0.71% |
| 95% block interval | [−3.34%, +8.16%] | [−5.27%, +3.57%] |
| Net Sharpe, zero cash rate | 0.52 | −0.18 |
| Worst drawdown as % of reference capital | −7.79% | −12.20% |
| Active trading days | 503 / 625 | 375 / 625 |
| Average gross exposure | 63.3% | 48.0% |
| Accepted sector trades | 2,138 / 3,025 | 1,647 / 3,025 |
| Pairwise ordering accuracy | 50.71% | 50.39% |
| Mean within-sector Spearman correlation | 0.0146 | 0.0081 |

Adding forecasts changed annual net returns by **−3.05 percentage points**
with a paired 95% interval of **−7.03 to +0.57**. The difference in mean
ranking correlation was −0.0065 with interval [−0.0182, +0.0025].
Neither comparison establishes an incremental benefit. The tree version
gave B a +1.62 percentage point advantage over A, with interval
[−1.55, +4.95]. The direction changes across estimators.

### Stability and costs

| Half-year | A screened net | B screened net | A trades accepted | B trades accepted |
|---|---:|---:|---:|---:|
| 2024 H1 | +8.42% | +5.85% | 69.8% | 73.7% |
| 2024 H2 | −8.16% | −14.01% | 100.0% | 99.0% |
| 2025 H1 | 0.00% | 0.00% | 0.0% | 0.0% |
| 2025 H2 | +6.86% | 0.00% | 81.6% | 0.0% |
| 2026 H1 | +4.79% | +5.10% | 99.7% | 99.3% |

Each row reports an annualized rate for that half-year. The calibration
step floored an unfavorable estimated slope at zero for A in 2025 H1 and B
throughout 2025. A had three positive half-years, B had two. Neither passed
the locked requirement of a positive lower 95% bound and at least three
positive half-years.

| Cost per side with 1% borrow | A screened net | B screened net |
|---|---:|---:|
| 0 bp | +3.73% | +0.36% |
| 1 bp | +3.04% | −0.17% |
| 2 bp | +2.35% | −0.71% |
| 5 bp | +0.27% | −2.31% |

These stresses keep the trade list fixed. With 5 bp and 3% annual borrow,
A and B returned −0.28% and −2.73%. Break-even trading costs on this sample
at 1% borrow were 5.38 bp for A and 0.68 bp for B. Actual borrowing rates,
locates, financing, slippage and market impact were unavailable. The assumed
costs are scenarios.

### Longer history and follow-up checks

The **planned longer test** trained from 2020, then evaluated July 2021
through June 2026 on 32,364 stock-dates over 1,254 trading days. Screened
linear A returned −0.15% [−2.83%, +2.37%] and B returned −0.39%
[−3.16%, +1.95%]. Without screening they returned −1.36% and −1.17%.
This check overlaps the main test and changes training history and
evaluation coverage. Before 2023, some dates have only one eligible sector.
The inherited sample also requires the original future correlation labels
to be complete. The balanced test has all six stocks per sector on all
scheduled entry dates.

Two **post-hoc diagnostics** help explain the fragility. They were run
after the main results and do not affect the primary decision.

1. [Replaying the longer-history v1 ridge picks](diagnostics/long_replay.csv)
   returned −0.85% for A and −0.94% for B across the ten half-years. Even
   restricting these longer-trained models to the same January 2024 to
   June 2026 dates gave −1.46% and −1.02%. The attractive +4.55% B replay
   depends on the training history.
2. [Sector attribution](diagnostics/sector_attribution.csv) shows that
   semiconductors contributed +2.45 percentage points to screened A, more
   than its total +2.35%. The other four sectors together contributed
   −0.10 points at their actual weights. Semiconductors also contributed
   +3.51 points to the original B picks' continuous replay.

## What limits the models?

1. **Weak ordering and a mismatch of horizons.** Pairwise accuracy was
   close to 50%. B uses a forecast of regular-session co-movement and an
   intraday hedge beta. Both omit the overnight relationship that matters
   for this target. The linear ranker also cancels features shared by all
   six stocks, such as VIX, unless they interact with stock-specific inputs.
2. **Unstable conversion from rank to dollars.** For trades B accepted,
   the mean predicted five-session difference was 38.6 bp, compared with
   only 5.4 bp realized gross and 11.1 bp estimated cost. A predicted
   41.2 bp and realized 26.9 bp against 11.0 bp estimated cost. These
   figures use one dollar on each stock plus the ETF hedge, before portfolio
   scaling. A single calibration half-year often switched nearly the entire
   portfolio on or off. Predicting the correct order can still lose money
   when the losing trades are larger.
3. **Limited independent evidence.** Each group has only six stocks. Their
   15 pair outcomes share constituents and adjacent five-session labels
   overlap. A fixed universe, changing market conditions, reliance on one
   sector and earlier selection of the upstream models constrain inference.

### Next experiment

Keep continuous execution and the existing A, B and replay controls.
Freeze the following tests before evaluating them.

- Estimate regular-session and overnight hedge exposures separately from
  data available at the prior close. Compare the existing intraday beta
  against a close-to-close beta, keeping stock choices fixed first.
- For each candidate pair estimate the expected *size* of its hedged return
  after costs. Combine several past out-of-sample calibration windows, shrink
  noisy estimates toward zero and check realized returns by predicted
  margin above cost. Compare this with the present one-window screen.
- Validate on an expanded, historically dated universe with sector holdouts,
  realistic execution and borrow data, and a genuinely unused future period.
  Require positive net performance outside semiconductors and evidence that
  B improves on A before treating the correlation forecast as a return signal.

## Methods and audit

At 09:00 ET A observes the [v1 market and spread inputs](../../../config/spread_return_v1.json),
including trailing realized correlation. B adds the saved out-of-sample T2
ETF forecast change and its interaction with trailing divergence. The
trailing level plus the forecast change recovers the predicted level. The
tree check also receives that level explicitly. Neither arm uses news.

The target for stock i is its adjusted return from the open on t to the
close on t+4 less the corresponding sector ETF return multiplied by the
entry beta. The beta uses up to 252 prior sessions of paired regular-hours
log returns and stays fixed. The price archive uses SIP 15-minute bars
with all adjustments. All required marks are complete. No extra dividend
payment is added to adjusted returns.

Each fold uses an expanding training period, the next half-year for
calibration only, and the following half-year for testing. The first main
fit starts February 2, 2023 to match v1. It uses 2,970 training and 3,660
calibration rows. Every label ends inside its own block. No entries occur
on the final four sessions of each half-year. Earlier positions finish
and those trading days remain in the denominator.

The primary logistic model learns which of each sector's 15 pairs earns the
larger hedged return. Both pair orientations enter the loss. Predictors are
centered by sector-date and scaled using training data. Regularization is
fixed. The tree sensitivity uses a pairwise XGBoost ranking objective.
The ranker stays fixed across calibration and test. A nonnegative regression
through the origin converts the top-minus-bottom score gap on calibration
dates to an expected return difference.

Each sector can buy its top stock, sell the bottom stock short and hedge
with an ETF weight equal to short beta minus long beta. Complete score ties
are skipped. Each stock starts at 2% of fixed reference capital, scaled
down with the hedge to cap the entire day's new allocation at 20% gross.
The screen requires expected gross gains to exceed estimated round-trip
trading costs on both stocks and the ETF, plus calendar-day short borrow.
Rejected allocations stay in cash. Five overlapping allocations can drift
above 100% gross as prices move. Screened A and B peaked at 102.29% and
101.47% respectively.

Daily gains include all price gaps on outstanding shares. Entry and exit
turnover use actual open and closing notionals separately. Borrow uses the
net short market value carried each night, including weekends and holidays.
Annualized net is 252 times mean daily gain divided by fixed reference
capital, with zero cash return. Drawdowns use cumulative additive gains.
Intervals use 5,000 paired whole-date moving-block samples inside half-year
boundaries. Both 10-session and 20-session intervals include zero for the
primary absolute returns and B minus A. The intervals condition on the
fitted strategies and exclude model-selection uncertainty.

### Files and commands

- [Summary](summary.json) · [Rank accuracy and selection](ranking.csv) ·
  [Portfolio results and cost grid](portfolio.csv) · [Paired intervals](comparisons.csv)
- [Source and output hashes](manifest.json) · [Price extraction](../../../scripts/continuous_spread_prices.py) · [Inputs](../../../scripts/continuous_spread_data.py)
- [Ranking](../../../scripts/continuous_spread_rank.py) · [Execution](../../../scripts/continuous_spread_execution.py) · [Inference](../../../scripts/continuous_spread_inference.py) · [Runner](../../../scripts/continuous_spread_experiment.py)

From the repository root with the archived [v1 outputs](../v1/README.md)
and adjusted price archive in place, run

```powershell
.\.venv-training\Scripts\python.exe -m scripts.continuous_spread_experiment
.\.venv-training\Scripts\python.exe -m scripts.audit_continuous_spread
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p "test_continuous_spread*.py"
```

The [audit](../../../scripts/audit_continuous_spread.py) writes only the
separate diagnostic tables. Local forecasts, candidate pairs, orders, daily
positions, fit records and daily returns are under `outputs/spread_return/v2/`.
CSV and JSON returns are decimals. The raw data and large artifacts stay
outside Git.
