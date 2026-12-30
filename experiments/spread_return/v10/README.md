# Experiment 10 · Stock selection on new dates and a broader universe

**Both models beat all three benchmarks on their own top-three sector schedules. Neither passed the full test for a reliable advantage.** From August 3 to December 28, 2026, the 50-stock strategy earned **+1.82% for A and +2.67% for B** after costs. B also picked better stocks than A on both common top-three schedules. That lead disappeared when we restricted the choice to companies the models had never trained on.

## Returns on the 50-stock holdout

Read down a column to hold sectors and entry budgets fixed. Each column uses the same 99 entry dates and 103 trading sessions. Each model's original combination is bold. All tables below show **net returns for the period**, except where indicated.

| Stock picker | A's three sectors | B's three sectors | All five |
|---|---:|---:|---:|
| A | **+1.82%** | +1.14% | −0.32% |
| B | +3.32% | **+2.67%** | +0.58% |
| Independent random, mean of 1,000 | −0.55% | −0.55% | −0.52% |
| Mean reversion | −1.63% | −1.51% | −1.23% |
| Momentum | +0.70% | +0.57% | +0.29% |

A and B differed on sector membership on 29 of 99 entry dates. They shared 267 of 297 sector entries. New stocks appeared in 85.5% of A's pairs and 82.8% of B's. Across all five sectors, B still beat momentum by 0.28 percentage points, while A trailed it by 0.62 points. The result depends substantially on the sector filter.

### How much of the lead is reliable?

The primary paired intervals below measure the candidate's gain in percentage points of reference capital over the full period. We use the unrounded daily observations, so differences can vary slightly from the rounded returns above.

| Model on its own sectors | Benchmark | Net gain | Paired 95% interval |
|---|---|---:|---:|
| A | Independent random | +2.37 | [−0.72, +7.73] |
| A | Mean reversion | +3.45 | [−1.80, +12.64] |
| A | Momentum | +1.12 | [−3.15, +6.18] |
| B | Independent random | +3.21 | [−0.03, +8.23] |
| B | Mean reversion | +4.17 | [−1.08, +12.97] |
| B | Momentum | +2.10 | [−1.82, +6.62] |

All six intervals include zero. With 20-session blocks both models cleared the random benchmark, but neither cleared both simple rules. The primary intervals for absolute net profit were [−1.29%, +7.15%] for A and [−0.60%, +7.72%] for B.

**Matching realized exposure matters.** A beat 969 of 1,000 independent random portfolios and B beat 996. With independent picks, overlapping positions cancelled more often. Average gross exposure was 35.38% and 35.56% against the models' 47.68% and 47.65%. Randomly reassigning stock identities while preserving each model's repeated choices raised exposure to 46.60% and 46.45%. A then beat 885 and B beat 941 of 1,000 portfolios. These ranks describe alternative picks in the same market. The intervals above measure a different uncertainty, how the return gap varies when blocks of trading days change.

## Does the correlation forecast help?

| Sector schedule | B minus A, 50 stocks | 95% interval | B minus A, new stocks only | 95% interval |
|---|---:|---:|---:|---:|
| A's three | +1.50 | [+0.05, +2.88] | −0.23 | [−1.17, +0.84] |
| B's three | +1.52 | [+0.17, +2.78] | −0.18 | [−1.21, +0.90] |
| All five | +0.90 | [−0.26, +2.02] | +0.25 | [−0.78, +1.58] |

B's extra correlation features helped on both matched top-three schedules in the expanded test. Both estimates stayed positive at the lower bound with 20-session blocks. The two schedules share most entries, so this is one promising observation. The intervals are nominal and do not adjust for multiple comparisons. The highest return, +3.32% with B picking stocks on A's sectors, is a secondary comparison.

**New companies only.** The following check gives each sector four companies absent from the training universe. A and B selected the same ordered pair about 82% of the time in the top-three comparisons, up from 61–62% in the expanded test.

| Stock picker | A's three sectors | B's three sectors | All five |
|---|---:|---:|---:|
| A | **+1.60%** | +1.78% | −0.43% |
| B | +1.37% | **+1.59%** | −0.17% |
| Independent random, mean of 1,000 | −0.48% | −0.47% | −0.47% |
| Mean reversion | +0.38% | +0.78% | +1.15% |
| Momentum | −1.30% | −1.71% | −2.07% |

Both models beat all three benchmarks on each selected-sector schedule here, with wide intervals. Removing the sector filter left both models behind mean reversion. These data give limited support for transferring the combined strategy to new stocks and little support for a separate correlation advantage on those stocks.

## Costs and concentration

| Model on its own sectors | Gross profit | Net at 2 bp | Net at 5 bp | Worst drawdown | Net excluding health care and semiconductors |
|---|---:|---:|---:|---:|---:|
| A, expanded | +2.31% | +1.82% | +1.23% | −1.83% | +0.12% |
| B, expanded | +3.16% | +2.67% | +2.07% | −1.86% | +0.79% |
| A, new only | +2.09% | +1.60% | +1.01% | −1.72% | +0.29% |
| B, new only | +2.09% | +1.59% | +1.00% | −1.53% | −0.04% |

All net results include 1% annual borrow. Sector exclusions leave other entry weights unchanged. For comparison with [experiment 9](../v9/README.md), annualized arithmetic net was +4.45% and +6.53% in the expanded test. These extrapolate a short period.

- **Sectors.** Energy contributed +1.43 points for A and +1.88 for B. Semiconductors added +1.73 and +1.77. The other three sectors combined lost 1.35 and 0.98 points. Both models devoted roughly 30% of entries to industrials, which lost about one point for each.
- **Timing.** September contributed +2.24% for A and +1.82% for B. Across the other four months combined A lost 0.42% and B earned 0.84%. These concentration checks describe the result after the fact.
- **Coverage.** No scheduled entries were cancelled. All 4,950 stock-date rows had the required lagged inputs. The original missing-value treatment handled 135 rows with incomplete optional premarket or related fields. All evaluation sessions had complete regular-session prices. Historical gaps were confined to 62 sessions before GEV's first regular-session history and seven incomplete MPWR sessions in 2024–25.
- **Limits.** This is a retrospective holdout with one disclosed large-cap cohort, five sectors and about five months of overlapping trades. Using adjusted prices, updated economic data and a flat borrow charge cannot establish the fills, borrow availability or data vintages that would have been available in live trading.

**Next step.** Freeze the same rules for another independent period with the next preannounced cohort. Test whether B continues to beat A on common sectors and whether the models can beat a random three-sector schedule using the same stock picker. That would separate the value of predicting which sectors to trade from the benefit of concentrating the portfolio. Keep tracking the new-name subset and sector contributions.


## Design and historical membership

The [design](../../../config/spread_return_v10.json), [checksum](../../../config/spread_return_v10.sha256) and [membership file](../../../config/spread_return_v10_membership.csv) were fixed before evaluating these returns. Earlier spread experiments ended June 30, 2026. We excluded July because separate provider checks touched that month. The 103 official sessions from August 3 through December 28 had never been used for project strategy or model selection. Starting positions were zero. The final possible entry was December 21, with four days reserved for existing trades to finish.

We set one semiannual universe on July 1 using the ten largest reported holdings of each of the original five ETFs. All five holdings lists were dated March 31 and public by June 4. Each stock was eligible under the same rule for the entire test. The roster reflects what was disclosed before the period. It does not reconstruct daily ETF creations, removals or weights.

| Sector | Hedge | Stocks in filing order by value | New to the model |
|---|---|---|---:|
| Semiconductors | SOXX | NVDA, AVGO, MU, AMD, AMAT, MRVL, INTC, KLAC, MPWR, TER | 5 |
| Financials | XLF | BRK.B, JPM, V, MA, BAC, GS, WFC, C, MS, AXP | 4 |
| Energy | XLE | XOM, CVX, COP, EOG, SLB, WMB, VLO, PSX, MPC, KMI | 4 |
| Health care | XLV | LLY, JNJ, ABBV, MRK, UNH, AMGN, TMO, ABT, GILD, ISRG | 5 |
| Industrials | XLI | CAT, GE, RTX, GEV, BA, UBER, UNP, HON, DE, ETN | 6 |

The [iShares SOXX investment schedule](https://www.sec.gov/Archives/edgar/data/1100663/000207169126012504/xslFormNPORT-P_X01/primary_doc.xml) was [filed May 28](https://www.sec.gov/Archives/edgar/data/1100663/000207169126012504/0002071691-26-012504-index.htm). We sorted its equity positions by reported share of net assets. For XLF, XLE, XLV and XLI we used the top-ten tables in the [Select Sector SPDR Trust semiannual report](https://www.sec.gov/Archives/edgar/data/1064641/000119312526256847/d128483dncsrs.htm), [filed June 4](https://www.sec.gov/Archives/edgar/data/1064641/000119312526256847/0001193125-26-256847-index.htm). Ties retain the published order. No holding had to survive a later disclosure to qualify.

The expanded panel includes 26 previously modeled stocks and 24 new stocks. To isolate new stock choices we also took the first four new names per sector in disclosure order. That keeps the comparison balanced at 20 stocks. This second test uses the same ten-stock context for sector features, restricts eligible pairs to the four new names and recalculates sector rankings before matching benchmarks.

## What stayed fixed

- **Forecasting.** We trained on the original 30 names. Model A uses market, spread and gap history. Model B also uses the change in predicted five-session stock–ETF correlation and its interaction with return divergence. The two linear models separately rank intraday and overnight returns. Their training targets ended in December 2025. We calibrated scores on January–June 2026 and froze both models. The upstream correlation ensemble used that half-year for validation and refit through June 30. We removed labels crossing training boundaries.
- **Data.** Adjusted Alpaca SIP 15-minute bars from January 2024 supplied warmup and later prediction inputs. We used official session opens and closes, historical regular-session and overnight data, premarket bars ending by 09:00 New York time, lagged market inputs and scheduled events. Future holding-period returns were excluded from the stock and sector ranking inputs.
- **Execution.** Each entry allocates 10% of fixed reference capital equally to the top three sectors by expected net return, or to all five. Each sector buys one stock and shorts another for equal dollars. The sector ETF hedge per stock dollar equals the short stock's lagged beta minus the long stock's. We divide the allocation by two plus the absolute hedge to size each stock. Shares stay fixed from the first open to the fifth close, including four nights. Positions overlap. Charges are 2 bp per side after netting within each auction and 1% annual borrow on net closing shorts for actual calendar days. The 5 bp stress holds trades fixed. Cash earns zero.
- **Benchmarks.** Mean reversion buys the lowest and shorts the highest prior five-session return after subtracting the stock's lagged beta times its sector ETF return. Momentum reverses those trades. Each random portfolio picks one of the 90 distinct ordered pairs uniformly within each expanded sector on each date. A second random control shuffles stock identities once per sector for the whole period to preserve repeated picks. We repriced every hedge, turnover and borrow charge separately for 1,000 portfolios per control, using seed 102026. Monte Carlo ranks are conditional on this one historical price path.
- **Inference.** Each comparison resamples the same dates for the candidate and benchmark in 5,000 draws of ten-session moving blocks. Twenty-session blocks are a sensitivity. Comparisons against random selection use the daily mean of separately costed portfolios. A model passes on its own top-three schedule if net profit is positive and all three primary paired 95% intervals exclude zero in its favor. The two other schedules, new-name subset and repeated-pick control are additional checks. One partial half-year cannot establish stability across market conditions.

## Reproduction

Start from the repository root with the earlier training panels and project data credentials available. The steps below use a separate data directory. They leave earlier snapshots untouched.

```powershell
$py = ".\.venv-training\Scripts\python.exe"
& $py -B -m scripts.universe_transfer_experiment --stage prepare
& $py -B -m scripts.universe_transfer_download
& $py -B -m scripts.fetch_official_quant_data --start 2024-01-01 --end 2026-12-28 --output-dir data/experiment10/official
& $py -B -W error -m scripts.universe_transfer_experiment
& $py -B -W error -m unittest discover -s tests -p "test_universe_transfer*.py"
```

The downloader verifies and skips completed chunks on retry. The runner can also rebuild just the input cache with `--stage inputs` or verify and evaluate a cached panel with `--stage evaluate`. Vendor data and detailed orders stay local in `data/experiment10/` and `outputs/spread_return/v10/`. Future downloads can reflect adjustments and revisions. The input hashes record the snapshot used here.

The prior-period replay exactly reproduced 3,570 archived correlation predictions and the 1,190 model and sector combinations for the first half of 2026. Each simulated control's first path is also replayed through the earlier independent accounting code. Published return columns are decimals. `total_net` and `period_*` cover the test itself. Annualized return uses 252 times mean daily profit on fixed capital.

- [Overview](overview.csv) · [Comparisons](comparisons.csv) · [Costs](portfolio.csv) · [Monthly results](monthly.csv) · [Sector contributions](sectors.csv)
- [Membership](membership.csv) · [New stock usage](selection.csv) · [Pair overlap](overlap.csv) · [Calibration](calibration.csv)
- [Random portfolios](random.csv) · [Repeated picks](persistence.csv) · [Checks and fits](summary.json) · [Hashes](manifest.json)
- [Runner](../../../scripts/universe_transfer_experiment.py) · [Features](../../../scripts/universe_transfer_features.py) · [Training](../../../scripts/universe_transfer_models.py) · [Backtest](../../../scripts/universe_transfer_backtest.py)
