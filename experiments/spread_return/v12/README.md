# Experiment 12 · A, B and the hybrid on 75 stocks

**The hybrid earned +1.76% on the wider replay, ahead of A at +0.18% and
B at +0.33%. No strategy passed all seven benchmark comparisons.** Switching
to B's stock picks helped on A's selected sectors. The advantage of using
A's sectors with B's picks was sensitive to the statistical test. All three
portfolios lost money when restricted to previously unfamiliar companies.

**The independent test is pending.** At the December 30, 2026 design date,
only December 29 had closed since Experiment 10's last observation. There
were zero new completed five-session holdings. We reconstructed the first
new pre-open selections for all three strategies and verified the scheduled
January 5 exit against the official calendar. No partial profit enters any
result. This is a retrospective signal check, with no live orders.

## Cumulative net returns on the previously studied dates

August 3 through December 28, 2026. Read across to compare models on the
same stocks and down to assess how results changed with the opportunity set.
Every row reuses the same market dates. The old 50-stock returns reconciled
to the original daily books, including the hybrid.

| Stock universe | A | B | Hybrid |
|---|---:|---:|---:|
| Prior 50 | +1.82% | +2.67% | +3.32% |
| **Expanded 75** | **+0.18%** | **+0.33%** | **+1.76%** |
| 20 additions absent from training and the prior 50 | −1.45% | −2.39% | −1.90% |

The 20-company check differs from Experiment 10's new-company check. It
uses a different set of firms and fewer alternatives in each sector. The
result cannot isolate company familiarity from the composition of that set.

| 75-stock measure | A | B | Hybrid |
|---|---:|---:|---:|
| Gross profit | +0.67% | +0.82% | +2.25% |
| Net at 2 bp per side | +0.18% | +0.33% | +1.76% |
| Net at 5 bp per side | −0.41% | −0.27% | +1.16% |
| Mean gross exposure | 47.99% | 47.82% | 47.90% |
| Annualized net Sharpe | 0.11 | 0.20 | 1.05 |
| Worst drawdown | −2.21% | −2.38% | −2.05% |
| Net excluding energy and semiconductors | −2.48% | −1.83% | −1.66% |
| Sector entries containing at least one addition | 165/297 | 176/297 | 178/297 |

The hybrid's two strongest sectors contributed more than its entire profit.
Semiconductors added 2.06 percentage points and energy added 1.35. Industrials
cost 1.60 points. Exclusions retain original weights in the other sectors.
September contributed 2.33 points. The other four months together lost
0.58 points. These breakdowns describe concentration and do not establish
an implementable sector or month filter.

## Did the hybrid improve either decision?

Differences are cumulative percentage points, with paired 95% intervals.

| Difference | Observed | 10-session blocks, primary | 20-session blocks |
|---|---:|---:|---:|
| Hybrid − A, switch stocks | +1.58 | [+0.30, +2.52] | [+0.68, +2.07] |
| Hybrid − B, switch sectors | +1.43 | [−0.17, +3.55] | [+0.72, +3.42] |
| B − A, switch both | +0.15 | [−2.64, +2.07] | [−2.23, +0.88] |

A and B shared 260 of 297 selected sector entries. Within A's sectors,
the two models chose the identical ordered stock pair on 155 of 297 occasions.
The primary test supported the benefit of B's stock choices on these dates.
The evidence for choosing A's sectors over B's was weaker. Changing the block
length changed that conclusion. The hybrid's own 95% net return interval was
−1.74% to +6.83%. The data are consistent with a loss over comparable dates.

## Matched benchmarks on 75 stocks

Read down each column. Stock controls preserve the column's sector
schedule. Sector controls preserve all candidate pairs and ETF hedges.

| Rule | A | B | Hybrid |
|---|---:|---:|---:|
| **Original portfolio** | **+0.18%** | **+0.33%** | **+1.76%** |
| Random stocks, mean | −0.46% | −0.49% | −0.46% |
| Stock momentum | −0.67% | −2.12% | −0.67% |
| Stock mean reversion | −0.27% | +1.18% | −0.27% |
| Random sectors, mean | −1.89% | −0.61% | −0.61% |
| Trailing sector profitability | −0.20% | +1.02% | +1.02% |
| ETF momentum | −0.24% | +1.19% | +1.19% |
| ETF mean reversion | −3.06% | −1.61% | −1.61% |
| All five sectors, secondary | −1.91% | −0.63% | −0.63% |

The hybrid led all seven primary controls. Only random sector selection and
sector mean reversion had positive lower bounds, the same two comparisons
cleared by A. B cleared none. The hybrid's lead over independent random
sectors was +2.37 points [+1.13, +4.30]. The gaps versus ETF momentum
and trailing profit were +0.57 [−1.93, +3.64] and +0.74 [−2.73, +3.99].
No stock control was beaten reliably, including when using 20-session blocks
for the hybrid.

H beat 995 of 1,000 random sector paths and every shuffled schedule. Random
stock choices offset more often than the model's positions. Preserving
repeated stock choices moved mean gross exposure from 38.08% to 46.43%
against H's 47.90%, and reduced its fraction of paths beaten from 96.1%
to 88.7%. Those ranks describe the observed prices only.

**Decision.** Keep all three arms frozen. The hybrid is the leading candidate
on this replay. Its loss on the unfamiliar subset, sector concentration and
uncertain gains over simple rules make a new period essential.

[Overview](replay/overview.csv) · [Benchmarks](replay/benchmarks.csv) · [Paired intervals](replay/comparisons.csv) · [Random paths](replay/controls.csv) · [Monthly totals](replay/monthly.csv) · [Sector contributions](replay/sectors.csv) · [Selections](replay/selection.csv) · [Checks](replay/summary.json) · [Hashes](replay/manifest.json)

In the CSV files returns are decimals. The `total_net` and `period_*` fields
report full-period results. Annualized comparisons use the 252-session
convention. The two implementations matched every strategy's daily cash
flows and exposure. The independent batch checks agreed to within 10⁻¹².
The separate signal calculation reproduced the six lagged hedge and gap
inputs and correlation forecasts across all 9,075 replay and warmup rows.

## How to read the comparison

| Portfolio | Rank the five sectors using | Pick stocks and size the ETF hedge using |
|---|---|---|
| A | A | A |
| B | B | B |
| H, the hybrid | A | B |

A uses relative price, volume, volatility, historical correlation and gap information.
B adds the forecast change in stock–ETF correlation and its interaction with spread
divergence. Both combine separate intraday and overnight pairwise logistic rankings.
H takes A's three sectors without reranking them after substituting B's trades.
Consequently H minus A measures the effect of switching stock pickers on A's
schedule. H minus B measures the effect of switching sector selectors on B's pairs.
The direct B minus A difference can include both changes.

## Two separate evaluations

| Study | Signal history | Scored dates | Use |
|---|---|---|---|
| Wider replay | July 2026 | Aug 3 – Dec 28, 2026 | Compare universes on the same previously inspected market history |
| Independent forward test | Jan 4 – Feb 1, 2027 | Feb 2 – Jun 30, 2027 | Sole test for promoting the hybrid |

The [protocol](../../../config/spread_return_v12.json) and [checksum](../../../config/spread_return_v12.sha256)
fix 103 sessions, 99 entries and four final sessions for exits in each evaluation.
The forward book starts flat after the first 20 sessions of the new cohort supply
the historical profitability benchmark. Its final entry is June 24. Dates are
from the Alpaca US market calendar as of December 30, 2026. A calendar change
requires review before scoring. The two samples are kept separate.

**Selection of holdings.** Keep SOXX, XLF, XLE, XLV and XLI. Read the reported
equity positions in descending value in each fund. Exclude cash and liquidity
funds. For the SPDR schedules use position value divided by fund net assets to
resolve ties in the rounded top-ten tables.

- The [July roster](../../../config/spread_return_v12_membership.csv) comes from
  March 31 filings for [SOXX](https://www.sec.gov/Archives/edgar/data/1100663/000207169126012504/xslFormNPORT-P_X01/primary_doc.xml)
  and [the four SPDRs](https://www.sec.gov/Archives/edgar/data/1064641/000119312526256847/d128483dncsrs.htm).
  Each ETF retains the original ten and adds five stocks. Of the additions, 22
  were absent from the training universe. The new-company check takes the first
  four such names per sector in disclosure order. It retains 15-name sector
  features but recomputes both stock pairs and sector scores from the reduced
  opportunity set.
- The [January disclosure list](../../../config/spread_return_v12_forward_membership.csv)
  uses the September 30 schedules for [SOXX](https://www.sec.gov/Archives/edgar/data/1100663/000207169126029080/xslFormNPORT-P_X01/primary_doc.xml)
  and [the four SPDRs](https://www.sec.gov/Archives/edgar/data/1064641/000119312526486045/d148413dncsr.htm),
  available by early December. Require the US listing history for the 500-session
  feature window by December 28. [SKHY listed in July 2026](https://news.skhynix.com/en/skhynix-lists-adrs-on-nasdaq/),
  so the filing includes its rank 15 and the next eligible name, TSM at rank 16.
  The effective list adds ADP, COF, DVN, MDT, PWR and TSM and drops CB, EQT,
  HON, HWM, NXPI and SYK. Rosters stay fixed within each half-year. Subsequent
  performance and survival play no role in eligibility.

**Forecasts and trading.** Replicate Experiment 10's training panels and fitted
diagnostics. The original 30-stock ranking models use targets through December
2025. Score calibration and the correlation ensemble use labels through June
2026. Freeze those fits for both evaluations. Input data include historical
adjusted SIP 15-minute bars from January 2024, overnight returns, premarket
bars ending by 09:00 New York time and the original lagged market context.
Pre-membership prices supply historical features only. Missing required inputs
or marks stop the comparison for review.

Each morning split 10% of fixed reference capital equally among three sectors.
Long and short equal stock dollars. For each long dollar hold ETF dollars equal
to the short beta minus the long beta. Include the absolute hedge in the gross
budget. Keep shares fixed from the first open through the fifth close, including
four nights. Net by symbol within each auction. Trading costs are 2 bp per side,
with 5 bp stress on unchanged trades. Apply 1% annual borrow on net short dollars
for actual calendar days. Idle cash earns zero. Daily profit is additive on fixed
capital. The 252-day annualization is only for historical comparison.

**Controls.** Keep the selected sectors for each stock test. Draw random ordered
stock pairs or trade momentum and reversal on the preceding five sessions of
beta-adjusted ETF-relative returns. Separately hold all five candidate pairs
and hedges fixed and replace the chosen sectors with a random three, trailing
profit, ETF momentum or ETF reversal. The latter three use 20 completed sessions.
Profit uses marked daily results through yesterday of a continuously traded
all-sector book, including skipped opportunities. H uses B's history.

Secondary checks preserve stock repetition by relabeling names, preserve sector
frequencies by shuffling sets across dates, repeat sector rules over five sessions,
or allocate equally to all five. Each random control reprices 1,000 separate
portfolios. Entry budgets match. Overlapping positions can cancel differently,
so realized gross exposure is reported too.

**Decision rule.** Require positive net return and positive lower bounds against
all three stock and four sector benchmarks for each strategy. For hybrid promotion
also require positive lower bounds against A and B. Resample whole dates together
in 5,000 paired ten-session moving blocks, with 20-session sensitivity. Random
comparisons condition on the daily mean of individually costed paths. The intervals
are nominal and omit model selection, multiple testing and uncertainty about
data revisions, borrow availability and auction fills.

## Reproduction

Use the original Experiment 10 local snapshot, prior training panels, project
data credentials and the Python environment from Experiments 10 and 11. Run
from the repository root. The replay fetch retrieves only the additional
stocks, the December 29 input snapshot, the calendar and public market context.

```powershell
$py = ".\.venv-training\Scripts\python.exe"
& $py -B -m scripts.hybrid_experiment --sample replay --stage fetch
& $py -B -W error -m scripts.hybrid_experiment --sample replay
& $py -B -W error -m unittest discover -s tests -p "test_hybrid_*.py"
```

The following commands check the forward period first. Before July 1, 2027
in New York they return a pending status without downloading or scoring future
data. After the full period, they use a separate data directory and results folder.

```powershell
& $py -B -m scripts.hybrid_experiment --sample forward --stage fetch
& $py -B -W error -m scripts.hybrid_experiment --sample forward
```

Use `--stage inputs` and `--stage evaluate` to build and verify the local cache
separately. Data vintages and vendor adjustments can change. The input summary
records the source hashes. Prices, daily positions, per-stock scores and
individual orders stay local under `data/experiment12` and `outputs/spread_return/v12`.

[Runner](../../../scripts/hybrid_experiment.py) · [Data](../../../scripts/hybrid_inputs.py) · [Selection and controls](../../../scripts/hybrid_comparison.py) · [First signal audit](../../../scripts/hybrid_signal.py)
