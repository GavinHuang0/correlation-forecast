# 4B. Combining risk weighting with overnight corrections

The [comparison plan](../PLAN.md) includes nine hybrids of the [1D risk-weighted models](../../adaptation/README.md) and [2A overnight corrections](../../shocks/METHOD.md). Each uses all 30 stocks and the four original evaluation halves. Every protected earnings forecast stays unchanged.

| Suffix | Underlying 1D prediction | Calibration |
|---|---|---|
| 63 | match_online63 | Hard risk threshold, 63-session half-life |
| 252 | match_online252 | Hard risk threshold, 252-session half-life |
| smooth | smooth_online252 | Smooth risk weighting, 252-session half-life |
| split | joint_split | Risk and recency weighting, with market, sector and stock half-lives of 21, 63 and 252 sessions |

* **hy_fixed** adds the previously saved 2A combined forecast minus its original incumbent to the 1D prediction on the Fisher scale. This transfers a frozen overnight correction.
* **hy_refit** estimates the same overnight correction on the earlier errors of the relevant 1D prediction. It adds half the sum of a market adjustment, a sector deviation and a within-sector stock deviation.
* **hy_path252** refits against match_online252, uses the SPY path without the extra market breadth variables and applies the full adjustment. The sector and stock components stay in the model. This matches the original path_local convention.

## Which part made the difference?

The [descriptive decomposition](decomposition.csv) scales each saved correction against the same 1D base. Two additional combinations are diagnostic only and have no role in benchmark selection. These figures are percentage reductions in Fisher-z MSE **relative to match_online252**. The main selection comparison uses separate references.

| Market information | Correction weight | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|---:|
| SPY path and breadth | 50% | +0.192% | +0.188% | +0.185% | +0.242% |
| SPY path and breadth | 100% | +0.243% | +0.204% | +0.250% | +0.376% |
| SPY path | 50% | +0.171% | +0.186% | +0.247% | +0.294% |
| SPY path | 100% | +0.247% | +0.246% | +0.405% | +0.505% |

Increasing the weight explains most of the one-session ETF difference. On five-session forecasts, dropping the breadth block also helped, mainly outside jumps. These are comparisons on reused dates. They cannot establish future performance.

## Chronology and verification

The [replay](../../../../scripts/selection_hybrid.py) reconstructs 1D predictions from stored base models with daily calibration using completed labels only. The earliest half of the reconstructed history is January–June 2024. All 16 comparisons of target and base reproduce the archived 1D forecasts to an absolute tolerance of 1e-10. The [memory log](memory.csv) records when labels entered the daily updates. All observed lags were at least one session.

For the overnight fits we reconstruct the five-session residual before the existing 08:30 common correction and measure the incremental market prediction conditional on those 08:30 variables. This avoids adding the existing correction twice. One-session market regressions use lagged price controls. We standardize and impute from the training period only. The market fits use date averages over eligible stocks. Sector and stock regressions center predictors by date and by date within sector respectively. Protected observations never supply overnight regression labels. The new overnight terms use data through 08:45 Eastern. Some inherited 59-input forecasts use bars ending at 09:00.

At each half-year boundary we independently compare the training mask with label completion dates. The [fit ledger](fits.csv) records 80 fits covering four targets, five bases including the control and four evaluation periods. The initial fits use 124 one-session dates or 120 five-session starts. The historical 2A predictions for combined and path_local are reproduced on all 59,160 evaluation rows within 1e-10. [Input and result hashes](audit.json) cover the stored panels and principal dependencies.

Run these commands at the project root with the prior studies present.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.selection_hybrid
.\.venv-training\Scripts\python.exe -m unittest tests.test_selection_hybrid
~~~
