# Independent industry fits before calibration

The [base forecaster](../../../../scripts/industry_base.py) uses the [v2 expanding half-year splits](../../../../config/quant_training_protocol_v2.json) for folds 06–13. Every model predicts Fisher z. Training begins with the eligible panel in December 2017. Each sector's fit uses its own eligible observations on the same calendar as the shared fit. The previous half-year supplies validation outcomes. Final fits include both training and validation observations, retaining the original exclusion of five-session outcomes that cross a block boundary. The last possible target end date is June 30, 2026.

## What each output means

All local variants fit the model coefficients, tree splits, imputation and scaling independently by sector. Cross-stock histories, sector benchmark features and market predictors retain their ordinary forecast-time definitions. The one-session fit uses 59 features in a blend of Elastic Net and XGBoost. The five-session fit uses Lasso and 25 correlation inputs. Both use the three additional lagged regular-session correlations and the Fisher transformation. The [previous input study](../../transfer/README.md) describes feature construction and pooled tuning.

| Column | One-session ETF and LOO | Five-session ETF and LOO |
|---|---|---|
| `pooled` | Archived joint fit across all industries with its existing blend weight | Archived joint fit, with alpha chosen by validation on all industries |
| `separate_fixed` | Local refits with the pooled tree settings, Elastic Net settings and blend weight | Local refits with pooled alpha |
| `separate` | Local refits with pooled tree and Elastic Net settings and sector-specific validation choice of blend weight | Local refits with sector-specific validation choice of alpha |
| `separate_local` | Local validation search over all tree settings, Elastic Net settings and blend weights | Same as `separate` |

The pooled one-session settings including iteration count originally came from the [quantitative rung 3](../../../quant_training/v2/README.md) fits. The completely local sensitivity retunes these settings with the current 59 features, using the same four tree configurations, 2,000 iteration cap, 75-step early stopping, validation loss, linear grids with boundary expansion, and tree weights 0, 0.25, 0.5, 0.75 or 1. The local trees run on CPU with the original seed. The separate blend-weight-only arm helps isolate the influence of tuning. For five sessions the code also independently replays both pooled Lasso choices and final predictions and compares with the archive to absolute tolerance 1e-10.

The [parent study](../PLAN.md) evaluates these forecasts before and after applying common calibration rules. The files here precede earnings and residual corrections.

## Coverage and audit

The original completeness filters reduce the 2022 H1 validation block for Energy, Financials, Health Care and Industrials to 14 one-session dates and 10 five-session dates each. Semiconductors has 124 and 120 dates. This affects the first historical forecast fold, which contributes to the later calibration history. The four main evaluation halves all have full six-stock coverage by sector.

The per-fit tables for [one ETF](t1_etf.csv), [one LOO](t1_loo.csv), [five ETF](t2_etf.csv) and [five LOO](t2_loo.csv) show local selections, train/validation/test counts, and checks on the label cutoff at both splits. The [audit](audit.json) includes source and output digests. Reproduce from the project root with the previous study's saved forecasts.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.industry_base
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_industry_base.py'
```
