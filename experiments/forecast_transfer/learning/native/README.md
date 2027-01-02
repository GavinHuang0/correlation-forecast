# Training history in the two preferred model families

The [native learning-curve fits](../../../../scripts/learning_native.py) vary the span of training labels with the same 30 companies, sector references and leave-one-out baskets. For each target we fit one model on the pooled universe and one per sector on the six companies in that sector. A sector's independent model also uses its own validation rows for tuning. Every history length predicts the same dates and stocks for that target.

## Timing

Within each expanding [v2 split](../../../../config/quant_training_protocol_v2.json), the shorter histories start one, two, three or five calendar years before the nominal test-half start. The expanding alternative uses all eligible history from December 28, 2017. The window is measured in calendar years, with the six-month validation period included. For example, one year for the 2025 H1 test uses 2024 H1 to fit the candidate settings and 2024 H2 to choose among them, then refits on eligible 2024 observations. No outcome may cross a training, validation or test boundary. The available price data preceding a rolling window still supply warm-up observations for lag features.

Holdout folds 06–13 span July 2022 through June 2026. The earlier folds supply out-of-sample history for subsequent calibration. The first five-year window requests July 2017, predating the first eligible examples, so it coincides with the expanding fit. The fit logs flag that case. Some sectors have gaps in the earlier panel. Energy, Financials, Health Care and Industrials have 14 one-session or 10 five-session usable dates in 2022 H1. This is the first validation half and the initial fitting half for the one-year model in fold 07. These early sparse periods can affect later calibration. Extended-hours inputs begin in November 2022, so adding history does not extend their coverage.

## Forecasts

- One session uses the 59 short-history inputs, including the three transformed regular-session correlations, with Elastic Net and XGBoost. For every training window the tree uses the same shallow configuration, the first in the v2 protocol. The maximum depth is two and the learning rate is 0.05. Validation chooses the tree count with a 2,000-round ceiling and 75-round stopping patience, the Elastic Net penalty and mixing parameter, and the tree share from 0%, 25%, 50%, 75% and 100%. This comparison does not reuse the former full-history tuning. Expect the one-session expanding reference to differ from the previous industry experiment.
- Five sessions use the 22 transformed core features plus the three transformed regular-session correlation lags. Validation selects the Lasso penalty. Both expanding Lasso references reproduce their prior pooled and independent [industry fits](../../industry/base/README.md) within 1e−10 Fisher z.
- Linear fits use training-only median imputation and standardization, including fresh preprocessing at refit. Tree fits retain native missing-value handling. All preprocessing, model selection and refitting occur within the available history.

One discarded penalty reached the 100,000-iteration limit during the Financials one-session LOO, one-year validation search for fold 07. In a check with a 1,000,000-iteration ceiling the candidate with alpha 0.0003 and L1 ratio 1 converged after 112,865 iterations. Its validation MSE of 11.99 was still far above the winner's 0.1511. Both searches selected alpha 0.03 and L1 ratio 1, which converged in 53 iterations. This warning did not change the selected forecast.

The forecast files (`outputs/forecast_transfer/learning/native`) store Fisher z before calendar or residual corrections. The ten prediction columns combine `pooled` or `separate` with `1`, `2`, `3`, `5` or `all`. See [one ETF](t1_etf.csv), [one LOO](t1_loo.csv), [five ETF](t2_etf.csv) and [five LOO](t2_loo.csv) for fitting dates, sample sizes and selected settings. The [audit](audit.json) records feature lists and file hashes.

Run from the repository root with the existing quantitative, history and industry archives.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.learning_native
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_learning_native.py'
```
