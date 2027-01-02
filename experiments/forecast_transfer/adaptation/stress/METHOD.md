# 1E data, checks and reproduction

The [design](PLAN.md) keeps the original 30 stocks in five sectors. We use all 13 January 2020 through June 2026 test halves in the [original protocol](../../../../config/quant_training_protocol_v2.json). The six months immediately before each test half are reserved for validation. Training starts on December 28, 2017 for the expanding models. Test, validation and training labels must finish inside their own partitions. In particular, the last four five-session starts of each half are excluded from testing. The final refit includes eligible training and validation records.

## Models

* The [current model families](../../../../scripts/adapt_fit.py) are a 59-input blend of Elastic Net and shallow boosted trees for one session and a 25-input Lasso for five sessions. Their outputs precede earnings, error and premarket adjustments. Input availability varies, especially before November 2022, when extended-hours features are absent. Adaptive weighting rules can change which penalties or tree shares win in validation. We assess the total effect of the fitting procedure.
* [Controlled ridge](../../../../scripts/adapt_stress_ridge.py) uses the same 22 Fisher-transformed core correlations plus three regular-session correlations at one, five and 21 sessions as [1A](../../learning/README.md). We impute missing values with weighted training means, standardize on those rows and minimize weighted mean squared loss plus a ridge penalty. Each fit selects its own penalty on unweighted prior validation. The code checks the expanding, three-year and five-year squared errors against the 1A grid for the previously scored dates. This is the comparison with consistent features through the full period.
* The second ridge study uses only the three regular-session lags. It draws from the dense label archive and keeps the same training start. It can score more dates because it does not require a complete long feature history. It matches the original labels on shared observations. Different predictors and training observations confound direct comparisons of its absolute errors with the other studies.
* Each model blends 75% pooled and 25% independently fitted industry predictions on the Fisher scale. All controls test uniform expanding and rolling three- and five-year windows, exponential decay with half-lives of 126, 252, 504 or 1,008 sessions, a one-year decay with a 25% floor and a 50/50 forecast average of rolling three years and expanding. Rolling window lengths include validation. The current model families also include all four risk-weighting rules in 1D.

### Earlier stress exposure

In a separate comparison, all three model families exclude training outcomes touching January–June 2019 or January–June 2020. The [current model refits](../../../../scripts/adapt_stress_omit.py) use the same predictors and hyperparameter search as the expanding full-history control. They score from 2021 H1, the first test whose six-month validation block starts after both exclusions. Tuning uses the same validation observations. Market history remains available for subsequent lagged predictors. Removing training examples tests labeled experience and changes sample size, including slightly different numbers of observations in each omitted half. It does not recreate a market where the omitted period never happened.

## Selection and stress outcomes

[Market reconstruction](../../../../scripts/adapt_stress_market.py) aligns 15-minute regular-session returns, honoring holidays and early closes. We average the 435 distinct stock-pair correlations after summing realized cross-products over the one- or five-session outcome. A jump is an increase of at least 0.15 above the prior five-session measure. A persistent high period has both readings at least 0.50 and no jump. Quiet periods have both below 0.35 and absolute change under 0.10. These are outcome groups. They never enter model selection or weighting.

There are [96 incomplete stock-days](gaps.csv) on 11 dates. We exclude affected market comparison windows from event statistics without imputing bars. All otherwise eligible individual forecasts stay in the main scores. The reconstructed correlation changes match the previous jump study to within 10⁻¹² where the samples overlap. Stock variances match available archived labels within numerical tolerance.

We group jump windows that overlap or touch. Recovery groups start 1–5, 6–10 or 11–20 trading sessions after the latest positive window ends. Follow-up stops when another jump occurs or the market measure is missing, including censored five-session origins at half-year boundaries. Five-session forecasts within a group can overlap. These descriptive groups show subsequent forecast errors conditional on no intervening jump. They do not identify a causal recovery time.

## Scores

[Score code](../../../../scripts/adapt_stress.py) uses equal weights per eligible stock forecast. Gain is 100 × (1 − candidate MSE / full-history MSE). Positive is lower error. Bias is forecast minus outcome. The primary scale is Fisher z, and rho transforms forecasts back to raw correlations.

Each model folder contains:

* **coverage.csv** gives eligible dates, full 30-stock dates, event coverage and each sector's count.
* **scores.csv** gives aggregate gains and 95% intervals from 2,000 paired moving-block resamples of 10 or 20 dates within each half. All stocks stay together. Simultaneous intervals apply within each target, scale, model family and set of comparisons. Wins count improvements over 10⁻⁸ percentage point and exclude ties. Early rolling models can coincide with expanding training.
* **segments.csv** reports errors, bias and gains by half, sector, stock, sample and five-session start offset. `history` includes 2020 onward, `omissions` starts in 2021. The `balanced` subset requires 30 stocks on a date, `observed` requires the complete market proxy, and `latest` covers 2024 H2 through 2026 H1. `episodes` counts distinct jump or post-jump clusters represented.
* **episodes.csv** follows up the event splits with 2,000 exploratory paired resamples of whole jump clusters and gains when removing each cluster in turn. Each resample pools the underlying losses. Long events and dates with more available stocks have more influence. These resamples do not address broader dependence across market phases or the full set of research decisions.

## Reproduction

From the repository root, first run the parent 1D fitting command if the saved native forecasts are absent. The remaining scripts require only the existing workspace archives.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.adapt_stress_market
.\.venv-training\Scripts\python.exe -m scripts.adapt_stress_ridge
.\.venv-training\Scripts\python.exe -m scripts.adapt_stress_omit
.\.venv-training\Scripts\python.exe -m scripts.adapt_stress
.\.venv-training\Scripts\python.exe -m scripts.adapt_stress_verify
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p "test_adapt_stress*.py"
```

[Verification](../../../../scripts/adapt_stress_verify.py) checks source and forecast digests, chronological fit records, and the published aggregate and jump gains on both scales. Tests independently reproduce weighted ridge with scikit-learn and cover missing bars, timing, clustered jumps and the two exclusions.
