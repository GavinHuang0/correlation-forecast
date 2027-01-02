# Adaptation study methods and reproduction

The [plan](PLAN.md) defines the primary study. We added [checks on daily calibration](evidence/scores.csv) and [five-session regime controls](gate/scores.csv) after seeing initial results. Treat these as exploratory. The archive contains a selected set of surviving companies. All results are historical development results. Trading, registration and the 2027 evaluation are outside this study.

## Training and test rows

We kept the project’s [13 chronological half-year splits](../../../config/quant_training_protocol_v2.json). The first forecast is in January 2020. The final target ends on June 30, 2026. Every base model is trained on earlier labels, tuned on the previous half-year, refit on training and validation, then scored on the next half. A label has to finish in its own partition. Earlier inputs can use history before the first eligible training label. The original 30 stocks, five-peer baskets and sector ETFs are fixed. Most early dates lack some extended-hours features, and some historical dates have fewer stocks. The [stress study](stress/README.md) measures the effect of coverage.

The [training script](../../../scripts/adapt_fit.py) uses the 1A models. One session uses 59 inputs with Elastic Net and a shallow XGBoost model, and five sessions use 25 inputs with Lasso. The final base is 75% pooled and 25% independent industry predictions on the Fisher scale. We reproduce the full, three-year and five-year controls by using the [1A archive](../learning/native/README.md) for July 2022 onward and the same fitting code before that. Penalty, tree rounds and tree share are selected with equal-weight validation MSE. For weighted fits the linear imputation, scaling and path use training weights, and trees receive mean-one row weights. Weighting is recomputed at the validation and test cutoffs for the two fits. The [inherited estimator](../../../scripts/weight_estimator.py) handles missing features.

## 1D.1 and 1D.3

Age is the number of official sessions between the example and the first forecast in the next block. Each weight is divided by its mean within the corresponding pooled or industry fit.

| Code | Definition |
|---|---|
| full, roll3, roll5 | All eligible examples, last 3 years, or last 5 years, including the validation block |
| h126, h252, h504, h1008 | Exponential weight 2 to the power of −age divided by half-life in sessions |
| floor | 0.25 + 0.75 × one-year exponential weight |
| mix | Equal combination of full and roll3 forecasts |
| stress | Use floor, restoring weight one on historical observations with lagged VIX at least 25 |
| match | Select the higher-risk model at a score of 0.5 or higher and lower-risk otherwise |
| smooth | Combine both models using the score as the share on the higher-risk forecast |
| joint | As smooth, with both training weights additionally multiplied by floor |

The score for each stock uses only prior-session inputs. Map lagged VIX linearly from 15 to 27, lagged stock realized volatility from 0.009 to 0.025 and lagged five-session peer correlation from 0.50 to 0.80. Clip each at zero and one. Give VIX 50% and the others 25% each. Missing local inputs use the scaled VIX value. These fixed ranges are research choices. Higher-risk training weights are 0.2 + 0.8 × score. Lower-risk weights are 0.2 + 0.8 × (1 − score). These choices preserve some information from the other state.

For the five-session [comparison of the same two fitted models](../../../scripts/adapt_gate.py), change just the prediction weights to a constant half, the score from 20 sessions earlier (half when missing), the inverse, lagged VIX alone, or a hard threshold. Verify that the refitted smooth and hard variants reproduce the original forecasts. Refit the earlier-error adjustments separately for each rule.

## 1D.2

For all primary base alternatives, [replay the existing calibration and downstream corrections](../../../scripts/adapt_replay.py) on their own earlier out-of-sample errors. For the calibration experiments keep the existing tuned base fixed. The one-session incumbent uses the wider tree search in [the industry study](../industry/README.md), so it differs slightly from the matched full control. The two five-session references coincide.

Calibration uses predictions starting November 30, 2022. From January 2024 onward, fit the joint fixed effects for the calendar and 30 company levels on all previous halves. The first half of 2024 initializes the downstream corrections. Scoring starts July 2024. We replace every protected earnings prediction with its archived value before applying the existing ordinary-day corrections. Their forecast-time filters preserve all protected rows exactly.

* The incumbent uses 126-session decay for one-session ETF and adds volatility similarity for five-session ETF. Both LOO models use equal weights. The alternative equal and m21 through m504 models fit the joint calibration once per half with uniform or exponential weights. Shrink averages the equal and 63-session estimates.
* For daily updates, freeze the equal-weight event coefficients for each half. Subtract those effects from the entire eligible residual history. At each forecast origin, average those residuals separately by stock, using only targets that have already ended. The current half contributes as labels mature. The online models use equal or exponential weighting. Frozen63 and frozen252 retain the initial daily estimates for the full half. Comparing online to frozen isolates the effect of adding new observations while holding the event treatment fixed.
* Split decomposes the daily correction into a cross-stock mean, sector minus market mean, and stock minus sector mean. These use 21, 63 and 252 sessions respectively. Reverse_split reverses the fast and slow components. Half_split averages split and online252. Accelerate uses 21 sessions when the magnitude of the last completed common error exceeds the prior 125-date 90th percentile and 252 otherwise.
* Check m126 and split jointly with five age and risk specifications. The additional smooth and hard combinations with online63 and online252 are exploratory follow-ups.

## Earlier daily updates

The [extra replay](../../../scripts/adapt_earlier.py) uses 2020 predictions to initialize a per-stock 252-session correction and tests it from 2021 onward. Freeze the error estimate at each half-year start, or update daily with the same half-life. Only earlier completed labels enter either version. Compare age-neutral full training with smooth and hard risk models under both update schedules. The early dates end June 2024. This simplified comparison omits the calendar and subsequent corrections, so its effect sizes are not incremental improvements on the tuned research models. The script also perturbs all outcomes from July 2024 onward to verify that earlier predictions are unchanged.

## Interpretation of the tables

In the [scores](evidence/scores.csv), each gain is 100 × (1 − model MSE / reference MSE). The primary scale is z. The rho check first transforms predictions back to correlations. The base sample precedes all calibration and the final sample includes downstream corrections. Both contain the same 59,160 stock forecasts per complete configuration. Compare training and regime variants with full, and use the incumbent family to compare them with tuned. Memory and daily updating variants are relative to tuned. Metrics include [absolute errors](evidence/metrics.csv) and [descriptive subgroups](evidence/segments.csv).

Pointwise 95% intervals use 2,000 paired moving-block resamples of ten consecutive origins within half-years. All stocks on a date move together. The comparison files also report 20-date intervals and simultaneous intervals within each target, scale, sample and family. These do not correct for the full research history. A jump means that the subsequent average pairwise correlation rises at least 0.15 above the preceding five sessions. It is a descriptive outcome. Five-session origins overlap, so the five offsets and jump episodes are important checks.

## Reproduction

From the project root with the existing 1A and industry archives, use the training environment. The [historical stress study](stress/README.md), [older-price pilot](pilot/METHOD.md) and [source checks](sources/README.md) provide their own commands.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.adapt_fit
.\.venv-training\Scripts\python.exe -m scripts.adapt_replay
.\.venv-training\Scripts\python.exe -m scripts.adapt_evidence
.\.venv-training\Scripts\python.exe -m scripts.adapt_gate
.\.venv-training\Scripts\python.exe -m scripts.adapt_earlier
.\.venv-training\Scripts\python.exe -m scripts.adapt_verify
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p "test_adapt*.py"
~~~
