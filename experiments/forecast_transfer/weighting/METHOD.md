# How to reproduce the weighting and history studies

Use the existing [1A](../learning/README.md) and [1B.1](../expansion/README.md) archives and the original 30-stock controls. The [plan](PLAN.md) sets the main comparisons. The additional calibration and component checks below are exploratory. All model fits run locally. The datasets use a fixed survivor cohort and the test periods have been used during earlier research.

## Samples and timing

The original 30 keep exactly their prior inputs, labels, sector ETFs, five-peer LOO definitions and calendar. The 20 additions supply eligible training and validation records only. Each is paired with five original peers, regardless of its weight. Additional records are restricted to eligible original sector-dates. The [training code](../../../scripts/weight_fit.py) reuses the 1B.1 forecasting panel, original six-month validation blocks and outcome checks. Every label has to finish before the next partition starts. Forecasts for the original 30 start in 2022 H2 to supply prior errors. Evaluation spans 2024 H2 through 2026 H1 on 501 one-session dates and 485 five-session dates for each benchmark. Dates stop at June 30, 2026. The evaluation sample contains 59,160 predictions per configuration.

## 1B.2 — weighting and model selection

1. Each original training example has weight one. Each additional example has weight 0, 0.25, 0.50, 0.75 or 1. With complete dates these correspond to approximately 0%, 14%, 25%, 33% and 40% of the total objective weight on the new stocks. Zero-weight records are removed from every fitting step. The weights are unrelated to the 25% industry contribution in the forecast blend.
2. The [weighted estimator](../../../scripts/weight_estimator.py) uses training-only weighted median imputation and weighted scaling for the linear models. Missing columns with no observed values are set to zero. Regularization paths center the response and multiply observations by the square root of the mean-one weight. Selected linear models use scikit-learn sample weights. The shallow XGBoost trees receive unnormalized observation weights and retain their native handling of missing observations. Tree subsampling and regularization can therefore respond to sample size as well as composition.
3. For each fixed weight, select penalties, stopping rounds and tree shares on validation rows with that same weighting. Refit on training plus validation with fresh preprocessing. One-session fits combine Elastic Net and XGBoost on 59 inputs. Five-session fits use Lasso on 25. The zero and unit endpoints reproduce 1B.1. For the additional `fix` checks, hold the six-stock settings constant across fractions, refitting the parameters, preprocessing and trees.
4. Independently, select the weight for each target, model and half-year on validation losses **only for the original 30**. Each option first produces validation predictions without refitting on the validation labels. Ties prefer smaller weight. The pooled and independent options choose their own weights. For the partial model, both components use the same candidate weight and are blended in Fisher z before evaluating that candidate. The winner supplies the next half's base forecasts after refitting. Hyperparameter and weight selection share the same validation period. Only subsequent dates enter reported scores.
5. [Recalibrate every candidate](../../../scripts/weight_replay.py) on its own earlier original-stock errors, including the selected sequence. Keep the same premarket, common-error and calendar adjustments and protect the earlier earnings forecasts. The separate [calibration diagnostic](../../../scripts/weight_choice.py) keeps the same weight choices but switches between already calibrated, fixed-weight models. This isolates the effect of changing the historical error path.
6. The [component diagnostic](../../../scripts/weight_branch.py) adds training records only to the pooled part of the forecast or only to the industry part. It refits the error adjustments for each resulting 75/25 blend.

## 1B.3 — whether similar companies transfer better

See the [distance definition](similarity/METHOD.md) and [ranking script](../../../scripts/weight_similarity.py). Recompute ranks within every industry and forecast at each training cutoff, excluding validation. The nearest-two rule assigns 1, 1, 0 and 0. The smoother rule assigns 0.875, 0.625, 0.375 and 0.125. Both have the same nominal extra weight as four companies at 0.50 each. Also compare against the 1B.1 average loss from two predetermined eight-name groups. The company choices can be inspected in [the ranking files](similarity/choices/).

## 1C — crossed history and training width

The [current model comparison](../../../scripts/weight_history.py) crosses six, eight and ten stocks with two years, five years and all eligible labels. The last six months are included in the window and reserved for validation before refitting. Earlier prices remain available for feature warm-up. Prior calibration dates stay fixed. The comparison uses full weight for all eligible stocks to avoid selecting a fraction from the same test dates. Six-stock controls come from 1A. Eight- and ten-stock full histories come from 1B.1. Both groups of eight were trained individually. Average their squared errors after applying each model's own corrections. The first five-year calibration fit predates available labels and uses the identical expanding fit. The [ridge grid](history/grid/README.md) also covers one and three years. See [historical sources](history/SOURCES.md) for remaining limits.

## Scores

The [score tables](../../../scripts/weight_evidence.py) express gains as 100 × (1 − model MSE / reference MSE). Positive is better. `z` is the primary Fisher-transformed error scale. `rho` evaluates correlations after transforming the predictions back. Average stock losses within dates, then draw 2,000 matched moving-block resamples within each half-year, preserving all stocks together. `lo` and `hi` give pointwise 95% intervals with ten-date blocks, `lo20` and `hi20` use twenty dates. Simultaneous bands group the choices within each family, forecasting target, model structure, stage and scale. They do not cover the entire research program. Industry, individual stock, earnings, jump and omission splits are descriptive. The [verification script](../../../scripts/weight_verify.py) independently recomputes aggregate gains, checks protected rows, source hashes, label maturity and weights, and measures how the gain from additional stocks differs across training lengths.

## Commands

Run from the project root with the local training environment. Price coverage checks are separate and no additional data retrieval is required to reproduce the experiments.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.weight_fit uniform
.\.venv-training\Scripts\python.exe -m scripts.weight_replay uniform
.\.venv-training\Scripts\python.exe -m scripts.weight_evidence uniform
.\.venv-training\Scripts\python.exe -m scripts.weight_choice
.\.venv-training\Scripts\python.exe -m scripts.weight_branch
.\.venv-training\Scripts\python.exe -m scripts.weight_fit similarity
.\.venv-training\Scripts\python.exe -m scripts.weight_replay similarity
.\.venv-training\Scripts\python.exe -m scripts.weight_evidence similarity
.\.venv-training\Scripts\python.exe -m scripts.weight_history_grid
.\.venv-training\Scripts\python.exe -m scripts.weight_history
.\.venv-training\Scripts\python.exe -m scripts.weight_replay history
.\.venv-training\Scripts\python.exe -m scripts.weight_evidence history
.\.venv-training\Scripts\python.exe -m scripts.weight_verify
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p "test_weight*.py"
```
