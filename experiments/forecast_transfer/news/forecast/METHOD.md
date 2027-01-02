# How to read and reproduce 5G

[Results](README.md) · [Pre-scoring plan](PLAN.md) · [Feature definitions](FEATURES.md) · [Fiscal.ai transfer](fiscal/README.md) · [Input sensitivities](filters/README.md)

## Timing and outcomes

Each row is a stock, benchmark and forecast origin. Dates and earnings masks come from [frozen v1](../../selection/frozen/v1/manifest.json). We check all four forecast columns against the original selection panel and join outcomes by exact stock, industry, date, fold, target and horizon end. We do not infer the last four five-session outcomes at any half-year boundary.

* **Training.** Use separate expanding models for each of the four targets. Pool all 30 stocks, exclude protected earnings rows and require outcome end strictly before the month's first forecast. Define the target as actual minus v1 on the Fisher-z scale. Fit the same correction again on 2C errors and, as a sensitivity for five-session LOO, on the path alternative's errors.
* **Correction.** Subtract the training feature mean, divide by the training population standard deviation, set zero-variance columns to zero and clip at ±5. Recenter after clipping. Use linear ridge regression with mean squared loss plus the sum of squared coefficients. Center the training residuals to avoid an intercept adjustment. Add half of the fitted correction capped at ±0.10 z. Also compare the full correction under the same cap. No forecast-error-driven hyperparameter selection.
* **Warm-up.** Require 63 completed dates for monthly refitting. Corrections start October 1, 2024 at one session and November 1 at five sessions. Use unmodified v1 when a fit is unavailable or a stock-day is protected. Retain those rows in the main comparison. A zero news count remains an observation in the training distribution, so a centered model can make a correction even on a no-news date.
* **Chronology.** The forecast adjustment observes only past completed outcomes. The text classifiers are a retrospective transformation of the archive. Their development examples come from January–March 2026 and were labeled later. The projection script refits 5E classifiers on development data alone and reproduces their unscaled score vectors on the later 5E cases to a tolerance of 1e-8 before saving archive probabilities. Neither the classifier nor the news provider's exact version is known to have been available historically. The post-March slice does not eliminate this limitation.

## Paired comparisons

A score is 100 × (1 − candidate squared-error sum / reference squared-error sum). References vary by row. Primary error is measured on Fisher z. Raw correlation uses tanh of each completed forecast before computing the error. Gains are relative percentages of the reference error. [Scores](eval_scores.csv) include all rows, dates after warm-up, April–June 2026 and a refit that excludes forecasts overlapping March 24–April 11, 2025 from training and evaluation. A separate [segment table](eval_segments.csv) omits the episode from scoring only. Jumps use the original selection labels solely to explain realized errors.

The [evaluator](../../../../scripts/news5g_eval.py) draws whole dates in contiguous 10-session blocks within each half-year, with 2,000 replicates and a 20-session check. In the episode exclusion refit it resamples the two surviving parts of 2025 H1 separately. The intervals condition on the fitted forecasts. Each simultaneous interval accounts for the family of comparisons within a target, scale and sample. It does not adjust across every research stage. Jump slices are descriptive and five-session starts can overlap.

* The v1 family compares each primary design and negative control with v1. The contrasts family compares feature sets directly. The placebo family compares the main hybrid with one-day delayed inputs, a random strictly earlier morning for all stocks, and a one-stock rotation within each industry. Each control is refitted from scratch. Date reassignment preserves the industry and market structure of the source morning. The first date gets zeros when no prior date exists.
* The [component diagnostic](attribution.csv) splits each change in prediction among unprotected rows into the common daily mean, the industry mean minus the daily mean and the stock's deviation from its industry mean. For each component d and reference residual e = actual − reference, its contribution equals 100 × sum(2ed − d²) / sum(e²). Contributions add exactly over complete dates because the components are orthogonal. The common part can come from any predictor. This calculation cannot attribute causality to market news.
* [Repeated controls](placebo_summary.csv) check all five within-industry rotations and 50 random earlier-date draws with replacement. Their rank counts describe the sensitivity to input assignment. They are unsuitable as randomization p-values. [Near-duplicate and cutoff checks](filters/README.md), the component split and repeated controls are supplemental analyses designed after inspecting the simpler models. They do not determine the primary model.
* The [jump episode check](episode_summary.csv) uses the [selection study's episode boundaries](../../selection/robustness/episodes.csv) to separate overlapping starts. We added it to investigate the observed change in sign on jump dates after omitting spring. One comparison omits spring in evaluation alone. Another excludes overlapping windows from both training and evaluation. Within each variant we then omit one remaining episode at a time in scoring only. These are exploratory diagnostics.

## Reproduction

Run from the repository root with the existing [5C](../routing/README.md), [5D](../reference/README.md), [5E](../extractors/README.md), [5F](../providers/README.md), original W17 and frozen selection archives. Local model weights, article text, hidden states and prediction-level files remain outside the shared reports.

~~~powershell
$cpu = ".\.venv-training\Scripts\python.exe"
$gpu = ".\.venv-llama31\Scripts\python.exe"
& $cpu -m scripts.news5g_prepare
& $gpu -m scripts.news5g_vectors emb --batch 64
& $gpu -m scripts.news5g_vectors qwen --batch 24
& $cpu -m scripts.news5g_probabilities
& $cpu -m scripts.news5g_features w17 words emb qwen hybrid
& $cpu -m scripts.news5g_eval
& $cpu -m scripts.news5g_fiscal
& $cpu -m scripts.news5g_filters
& $cpu -m scripts.news5g_controls
& $cpu -m scripts.news5g_attribution
& $cpu -m scripts.news5g_episodes
& $cpu -m unittest discover -s tests -p "test_news5*.py"
& $cpu -m scripts.news5g_verify
~~~

The [vector extraction](../../../../scripts/news5g_vectors.py) reuses both answer orders for the 4B model and checks model revisions and files before inference. It resumes in blocks with matching hashes. The [verification script](../../../../scripts/news5g_verify.py) compares input and output hashes to the source manifests, checks prediction alignment, and recomputes the paired loss ratios from local forecasts. See [runtime](runtime.csv), [fit dates](eval_fits.csv), [correction magnitudes](eval_shifts.csv), [model errors](eval_metrics.csv) and [verification](verification.json).
