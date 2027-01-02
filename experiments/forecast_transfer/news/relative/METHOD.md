# Reproducing 5H.1–5H.3

[Results](README.md) · [Study plan](PLAN.md) · [Article screens](../forecast/filters/README.md) · [Inputs](inputs.json) · [All designs](feature_sets.csv)

## Morning features

Use the same 09:00 New York archive, visible name matches, market queue and withheld classification examples as [5G](../forecast/FEATURES.md). Apply the 72-hour near-copy screen using earlier selected excerpts, with ties ordered by article ID. This tests normalized headline equality or text cosine similarity of at least 0.80. The [main screen](inventory.csv) leaves 17,530 excerpts, 12,697 explicit issuer links and 5,358 stock-days with a named issuer. A stock can receive market and peer information with no article of its own. Controls using 08:45 or 08:00 remove later stories and recompute the screen within the fixed morning selection. They cannot recreate an earlier ranking or the provider's historical receipt times.

* **Direct** gives each matched company unit weight. **emb** and **qwen** use the cached Qwen3-Embedding-0.6B and Qwen3 4B estimates respectively. The **hybrid** uses 4B for event probabilities and the fixed average of both classifiers for market scope and central involvement. Classification and the withheld list are retrospective. January–March 2026 development cases were labeled later. The April–June 2026 slice has 62 one-session and 58 five-session starts and shares the archive's timing limitations.
* **5H.1.** Each article contributes once per stock and at most once per industry. Use the maximum company weight in the industry for that article. Count the market queue separately or weight by market scope. Take log(1 + total weight), then subtract the mean of the previous 63 sessions for each series. Zero counts remain in the series. Form four predictors from the result. These are mean industry activity, industry minus the average of the other four, issuer minus the average of the other five peers and activity in the market queue. The levels design skips the subtraction. The scaled design divides the centered values by their prior population standard deviations floored at 0.25 before taking contrasts. The absolute design uses logged issuer, industry and market totals. See [feature summaries](feature_columns.csv).
* **5H.2.** Fit [seven bounded coverage measures](BREADTH.md) separately as a group and alongside the four unusual activity measures. A shared category across separate reports approximates related coverage. It cannot establish that both articles refer to the same underlying event.
* **5H.3.** Generate yesterday's features on the full 501-morning exchange grid before selecting the 485 eligible five-session starts. Compare today alone, yesterday alone and both sets together. For controls, replace the current features with a complete strictly earlier morning randomly sampled with replacement from dates with sufficient history, or rotate all six issuers within each industry. Refit each control. For the two-morning tests the lag stays fixed. The [50 draws and five rotations](placebos.csv) are descriptive checks. The fraction beaten is unsuitable as a randomization p-value.

## Fitting and inference

Use the [5G correction](../forecast/METHOD.md) with the four v1 series. The first 64 sessions supply feature history and one lag. Usable training rows begin October 1, 2024. Fit monthly, separately per target, pooling unprotected rows with outcomes ending strictly before the first forecast in the month. Wait for at least 63 eligible completed dates. One-session corrections start January 2, 2025 with 373 active dates and five-session corrections start February 3 with 341. Keep unadjusted v1 during warm-up and earnings protection. [Fit dates](fits.csv) show the latest eligible outcome for each fit.

Standardize from training rows, clip at five standard deviations and recenter. Fit a ridge correction to centered Fisher-z residuals with penalty equal to the training row count in the sum-of-squares objective. Use half the predicted shift capped at ±0.10 z, with zero intercept adjustment. Convert completed forecasts to raw correlation with tanh.

The [scores](scores.csv) give 100 × (1 − candidate squared-error sum / reference squared-error sum). Each row identifies its own reference. Use family `v1` for comparisons with the frozen forecasts and `timing` for the main joint versus lag tests. `t1` denotes one session and `t2` denotes five sessions. [Metrics](metrics.csv) include bias, MAE and RMSE. [Segments](segments.csv) use scoring exclusions only. In the separate spring refit remove all forecasts overlapping March 24–April 11, 2025 from fitting and scoring. Preserve historical article inputs. For the industry omissions, keep the morning features fixed and remove one industry's outcomes from scoring alone or both fitting and scoring.

Use 2,000 paired moving-block draws of 10 dates within each half-year with all stocks together. Repeat with 20 dates. Split spring's surviving half-year at the gap for the refit. Pointwise 95% intervals condition on saved forecasts. Simultaneous intervals use the maximum standardized deviation across comparisons within family, target, sample and scale. They do not cover all research decisions. The [jump episodes](../../selection/robustness/episodes.csv) use the frozen realized market jump indicator only for scoring. [Attribution](attribution.csv) uses the same orthogonal market, industry and company split as 5G.

## Reproduction

Start in the repository root with the [5G archive and frozen panel](../forecast/METHOD.md), including the 5G filter decisions. Raw inputs and individual forecasts remain under the local output directory. The commands below use CPU only.

~~~powershell
$cpu = ".\.venv-training\Scripts\python.exe"
& $cpu -m scripts.news5h_features
& $cpu -m scripts.news5h_eval
& $cpu -m scripts.news5h_check
& $cpu -m scripts.news5h_stress
& $cpu -m scripts.news5h_placebo
& $cpu -m scripts.news5h_followup
& $cpu -m scripts.news5h_verify
& $cpu -m unittest discover -s tests -p "test_news5h*.py"
~~~

The [independent check](../../../../scripts/news5h_check.py) recomputes each paired gain and each available half-year gain from saved forecasts. It checks outcome hashes, the grid, lags, warm-up, spring masking, cap and earnings protection. The [final check](../../../../scripts/news5h_verify.py) reconciles supplemental aggregates to the primary scores and records [file hashes](verification.json). The follow-up script examines two components selected after scoring and introduces no additional predictors.
