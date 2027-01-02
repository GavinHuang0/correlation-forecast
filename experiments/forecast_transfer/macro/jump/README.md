# 3D — Do economic surprises predict market-wide jumps and their magnitude?

**Keep the 2B ranking as the warning benchmark.** Report surprises produced little improvement in the probability or expected severity of correlation jumps beyond prices and release timing. The expected excess forecast includes zero outcomes on ordinary days, so it rewards both identifying a jump and anticipating its size. The 3D estimates refer to raw market correlations, separately from the four stock forecasts.

## Market outcomes, July 2024 through June 2026

Each gain measures the percent reduction in out-of-sample MSE relative to lagged information, overnight market variables and release flags. Positive values mean better forecasts. Probability MSE is the Brier score. The ranges are pointwise 95% intervals for the addition of signed and absolute surprises. The final column adds SPY reaction interactions to those surprises and compares with the same reference.

| Horizon | Outcome | Surprises [95% interval] | Surprises and interactions |
|---|---|---:|---:|
| One session | Mean correlation | −0.778% [−1.968, +0.525] | −1.103% |
| One session | Jump probability | +0.096% [−2.094, +2.288] | −0.198% |
| One session | Expected excess | +0.520% [−2.097, +3.913] | +0.375% |
| Five sessions | Mean correlation | −0.424% [−1.088, +0.132] | −0.668% |
| Five sessions | Jump probability | −0.084% [−0.366, +0.213] | −0.144% |
| Five sessions | Expected excess | −0.009% [−0.527, +0.108] | −0.048% |

* **Very little overlap.** Each horizon included 85 first eligible forecast dates for these announcements. Only seven of 40 one-session jumps and **one of 23** five-session positive starts coincided with one of those dates. A five-session forecast before a release cannot use its eventual surprise even if the outcome window includes it.
* **April 4, 2025** was the sole positive five-session report start. The jobs data nudged the jump forecast from 3.22% to 3.42%. Average correlation rose from 0.360 to 0.796. None of the models issued a top-decile alert on any of the seven positive starts of the March 27–April 11 episode.
* **Bias during jumps persisted.** With surprises, the average level error on jump dates moved from −0.1553 to −0.1549 at one session and from −0.1705 to −0.1704 at five. The small gains on these dates were more than offset by higher error on ordinary dates. After adding controls for the raw SPY reaction, the full macro block still worsened mean-correlation MSE by 0.968% and 0.589%, respectively.
* **Conditional size was difficult.** On five-session jumps the average excess was 0.0819. The conditional surprise model predicted 0.0518 on those dates. Its small 0.075% conditional MSE improvement against the fitted base, with a pointwise interval of [+0.012%, +0.395%], had a within-family interval of [−0.247%, +0.397%]. It lost 0.709% against the simple shrunk historical size. At one session the comparable conditional gain over the fitted base was −0.015%. Estimating time-varying severity had no reliable advantage over constant size in the unconditional loss. Direct ridge on the excess also gave no clear gain over the probability-times-size model.

## Warning quality

The top-decile rule compares each estimate with its preceding 63 predictions. The ranking AUC uses the percentile over that same history. A positive five-session start is a date when the next five sessions' realized mean correlation rises at least 0.15 above the previous five. Consecutive and overlapping starts form episodes.

| Horizon | Model | Brier score | Rank AUC | Hits | False alarms | Episodes hit |
|---|---|---:|---:|---:|---:|---:|
| One | Earlier 2B blend | 0.07463 | 0.676 | 11/40 | 56 | 9/38 |
| One | Base | 0.07534 | 0.641 | 10/40 | 60 | 9/38 |
| One | Surprises | 0.07526 | 0.648 | 10/40 | 59 | 9/38 |
| One | Surprises and interactions | 0.07549 | 0.648 | 10/40 | 59 | 9/38 |
| Five | Earlier 2B blend | 0.04544 | 0.750 | 12/23 | 60 | 6/8 |
| Five | Base | 0.04429 | 0.721 | 12/23 | 64 | 5/8 |
| Five | Surprises | 0.04433 | 0.722 | 12/23 | 62 | 5/8 |
| Five | Surprises and interactions | 0.04435 | 0.720 | 12/23 | 59 | 5/8 |

The five-session base had lower Brier error than 2B because it forecast lower probabilities on quiet dates. Its mean probability was 5.40% versus the observed 4.74% and 2B's 8.29%. The same comparison reduced Brier error by 2.529% [−2.134%, +12.164%]. Adding surprises did not improve that result. The 2B blend ranked jumps better and provided early warnings for four of five eligible episodes, against three for the new base or surprise models. At one session the surprise model predicted 11.79% versus 7.98% observed and 13.05% for 2B.

## Definitions and timing

Each forecast concerns the mean correlation of all 435 pairs among the original 30 stocks. A jump requires an increase of at least 0.15 over the preceding five completed sessions. The [2B market history](../../shocks/detection/README.md) uses 15-minute return cross-products inside the calendar window. Each origin counts once per horizon. We exclude five-session starts that cross half-year boundaries.

The [models](../../../../scripts/macro_jump.py) refit each half on dates from November 2022 with completed outcomes strictly before the new test half. January–June 2024 supplies initial forecasts for the rolling warning threshold. The first July 2024 fits use 416 dates with 35 jumps at one session and 400 dates with just seven positive starts at five. The evaluation covers four halves through June 2026. The forecast cutoff is 09:00 Eastern. Overnight variables use observations only through 08:45. A release can enter only after publication and the timing buffer. The [Fed signal](../fed/README.md) measures futures repricing over the announcement and press conference and enters on the next session.

All models use the initial 2B estimation procedure. Scale continuously varying and binary predictors on their training rows and clip at four training standard deviations. Fit a ridge regression of future average correlation using a penalty of 0.5 times the training count. The probability combines a penalized logistic classifier and the smoothed fraction of earlier ridge residuals that would lift today's predicted level above the jump threshold. This matches the existing 2B recent model on the same inputs.

| Name | Included observations |
|---|---|
| night | Eight lagged price and volatility predictors plus nine overnight measures from 2B |
| base | Night plus four indicators for newly available CPI, PPI, jobs or Fed decisions |
| surprise | Base plus the signed and absolute standardized surprises of all four release types |
| interact | Surprise plus two interactions between the BLS surprises and the SPY move from 08:30 through 08:45 |
| response | Base plus signed SPY reaction, the earlier SPY gap and same-day major-release indicators multiplied by signed and absolute SPY reactions |
| response_add | Response plus all numerical surprises and both interactions |

The 2b comparator uses the earlier blend of long-history and recent overnight probabilities. Its expected excess uses the same constant conditional severity as the other probability-only comparison. Rate controls use the original expanding jump probability and the mean realized excess on the current model's earlier training dates.

## Distinguishing severity from probability

Let the excess be the amount by which the realized correlation rise exceeds 0.15, set to zero on non-jump dates. Squared error on that outcome rewards both finding jumps and estimating their magnitude. We also score severity only on realized jump dates as a diagnostic. That conditional score never selects a forecast.

* **size** estimates the conditional excess given a jump. Fit a ridge regression on prior jump dates, centered within those dates, with a penalty equal to the number of all training dates. The intercept is shrunk with ten pseudo-observations toward the pre-November 2022 historical mean conditional excess. Only fully completed prior windows enter that fixed estimate, covering 217 one-session and 153 five-session jumps. The result is clipped between zero and the maximum possible excess given the previous level.
* **tail** multiplies that size forecast by the predicted jump probability. This is the unconditional expected excess used in the transfer tests. Its units are raw correlation.
* **constant** uses the same probability and shrunk prior conditional mean without estimating severity slopes. **direct** fits a separate ridge regression on the realized excess using all training dates, then applies the same physical bounds.

## Inference and reproduction

The [score tables](scores.csv) report percent reductions in paired MSE. For probabilities this is Brier error. A positive number means lower error. The 95% pointwise intervals use 2,000 matched moving-block draws over dates within each test half, with ten-session and twenty-session blocks. Simultaneous intervals cover the comparison family for each horizon and measure separately. Conditional-size inference uses the same calendar blocks with zero contribution outside jumps. Empty denominators are omitted. Several five-session jumps overlap, and the intervals cannot compensate for the small count of independent episodes or prior research on these same dates.

[Absolute errors and bias](metrics.csv) · [Warning performance](alerts.csv) · [Episodes](episodes.csv) · [Training dates](fits.csv) · [Input hashes](models.json) · [Scoring hashes](evidence.json) · [Verification](verified.json)

Run from the project root after 2B and the daily macro feature file have been generated. The full forecast files include the initialization half. The h1 and h5 files use the exact 501 and 485 evaluation dates. The [verification script](../../../../scripts/macro_jump_verify.py) checks date alignment, independent earlier market outcomes, 2B probabilities, alert thresholds, fit chronology, pooled and subgroup scores and source digests.

~~~powershell
$python = ".\.venv-training\Scripts\python.exe"
& $python -m scripts.macro_jump
& $python -m scripts.macro_jump_scores
& $python -m scripts.macro_jump_verify
& $python -m unittest tests.test_macro_jump
~~~
