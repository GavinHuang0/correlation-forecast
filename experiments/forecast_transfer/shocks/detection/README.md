# 2B — predicting jumps in broad market correlation

**The five-session warnings ranked risky days reasonably well, yet missed all seven positive starts in the spring 2025 episode.** The primary model warned on four of the five episodes offering a chance to warn strictly before the first one-day jump. It also produced 60 false alarms. Overnight information added little to a matched lag-only combination. Use this signal as a research ranking for [2C](../README.md).

## Results from July 2024 to June 2026

A jump occurs if the realized average correlation of the 435 distinct stock pairs rises at least 0.15 above the previous five sessions. The one- and five-session forecasts use the same stocks and dates as [1F.2](../../extension/README.md). Each forecast date counts once. The first AUC column evaluates the estimated probability. The second evaluates the percentile of that estimate relative to the preceding 63 predictions.

| Horizon and model | Brier score ↓ | AUC | Rank AUC | Hits | False alarms | First positive dates caught |
|---|---:|---:|---:|---:|---:|---:|
| One, primary | 0.07463 | 0.659 | 0.676 | 11/40 | 56 | 9/38 |
| One, lag-only blend | 0.07479 | 0.664 | 0.684 | 10/40 | 57 | 8/38 |
| One, long lag-only | 0.07542 | 0.683 | 0.703 | 10/40 | 55 | 8/38 |
| One, recent lag-only | 0.07465 | 0.626 | 0.648 | 10/40 | 61 | 9/38 |
| One, recent with overnight | 0.07465 | 0.616 | 0.641 | 9/40 | 60 | 8/38 |
| One, previous price warning | 0.07653 | 0.635 | 0.666 | 10/40 | 57 | 9/38 |
| One, previous pre-open warning | 0.07509 | 0.636 | 0.674 | 11/40 | 56 | 10/38 |
| Five, primary | 0.04544 | 0.719 | 0.750 | 12/23 | 60 | 5/8 |
| Five, lag-only blend | 0.04583 | 0.702 | 0.742 | 13/23 | 60 | 6/8 |
| Five, long lag-only | 0.04869 | 0.732 | 0.749 | 11/23 | 53 | 5/8 |
| Five, recent lag-only | 0.04489 | 0.636 | 0.699 | 13/23 | 63 | 6/8 |
| Five, recent with overnight | 0.04435 | 0.663 | 0.717 | 12/23 | 65 | 5/8 |
| Five, previous price warning | 0.04692 | 0.645 | 0.698 | 13/23 | 70 | 6/8 |
| Five, previous pre-open warning | 0.04726 | 0.642 | 0.711 | 12/23 | 67 | 4/8 |

The primary rule raised an alert when the estimate exceeded the 90th percentile of the previous 63 predictions. The frequency can exceed 10% as the score distribution changes. Of 501 one-session dates, 7.98% were jumps and 16.42% of alerts were correct. For 485 five-session dates those shares were 4.74% and 16.67%. The mechanical absolute SPY gap alone triggered six one-session and four five-session true positives, with 56 false positives at each horizon.

**The incremental overnight effect was small.** Substituting overnight inputs into the recent component of the otherwise identical lag-only blend lowered Brier error 0.221% [−0.598%, +0.948%] for one session and 0.851% [−0.464%, +2.330%] for five. Comparing recent fits alone gave 0.007% and 1.213% gains. Adding only the absolute SPY gap raised error by 0.711% and 0.580%. Against a smoothed historical jump frequency the primary Brier gains were −0.985% and +0.471%. The Brier score is the mean squared error of a probability forecast, separate from errors in the stock correlation forecasts.

**Episode timing matters.** We merge positive windows that overlap or immediately follow one another. A strictly early alert requires a positive start before the first realized daily jump in the episode whose window includes that day. The five-session signal caught at least one positive start in six of eight episodes, with advance warning in four of five eligible episodes. The lag-only blend also warned early in four. Both December 2024 and March 27–April 11, 2025 were missed by the primary rule. Excluding March 24–April 11, the five-session signal caught 12/16 jumps with 60 false alarms and a rank AUC of 0.872. Positive starts overlap, so this represents very few independent events.

[Metrics](metrics.csv) · [Brier comparisons](paired.csv) · [Episodes](episodes.csv) · [Time periods and starting offsets](segments.csv)

## Exploratory probability calibration

The five-session primary forecast averaged 5.31% in 2025 H1 when 11.86% of dates jumped, then 11.09% in 2026 H1 when none did. We tested one odds correction for this drift. It leaves the original research rankings and 2C forecasts untouched.

| Horizon | Observed | Predicted before → after | Brier gain vs original [95% interval] | Brier gain vs long / trailing rates | AUC before → after |
|---|---:|---:|---:|---:|---:|
| One | 7.98% | 13.05% → 10.87% | +3.19% [+0.89%, +6.20%] | +2.24% / +1.62% | 0.659 → 0.670 |
| Five | 4.74% | 8.29% → 6.67% | +1.78% [−1.51%, +9.26%] | +2.24% / +3.11% | 0.719 → 0.667 |

Intervals against both rate benchmarks include zero at both horizons. Recomputing the rolling threshold on adjusted estimates produced 11 hits and 51 false alarms at one session, 13 hits and 56 false alarms at five. The five-session model still missed the seven spring starts. That period's Brier error rose 4.19% after adjustment. One-session calibration merits another test on fresh dates.

Only predictions made out of sample since January 2024 and **ending** within the prior 252 exchange sessions enter the odds adjustment. If q is their mean prediction, n their count and k the observed jumps, the adjusted historical rate is (k + 126q) / (n + 126). The difference between its log odds and those of q shifts today's log odds. The shift starts at zero. This shrinks toward no change with 126 prior observations. The trailing benchmark uses eligible labels ending in the same window and a half-event smoothing correction. The long benchmark uses all eligible earlier training observations, updated each half. In [online.csv](online.csv), calibration_gain is the percentage reduction in Brier error for the adjusted primary relative to the named row.

## Implementation

* The [long history](../../../../scripts/shock_detect_history.py) forms each stock's regular-session log returns from the 2013–15 extension and the original 2016–26 archive. The first return begins at the opening print. A missing grid interval excludes the affected day from cross-products, with no interpolation. Of 3,393 sessions through June 2026, 23 lacked complete market outcomes. Pairwise correlation normalizes the summed cross-products over each window. Only completed past windows enter predictors. All reconstructed labels and eight original predictors matched the existing [jump study](../../jumps/README.md) to within 2 × 10⁻¹⁵.
* The [probability models](../../../../scripts/shock_detect.py) refit each half-year. Training outcomes finish before the first forecast. We exclude windows crossing half-years. Five-session training in July 2024 had 160 positive starts among 2,340 eligible long-history dates from February 2013 and seven among 400 dates with overnight coverage from November 2022. The one-session counts were 252/2,492 and 35/416. The earlier start than 1F.2 is possible because this model needs only 21 prior sessions. The primary model averages the long lag-only and recent overnight models. Each averages a penalized logistic probability with an exceedance probability from ridge regression on realized future correlation and its empirical training residuals. We retained the [earlier study's fixed penalties](../../../../scripts/jump_models.py), training-only scaling, clipping and half-count smoothing. There was no search over test outcomes.
* Lag features are prior one-, five- and 21-day mean correlations, prior market return and absolute return, relative variance-based volatility, log VIX and VIX change. The [overnight component](../features/README.md) adds the normalized absolute SPY gap, downside, absolute 08:30–08:45 response, pre-open path variation, stock breadth, median shock size, stock dispersion, ETF dispersion and stock alignment with SPY. All new data end by 08:45 Eastern. The previous price and pre-open comparisons use stored tail_price and tail_reaction predictions from the earlier jump study.
* The [date scores](../../../../scripts/shock_detect_scores.py) preserve half-year boundaries and use 2,000 paired moving-block resamples, with 10-session pointwise intervals, 20-session checks and simultaneous bounds for the comparison set at each horizon. The [odds adjustment](../../../../scripts/shock_detect_calibration.py) is exploratory. All dates come from previously inspected development periods on a retrospectively selected universe. Timing and calibration results should be checked on later data.

[Training dates and jump counts](fits.csv) · [History hashes](history.json) · [Model hashes](models.json) · [Score hashes](audit.json) · [Calibration hashes](online.json)

Run from the project root after 1F.2 and 2A feature construction.

~~~powershell
$python = ".\.venv-training\Scripts\python.exe"
& $python -m scripts.shock_detect_history
& $python -m scripts.shock_detect
& $python -m scripts.shock_detect_scores
& $python -m scripts.shock_detect_calibration
& $python -m unittest tests.test_shock_detect
~~~
