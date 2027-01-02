# Five-session peer correlations after earnings

**Use recent regular-session correlations and Fisher-transform the inputs. Keep a separate correction for the first forecast after earnings.** In a replay of 18,150 stock forecasts over 605 dates, the best combined model reduced Fisher-z MSE by **7.18%** against the previous calendar model and **13.09%** against the active Lasso. It cut the calendar model's mean forecast error from −0.02758 to −0.00558. This is a candidate for a prospective test. The registry, trading studies and forward period are unchanged.

## Why the average forecast was low

**Different errors were canceling out.** The active model estimates correlation with an equal-weight basket of the other five sector stocks. It overpredicted on the 1,659 stock-days flagged for a possible earnings reaction in the forecast window. This partly offset underprediction on the other 16,491. The [previous calendar model](../persistence/README.md) addressed the first problem while leaving the second almost unchanged. Its stock intercepts sum to zero within each sector, so they cannot raise the average across stocks.

Signed errors are forecasts minus observations in Fisher z. The earnings flags include fallback dates and extra filing signals.

| Model | Earnings flagged | No flag | All forecasts | 95% interval for mean |
|---|---:|---:|---:|---:|
| Active Lasso | +0.1460 | −0.0284 | −0.0124 | [−0.0354, +0.0071] |
| Previous calendar and stock controls | −0.0181 | −0.0285 | −0.0276 | [−0.0505, −0.0091] |
| Refit with calendar, sector and peer controls, plus day +1 | −0.0184 | −0.0043 | −0.0056 | [−0.0266, +0.0115] |

**The shortfall varied over time and across sectors.** In 2025 H1, the active forecast averaged 0.8682 against 0.9242 realized. Excluding that half from scoring reduces the active model's average shortfall to 0.0019. The calendar model's remaining shortfall is 0.0169. That model's error ranged from −0.0724 in Financials to +0.0107 in Industrials. With lagged VIX at least 25 it was −0.1098 across just 38 dates. The full correction reduces the latter error to −0.0403. It still overpredicts in 2025 H2 and underpredicts for Semiconductors. See the [date, stock, sector and forecast-level breakdown](diagnostics.csv).

**Input timing and scale helped explain the errors.** The [target construction](../../../scripts/correlation_training/build_targets.py) uses regular-session covariance and variances over five sessions. The pair features in the original 22 inputs include overnight returns. The model also fits a linear function of raw correlations to a nonlinear Fisher-z target. In both the low and high ranges of the active forecast, it underpredicted z more than in the middle. Exact reproduction of both original fits and the following paired comparisons favor changing inputs over simply removing the Lasso penalty.

## Two ways to correct it

### Refit the underlying model

We reran the original training, validation and refit procedure, changing one feature choice at a time. Each fit used the original tuning grid. The added inputs are correlations from the previous 1, 5 and 21 regular sessions. The transform clips correlations to ±0.995 before applying atanh. [Reconstructing the lags](core/audit.json) from shifted daily components agreed to within 1.1 × 10⁻¹⁴ on comparable rows.

| Core input change | Fisher-z MSE reduction vs active, 95% interval | Half-years won |
|---|---:|---:|
| Transform the 22 inputs | 2.22% [0.06%, 4.45%] | 3/5 |
| Add three regular-session correlations | 2.88% [1.69%, 4.28%] | 5/5 |
| Both changes | **6.03% [3.14%, 8.82%]** | **5/5** |

The [combined refit](core/scores.csv) alone had mean error −0.00094. It still overpredicted flagged windows by 0.1685. Adding calendar controls remains important. The same two changes reduced unpenalized OLS error by 6.99% versus the original OLS. The new Lasso also improved all six [earlier half-years](core/earlier.csv) from 2021–2023, gaining 10.49% [7.06%, 13.88%] across 16,902 rows. Coverage was uneven in that period. The earlier comparison tests the core refit alone.

### Correct the archived forecasts or calibrate the refit

The [comparison table](scores.csv) uses the previous calendar model as the reference throughout this section. Each gap is the lagged Fisher-z correlation minus the original forecast. The intercept, calendar and stock effects are estimated jointly. The full-day and regular-session gap models use the same lookbacks. Directly comparing those two models, regular sessions won all five halves and reduced MSE 5.84% [2.95%, 9.01%].

| Model | Mean z error | MSE reduction vs calendar, 95% interval | Halves won |
|---|---:|---:|---:|
| Calendar and centered stock effects (`fixed`) | −0.02758 | Reference | - |
| Add a common intercept (`level`) | −0.00766 | +1.071% [−0.294, +2.528] | 4/5 |
| Roll the offset over 63 mature dates (`level_roll63`) | +0.00003 | −1.262% [−6.564, +4.325] | 0/5 |
| Fit a linear recalibration (`linear`) | −0.00409 | −0.947% [−2.472, +0.797] | 2/5 |
| Fit a quadratic recalibration (`curve`) | −0.00358 | −0.445% [−1.838, +1.413] | 3/5 |
| Use full-day gaps over 1, 5 and 21 sessions (`full_day`) | −0.01013 | −1.194% [−3.017, +0.749] | 3/5 |
| Use the 21-session regular-hours gap (`lag21`) | −0.00573 | +4.056% [+2.263, +6.067] | 5/5 |
| Use all three regular-hours gaps (`regular`) | −0.00578 | +4.712% [+2.618, +7.106] | 5/5 |
| Separate sector and common movements (`relative_common`) | −0.00702 | +4.075% [+1.654, +6.839] | 4/5 |
| Refit with Fisher inputs and regular hours, then add an intercept (`fisher_rth_level`) | −0.00484 | +6.101% [+2.316, +10.160] | 4/5 |
| Allow sector-specific offsets (`fisher_rth_sector`) | −0.00479 | +6.876% [+3.221, +10.835] | 4/5 |
| Also count peers expected to report (`fisher_rth_joint`) | −0.00559 | +7.104% [+3.267, +11.210] | 4/5 |
| Add the first post-earnings start (`fisher_rth_joint_d1`) | −0.00558 | +7.177% [+3.378, +11.279] | 4/5 |

The 63-date rolling offset almost eliminates average bias but increases MSE. Rolling 21 or 126 dates also increased MSE. The constant pooled bias accounts for only 1.41% of the calendar model's squared error. Of the full model's 7.18 percentage points of improvement, 1.35 come from the smaller pooled bias and 3.44 from better sector forecasts relative to the market on each date. The [error decomposition](components.csv) sums exactly to the MSE change.

For an easier update without a core refit, the three regular-session gaps plus an intercept are a strong alternative. The full model includes a count of peers flagged to report in the forecast window. Its incremental gain over the otherwise identical model with day +1 was 0.17% [−0.44%, 0.77%]. The version without the count is worth retaining as a simpler comparison.

## Does the post-earnings adjustment still help?

**Yes, on the first start after the reaction.** Day 0 is the first session affected by the release. Day +1 starts a five-session forecast covering +1 through +5. We use the previous session's one-day flag from advance notices available before 09:00 ET. Three of the 300 reports lacked an eligible +1 forecast in the purged five-session sample.

| Added feature on the recalibrated model with peer reporting counts | Incremental z-MSE reduction, 95% interval | Halves won |
|---|---:|---:|
| Only +1 | **+0.078% [+0.042%, +0.135%]** | 3/5 |
| +1 and +2 | +0.028% [−0.015%, +0.079%] | 3/5 |
| +1 through +30 | −0.243% [−0.583%, +0.094%] | 2/5 |
| Another sector member's +1 flag | −0.003% [−0.020%, +0.013%] | 2/5 |

On [297 affected forecasts](post.csv) across 169 dates, day +1 reduced error by **5.04% [2.78%, 7.18%]** and reduced overprediction from +0.0622 to +0.0421. On all other rows the change was −0.0004%. The benefit was 6.17% among 119 affected forecasts without a flagged peer and 3.99% on the other 178. Omitting peer counts raised the overall incremental gain to 0.151%, suggesting some apparent persistence reflects clustered earnings. The +1 coefficient was slightly positive in 2024 and negative in the last three halves. Day +1 beat the two-day alternative in every half.

## Robustness and limitations

- **Selection.** The combined candidate improved four of five halves versus the calendar, losing 0.66% in 2024 H1. It gained 4.03% excluding 2025 H1 and 4.31% excluding Financials from scoring. Each of the five groups formed by taking every fifth trading session improved, with gains of 4.70% to 9.27%. These groups overlap one another in realized dates, so they are sensitivity checks.
- **Prior results only.** Before each of the last four halves we [chose](selection.csv) the lowest-error model among 44 versions without a post feature using only earlier halves. We paired that choice with its day +1 version. [Error fell](selection_scores.csv) 6.28% [3.52%, 9.06%] versus the calendar, with day +1 adding 0.136% [0.083%, 0.215%] and helping all four times. The candidate set was developed on previously examined dates. Validation on fresh dates remains necessary.
- **Scale.** The inverse Fisher transform is nonlinear. A forecast of the mean z transformed back to correlation can overpredict mean raw correlation. The active raw bias was +0.01251, the calendar bias +0.00067 and the combined model bias +0.00979. Raw MSE fell 5.20% versus the calendar and 11.77% versus active. Fitting a separate raw offset on prior training errors brought raw bias to −0.00074. It reduced raw MSE another 0.57% [−0.63%, 1.53%] but increased MAE from 0.10028 to 0.10082. The raw-only offset leaves the z forecast unchanged.
- **Inference.** The study uses all 30 stocks, January 2024 through June 2026, and 2,000 paired moving-block draws of ten forecast dates within each half. All stocks on a date stay together. Pointwise 95% intervals condition on fitted predictions. The scores include 20-date sensitivity and approximate simultaneous intervals using maximum standardized bootstrap deviations within each comparison family and scale. Across 44 joint candidates the winning model's interval versus the calendar was [1.27%, 13.09%]. For day +1 across 44 models it was [0.012%, 0.144%]. These intervals cannot account for every prior study or changes to archived source availability.

## Reproduction

Run from the repository root with the previous calendar outputs, frozen panel and archived predictions available.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.peer_core_transform
.\.venv-training\Scripts\python.exe -m scripts.earnings_peer_bias
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_peer*.py'
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_earnings*.py'
```

The [core refit](../../../scripts/peer_core_transform.py) checks the original Lasso and OLS forecasts and [training cutoffs](core/training.csv). The [calibration runner](../../../scripts/earnings_peer_bias.py) reproduces the prior calendar forecasts, uses earlier out-of-sample residuals from November 30, 2022 onward and verifies label maturity before each half. Rolling offsets update only after the fifth session has closed. The [scoring code](../../../scripts/earnings_peer_analysis.py) reads the saved predictions under `outputs/earnings_calendar/peer_bias/`. See also [input hashes](inputs.json), [fitted coefficients](coefficients.csv), [bias, RMSE and MAE](metrics.csv), and [all paired scores](scores.csv). The suffixes `_d1`, `_d2` and `_d30` indicate the number of post-reaction forecast starts. `_other` rotates +1 to a different company within sector. `rho_` denotes a separately calibrated raw forecast.
