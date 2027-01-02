# How to reproduce experiments 2A–2C

[Results](README.md) · [Plan](PLAN.md) · [Feature definitions](features/README.md) · [Jump probability methods](detection/README.md) · [Independent verification](audit/README.md)

## Sample and timing

The reference is the 1F.2 control, 75% pooled and 25% industry. At one session this is the tuned Elastic Net and XGBoost combination using 59 predictors. At five sessions it is Lasso with 25 predictors. We keep the same 30 stocks, five-peer groups and funds. The [reference replay](../../../scripts/shock_reference.py) reconstructs out-of-sample predictions from January 2024 onward, including prior-error calibration, earnings protection and stock corrections. It matches all July 2024–June 2026 reference forecasts within 10⁻¹⁰. The first half of 2024 initializes the residual estimation history.

The forecast is due at 09:00 New York time. The new measurements stop with the bar ending at 08:45. The existing models retain their original pre-open supplement through 09:00, including the existing one-session LOO gap correction and the five-session common price correction through 08:30. This is a historical availability assumption. Price adjustments, vendor corrections and the actual time of first receipt cannot be fully reconstructed from the archive. The retrospective stock selection and prior research on the same dates limit generalization.

We use four half-year test folds with earlier outcomes for fitting. A label must end before the first date of the next test half. Five-session outcomes stay within each half and can overlap within the half. Every day has a full 30-stock evaluation panel. The pre-existing earnings guard applies to 1,569 forecasts per one-session target and 2,803 per five-session target. Models can only change unprotected rows.

## 2A. Incremental overnight adjustment

The [adjustment model](../../../scripts/shock_adjust.py) standardizes each feature using the earlier training block, replaces missing observations with its training mean and limits standardized signals to ±4. Ridge regression uses a penalty equal to the training record count, with an unpenalized intercept for market forecasts. Shifts use actual minus predicted Fisher z, so a positive fitted error increases the prediction. Coefficients and [training dates](adjust/fits.csv) are saved for each half.

1. **Market.** Average earlier unprotected errors by date. For five sessions, use the forecast just before the existing 08:30 adjustment. Recreate that adjustment from the difference between a regularized regression given original lagged information plus 08:30 variables and one given only lagged information. Both calculations match within 10⁻¹⁰. Measure the incremental effect of adding new variables to the existing feature set. At one session the reference set for this step is lagged information alone. All earlier stock-level corrections stay in place.
2. **Industry.** Take each industry's mean unprotected error relative to that day's market mean. Center the sector predictors within each date over eligible rows. Sector inputs summarize ETF shocks, performance relative to SPY, peer agreement, magnitude and dispersion, response and availability. The resulting industry shifts average to zero among eligible stocks on each date.
3. **Company.** Fit each unprotected stock's error relative to other eligible observations in its sector by demeaning within sector and day. Predictors cover the stock move, differences from the ETF and peer group, alignment, pre-open variation and trading coverage. Center the stock signals within sector and day. A group with one unprotected stock receives zero stock-specific change. All test-time centering uses predictors and eligibility only.

The primary combined adjustment applies half the sum of these three shifts. The separate market, sector_only, stock_only and local arms apply the same half strength. The unshrunk variant applies all three shifts in full. Path, breadth and reduced market comparisons use full shifts. The path_local sensitivity combines the full SPY path and full sector and company shifts. The delayed control moves new features back 20 exchange sessions. The fresh sensitivity recalculates the combined correction using only instruments with a final bar ending at 08:45. The [extra SPY test](checks/scores.csv) assigns the 08:30 gap values to the two extra gap columns to measure the effect of ridge shrinkage alone at five sessions. This is an ordinary comparison of 08:30 and 08:45 at one session.

## 2B. Forecasting the market jump

The [detection report](detection/README.md) describes target construction, calibration, thresholds and episode timing. The market outcome is distinct from the stock-versus-basket targets. The lagged model uses market returns and volatility, VIX and prior correlations. The overnight model adds pre-open observations beginning November 2022. Their equally weighted probability, ranked against the last 63 forecasts, supplies the primary 2C signal. All time-varying rules use the saved out-of-sample rankings, including the prior half-year for initial ranking. The exploratory rolling probability correction is evaluated separately and never alters the primary rule.

## 2C. Forecast blending and controls

The [blending code](../../../scripts/shock_blend.py) applies a weight of 0.5 × clip((rank − 0.70) / 0.30, 0, 1) to the difference between the 1F.2 challenger and the incumbent on the Fisher-z scale. The remaining weight belongs to the incumbent. Long uses the older prices and short the original history. Only the five-session models have a separate short challenger because the one-session models already use all 59 predictors. Each component has already received its own original corrections. The primary 2C comparison leaves semiconductors unchanged throughout. The [weight summary](blend/weights.csv) records how often the rule was active.

* **dynamic_long** uses the primary score. **lag_long** uses the long-history lag-only score, **simple_long** combines the long and recent lag-only scores and **night_long** uses recent data with overnight signals. **switch_long** allocates 50% on an alert. The static, quarter and half rules use 7.5%, 25% and 50%. The 7.5% weight is the expected primary allocation for uniform ranks. Alternative price comparisons include absolute and downside SPY gaps, earlier pre-open models, and a recent gap-only addition to lagged inputs.
* **joint_long** adds the 2A correction to the primary blend on the 24 eligible names. The exploratory joint_quarter and joint_half do the same for static alternatives. Tilt starts at 25% and adds half the dynamic allocation. The same adjustment is applied after blending, with no new residual fit for the mixture.
* The [follow-up controls](../../../scripts/shock_checks.py) compare the primary rule with fixed 10%, the mean weight of the preceding 42 predictions, and weights delayed 20 prediction dates. The constant equal_ex_post uses the realized full-period average weight solely for retrospective attribution. It cannot serve as a real-time comparison. In this file, **both**, **prior_only**, **fixed25** and **fixed50** give 2A to all 30 stocks and change the 24-stock blend using the primary risk score, long lag-only score, 25% weight or 50% weight respectively. These follow-ups, the SPY decomposition and freshness tests are exploratory.

## Statistics and interpretation

The [paired evaluation](../../../scripts/shock_evidence.py) reports 100 × (1 − model MSE / reference MSE). Stock-dates receive equal weight. The raw scale uses tanh of each completed forecast. Bias is prediction minus observation. All intervals resample matched 10-session blocks 2,000 times within each half, keeping all stocks together. The lo20 and hi20 columns repeat the calculation at 20 sessions. The simultaneous limits cover the named family in each score table. Headline intervals are pointwise, without a correction across different forecasts, variants or previous work. We calculated the headline intervals from the original predictions, and the independent audit checks point estimates and timing.

In the score files, t1 and t2 denote one and five sessions. All, other4 and semi refer to 30, 24 and six names respectively. Segments include dates outside the first half of 2025, excluding March 24–April 11, and five staggered starting offsets. A large SPY gap is at least one trailing volatility unit. Episode diagnostics exclude each episode's positive origins in turn. The market labels are used for historical estimation and evaluation, never for selecting a forecast on the same day.

## Commands

Run from the project root using the cached inputs from the previous jump and 1F.2 studies. Generated predictions are under outputs/forecast_transfer/shocks. The results and manifests are beside this report. All commands use local data.

~~~powershell
$python = ".\.venv-training\Scripts\python.exe"
& $python -m scripts.shock_features
& $python -m scripts.shock_features --fresh
& $python -m scripts.shock_features_verify
& $python -m scripts.shock_reference
& $python -m scripts.shock_adjust
& $python -m scripts.shock_detect_history
& $python -m scripts.shock_detect
& $python -m scripts.shock_detect_scores
& $python -m scripts.shock_detect_calibration
& $python -m scripts.shock_blend
& $python -m scripts.shock_evidence
& $python -m scripts.shock_checks
& $python -m scripts.shock_audit
& $python -m unittest discover -s tests -p "test_shock*.py"
~~~
