# Experiment 1F.2 methods and reproduction

[Results](README.md) · [Initial design](PLAN.md) · [Earlier adaptation and stress tests](../adaptation/README.md)

## Sources, construction and checks

* [Prices and corporate actions](prices/README.md) cover January 2013 to December 2015 for the original 30 firms, their five ETFs and SPY. The January 2016 overlap anchors units and checks discrepancies. The [independent target comparison](../../../scripts/extend_overlap.py) forms 15-minute log returns from each source separately. The first return each day starts at the opening price. Peer portfolios average the five other stocks' simple returns. One-session and five-session targets use realized cross-products scaled by realized variances. A missing interval invalidates the common day. We compared the original-feed reconstruction with archived labels before comparing vendors.
* [Core features and targets](core/METHOD.md) use consecutive official calendar positions. Rebuilding the overlapping 1,890 stock-dates reproduced all 96 numeric fields within 7.5 × 10⁻¹⁴. The [context rebuild](context/README.md) reproduced all 34 original context fields on 6,714 overlapping model rows through 2018. Pre-open and post-close data follow the existing availability flags. Archived schedules and retrospectively adjusted prices can differ from what was available in real time.
* The [panel builder](../../../scripts/extend_panel.py) requires matching context keys and preserves all 58,500 original rows exactly. The main extension contains 20,298 earlier rows and a separate set of 1,986 peer-only stock-dates. Each fit requires its own observed target and persistence feature. The [eligible counts](panel/coverage.csv) therefore differ by forecast. [Predictor coverage](panel/inputs.csv) records missingness. A valid training example can have some unavailable predictors. Linear models retain the existing fit-time preprocessing and trees retain missing-value handling. Prices and labels are never interpolated.
* Standard eligibility requires the original sector state and ETF core. The extra semiconductor LOO test requires the complete sector state and peer core while allowing missing ETF core fields. It keeps the same common-bar and five-stock basket rules. The separate [sensitivity check](../../../scripts/extend_checks.py) requires all 25 core and regular-session predictors for older LOO examples. It also re-estimates the [1D](../adaptation/METHOD.md) smooth weighting model on the extra four-industry history.

## What the model names mean

Each [fit](../../../scripts/extend_fit.py) combines 75% pooled and 25% industry predictions. Every model refits from its own training sample. Chronological training and validation windows exclude labels finishing on or after the next window's first forecast. We keep the validation and test rows fixed. Validation examples enter the refit once settings have been chosen. The [original fits](control/) and [longer fits](extended/) list input counts, periods, sample sizes and settings by fold and sector. In the files, t1 denotes one session and t2 denotes five sessions. LOO denotes the stock's correlation with its five peers, ETF its correlation with its industry fund.

| History prefix | Labels used in addition to the original panel |
|---|---|
| control | None. Original prices begin in January 2016 and training dates begin December 28, 2017. |
| short | Four industries from December 28, 2016 |
| warm | Four industries from January 4, 2016. Earlier prices supply lagged features. |
| four | Four industries from December 29, 2014. Indirect effects on semiconductors through pooled fits and corrections are allowed. |
| hold | Same fits as four, with semiconductor forecasts restored to the corresponding control before calibration, before downstream adjustments and at final output |
| all | Same as four with the strict semiconductor additions |
| plus | Same as all with the extra peer-only semiconductor examples, LOO only |

| Model suffix | One session | Five sessions |
|---|---|---|
| fixed | Incumbent 59-input Elastic Net and XGBoost settings for each half and industry, with preprocessing, coefficients and trees refitted | Incumbent 25-input Lasso penalties held fixed during refitting |
| native | 1A matched 59-input search, one shallow tree configuration, early stopping, Elastic Net penalty and blend selected on validation | Incumbent 25-input Lasso with penalty reselected on validation |
| wide | The one-session reference already uses all 59 predictors | 59-input Lasso with penalty reselected on validation |

The 25-input model uses 22 core inputs and the one-, five- and 21-session regular-session correlation lags. The full version adds 34 context fields. Both apply the earlier fixed transforms, including Fisher transforms of correlation predictors. The [replay](../../../scripts/extend_replay.py) checks the reference predictions against 1D within 10⁻¹⁰ and repeats prior-error calibration, earnings protection, residual corrections and premarket adjustments. The reference for one session is control_fixed. For five sessions it is control_native.

## Reading the results

* [Final policies](evidence/policies.csv) are the headline comparisons. The [summary calculation](../../../scripts/extend_summary.py) holds the current semiconductor outputs constant for the 30-stock comparison, even when the other stocks switch between 25 and 59 inputs. It combines completed forecasts without another round of calibration. The other4 rows exclude the six stocks from scoring. The labels full_extended and full_original use 59 inputs on the 24 stocks, current_extended and unchanged use the current feature set.
* [All scores](evidence/scores.csv) compare variants within each model family and against the incumbent. In this table, hold_wide retains control_wide for semiconductor forecasts. A cross-model comparison of hold_wide and control_native over all 30 therefore changes semiconductor features. Use the policy file above for a comparison that holds those six outputs fixed across feature sets. [Absolute errors](evidence/metrics.csv) include bias, RMSE, MAE and MSE. [Segments](evidence/segments.csv) include market jumps, exclusions, sector, earnings status and five-session offsets. An omit row reports the remaining observations.
* The final and base rows cover the same four half-years from July 2024 through June 2026, after and before corrections. The historical rows cover 13 halves from January 2020 through June 2026 before corrections. The frozen one-session parameters are only available for later folds, so historical comparisons use the matched 1A search. Historical results cover 172,176 eligible forecast rows across the four targets. Some dates in 2021–22 lack observations. The first half of 2022 has only 14 eligible one-session dates and 10 five-session dates in the four-industry comparison.
* Gains equal 100 × (1 − model MSE / reference MSE) across paired stock-dates. For the rho scale, transform predictions back with tanh before scoring against observed correlation. The [scoring procedure](../../../scripts/extend_evidence.py) uses 2,000 matched moving-block resamples within each half, keeping all stocks on each date together. The lo and hi columns are pointwise 95% percentile limits for 10-session blocks. The lo20 and hi20 columns use 20-session blocks. A half no longer than the block is retained intact. The simultaneous bounds apply within the named comparison family only. All results reuse development data and the universe was chosen retrospectively.
* [Jump analysis](jump/attribution.csv) compares different models at the same stage, from uncorrected predictions through the final forecast. [Paired results](jump/paired.csv) compare each stage against the fully adjusted benchmark. The [step-by-step calculation](../../../scripts/extend_jump.py) checks final outputs against saved predictions and uses the prior [stress episodes](../adaptation/stress/README.md). These exploratory subsets do not enter training or select a forecast.
* [Independent verification](../../../scripts/extend_verify.py) rechecks calendars, labels, training cutoffs, evaluation rows, protected forecasts, control predictions, input and output hashes, and relative MSE from saved predictions. The [verification log](verification.json) records 375 file hashes, 1,740 principal and 108 supplementary comparisons.

## Reproduction

Use the project training environment and the original price, feature and forecast archives through experiment 1E. The calendar, price, corporate action and context fetches use local caches when available. A fresh calendar request uses the existing read-only Alpaca configuration. The minute archive is pinned. Other upstream data can change. Price and forecast extracts remain in the local outputs directory.

~~~powershell
$python = ".\.venv-training\Scripts\python.exe"
& $python -m scripts.extend_core_calendar
& $python -m scripts.extend_prices_fetch
& $python -m scripts.extend_prices_actions
& $python -m scripts.extend_prices
& $python -m scripts.extend_prices_verify
& $python -m scripts.extend_core --control
& $python -m scripts.extend_core --jobs 5
& $python -m scripts.extend_core_verify
& $python -m scripts.extend_context_fetch
& $python -m scripts.extend_context --controls
& $python -m scripts.extend_context
& $python -m scripts.extend_overlap
& $python -m scripts.extend_panel
& $python -m scripts.extend_fit control --workers 6
& $python -m scripts.extend_fit extended --workers 9
& $python -m scripts.extend_replay --controls
& $python -m scripts.extend_replay
& $python -m scripts.extend_evidence
& $python -m scripts.extend_checks
& $python -m scripts.extend_jump
& $python -m scripts.extend_summary
& $python -m scripts.extend_verify
& $python -m unittest discover -s tests -p "test_extend*.py"
~~~
