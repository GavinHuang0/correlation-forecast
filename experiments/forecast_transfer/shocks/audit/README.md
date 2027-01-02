# Independent check of experiments 2A–2C

The [verification script](../../../../scripts/shock_audit.py) uses the archived bars and the saved forecasts directly. It does not import the fitting or scoring code. Run `python -m scripts.shock_audit` in the training environment from the project root, after the [experiment](../README.md) has completed. The [verification record](verification.json) includes counts, discrepancies and file digests.

## Information available before forecasting

For each of the 501 evaluation mornings, the script reconstructs the gap relative to the preceding regular close. It converts UTC timestamps to New York time and includes 15-minute intervals starting from 04:00 through 08:30. It checks both the last available bar and the stricter requirement of a print in the interval ending at 08:45. It recomputes the 21-session volatility denominator through the previous close, using the actual exchange calendar including early closes. Missing stock and fund marks must remain missing.

This 15-minute margin before 09:00 applies to the **new signals**. The one-session reference models and 59-input alternatives retain existing premarket context through the bar ending at 09:00. One-session LOO already has a stock-specific gap correction. Five-session forecasts already include a market correction through 08:30. The adjusted historical archive has no record of exact real-time receipt or later corrections.

For both horizons, the audit recomputes all displayed warning ranks and alerts from the preceding 63 eligible scores. The rank receives half credit for ties. Alerts require a score strictly above the historical 90th percentile. Original warning probabilities, Brier scores, ranking AUC, hits and false alarms are cross-checked separately. Calibration and model logs must end training before the relevant test date. These are timing and arithmetic checks on saved forecasts and records. The audit does not retrain the models.

## Outcomes and comparisons

* Independent regular-session log returns use the opening price for each day's first interval and the preceding close for each later interval. The five peers are equally weighted in simple returns, transformed back to a log return before computing the target. Recomputing 59,160 stock forecasts' observed targets gave a maximum absolute correlation difference below 3.3 × 10⁻¹³. Realized mean pairwise correlation across all 435 stock pairs matched within 1.3 × 10⁻¹⁴. The audit found 40 one-session and 23 five-session jump origins.
* All candidate forecasts retain the original keys, target values and 8,744 earnings-protected forecasts. The 2A stock and sector corrections must center within the unprotected comparison groups. Every 2C semiconductor output must equal the original reference. Blend weights and predictions are reconstructed independently, including constant, rank-dependent and combined correction variants.
* The audit recomputes pooled and individual half-year MSE reductions in both Fisher-z and raw correlation space from the saved prediction rows for all reported comparison cohorts. It does not independently regenerate bootstrap draws, interval estimates or every exploratory subgroup.
* The supplementary checks verify the constant and delayed allocations, the prior 42-prediction comparison and combined policies in which all 30 stocks receive 2A while only 24 switch histories. The audit covered 1,772 paired rows across the three stock forecast tables.
