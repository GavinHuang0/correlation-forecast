# Follow-ups after inspecting the first runs

The market-risk regression combined with within-company forecast levels looked promising at five sessions. Fixed company offsets disappointed and large premarket gaps appeared important at one session. The following comparisons use the same evaluation observations, so they are exploratory.

- Refit a compact five-predictor model on each target. Use the forecast relative to its earlier company mean, prior log VIX and VIX change, and the signed and absolute prior average regular-session stock return. Compare with a model using market variables alone. Use the same training-only standardization, clipping and ridge strength as the other half-year slope models. Check the effect of excluding the April 7, 2025 shock from both estimation and scoring.
- For five sessions test a fixed combination using 75% of the compact correction plus 75% of the latest non-overlapping reversal correction. This attenuates the contribution of two potentially overlapping signals. No weight search.
- At one session, combine the original 63-session hierarchical update with a separately estimated gap correction on unusually large company-specific pre-open moves. Include the gap arms separately at both horizons, with a same-sector wrong-company control. Do not use hindsight error magnitudes to select which companies to adjust.
- Separately test estimators of mean raw correlation on the new baselines. Use only prior training residuals for the back-transform correction and leave the Fisher forecasts unchanged. Report both objectives separately.

Broad robustness checks include removing April 7 from scoring, dropping 2025 H1, omitting each sector and scoring five non-overlapping start schedules. The post hoc April exclusion is a diagnostic only.

## Repeated company bias

After the first combined results, some company biases remained high and Qualcomm worsened at five sessions. Use the same rule on every name. At each half-year boundary take the last two blocks of 55 mature forecast origins with no overlapping outcomes between blocks. This leaves space for a four-day purge even in the shortest half. Estimate the company's signed mean error relative to its sector on unprotected historical rows. If both blocks have the same sign, remove half of the smaller magnitude. Require at least 30 eligible comparisons per stock in each block. Test on the original and combined forecasts with errors measured from their respective histories. This is a follow-up on the same sample. Never select a company or a block based on the subsequent results.
