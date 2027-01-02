# Historical adaptation and stress tests

Use the original 30 companies and fixed five-peer and ETF targets. Do not change trading, registered models, or open the reserved 2027 data. Assess all four tasks with no information beyond the forecast cutoff. Restrict the complete calibrated comparison to July 2024 through June 2026 and use earlier test periods only for historical analysis and calibration. These are retrospective comparisons on a survivor cohort.

## 1D

1. Train the 75% pooled and 25% industry model with the 1A settings search. Compare expanding, 3-year and 5-year rolling windows, 126/252/504/1008-session half-lives, a 25% floor on the one-year decay and an equal blend of expanding and 3-year forecasts. Recompute weights at refit. Use equal validation losses before refitting. Compare both with the matched 1A control and with the earlier, more extensively tuned benchmark.
2. Revisit the calibration of the forecast errors. Test 21/63/126/252/504-session memory, shrinkage, separate stock, sector and common adjustments, and faster adaptation after large matured errors. Compare with the existing target-specific calibration. Cross a limited set of calibration changes with age and state weighting. Retain every protected earnings forecast.
3. Use only lagged market and stock variables to weight the training rows, compare hard and smooth gates between risk states, combine with age weighting, and explicitly keep older high-volatility observations. These are fixed recipes to avoid selecting regime boundaries on test outcomes.

## 1E and 1F

Study earlier half-years starting in 2020 with consistently available inputs. Separate pre-calibration comparisons from the complete model and flag missing dates and shorter histories. Assess earlier stress exposure where data allow. Check alternative older sources in parallel. Require enough matching prices, identifiers and timing for an interpretable extension before using any in a separate diagnostic. Avoid extrapolating from a subset of sectors to the complete universe.

## Selection

Primary score is relative Fisher-z MSE reduction. Use raw correlation, bias, time blocks, stocks, sectors, market jumps, sensitivity to omitting 2025 H1 and non-overlapping five-session starts to challenge gains. Check pointwise and family-wise paired intervals. A retrospective winner alone does not justify changing the reference.
