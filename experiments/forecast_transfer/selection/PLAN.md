# Quantitative selection plan, 4A–4D

Use the already studied July 2024 through June 2026 validation rows for the 30 original stocks. No trading or registration changes. Leave the reserved 2027 evaluation out. Set these rules before scoring the new combinations. The earlier development results informed the candidate set. This is a benchmark for paired news experiments, with no claim of independent confirmation.

## 4A. Compare finished predictions

Match the same stock, industry, date, half, target, label end, actuals and earnings masks. Reproduce [the 2C shortlist](../scorecard/through_2c.md) and include the hard risk, smooth 63-session, daily 252-session and guarded extended-history controls. Compare against the registered quantitative forecasts, the pre-1D tuned 75/25 forecast and the 2C choices (combined at one session, prior_only at five). No optional news, future calendar readings or realized jump flags are predictors. Retain the earlier semiconductor history convention and earnings guard.

## 4B. Test complementary signals

* Combine 1D hard risk with 63- or 252-session calibration, smooth risk with a 252-session update, and joint risk/recency with split updates with 2A. Transfer the existing overnight shift and separately estimate it from earlier errors of each base. Test the reduced SPY path with the 252-session hard risk base.
* Apply the reduced overnight path in place of the full path in 2C's lag-based and fixed quarter blends. Average the lag and quarter forecasts. Compare equal mixtures of the current and risk forecasts, a common three-way forecast, and a four-way mixture. Use fixed shares in Fisher z. Test whether each mix improves over its constituents.
* As diagnostics compare a prior-half winner rule and a regularized convex ensemble on the same four inputs. Initialize from the 2C choice and update at half-year boundaries using only completed earlier outcomes. Include later-only scores. Adaptive methods are diagnostics because there are only three updates here.
* Test the full-coverage PPI-only adjustment and the announcement calendar with prices, separately and together. Apply the same changes to a diversified forecast to check transfer. The combined rule adds the incremental PPI effect to the controls once. These report-date tests remain challengers because they were identified by searching the same limited announcement history and depend on archival availability.

## 4C. Stress and evidence

Primary score is percentage reduction in pooled Fisher-z MSE. Check raw correlation, bias, half-years, sector, stock, earnings, high volatility, stressed markets, sudden increases, overlapping starts and omitted periods. Resample entire dates in matched 10- and 20-session blocks within half-years. Use 2,000 replicates, report 95% pointwise intervals and simultaneous bands within target. These are conditional on saved forecasts. Use realized jumps only for evaluation. Count a jump when the mean pair correlation rises by at least 0.15 relative to the previous five sessions.

## 4D. Freeze rule

Default to the existing 2C choice. A fixed, reproducible challenger can replace it as the primary research comparison if it meets all of the following conditions.

1. It reduces Fisher-z MSE by at least 0.05% versus 2C and reduces raw correlation MSE. The 0.05% cutoff is a practical margin chosen for this study to avoid changing models over very small differences.
2. It beats 2C in at least three of four halves, at least three of five industries, and at least three of five staggered offsets where applicable. It also beats 2C with 2025 H1 omitted.
3. Neither jump nor non-jump MSE rises versus 2C. Protected earnings rows stay identical.
4. Its pointwise 95% lower bounds against the pre-1D tuned comparison are positive for both block lengths. Report intervals versus 2C separately. Inspect family-adjusted evidence and concentrated gains. A frozen choice is an operational research reference even when estimates overlap.

Among qualifying alternatives use the largest pooled Fisher-z improvement over 2C with model name as deterministic tie-break. Keep every stronger point estimate failing a condition visible. Require row and timing checks to pass before freezing. Save the exact expected join keys, outcome-free predictions, specifications, input digests and a verification routine under a versioned research path. Do not change the production registry.
