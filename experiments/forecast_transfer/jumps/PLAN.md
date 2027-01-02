# Anticipating broad correlation jumps

## Questions and endpoints

Can a forecast before 09:00 New York time anticipate a sudden rise in realized co-movement? Can an incremental common adjustment improve the current 30-stock ETF and peer forecasts while keeping all earnings protection in place? Keep trading paused, the registry unchanged and the forward test sealed. Work within the existing archive ending June 30, 2026.

For each horizon, form the 435 distinct pairs among the 30 stocks from aligned regular-session 15-minute log return cross-products. The main event is a rise of at least 0.15 in mean raw pairwise correlation over the next one or five sessions compared with the last five completed sessions. Include the forecast session in the future window. Check thresholds 0.10 and 0.20 and cross-sector-only pairs. Keep a continuous forecast of the future mean too. The universe is fixed, so this measures our stocks, not the entire US market.

## Time splits

Use the available history from November 2022 through December 2023 for initial training, allowing 20 sessions for delayed controls. Refit each half-year through 2026 H1 with prior complete outcomes. Omit five-session starts whose labels cross a half-year boundary. Use the first half of 2024 to initialize secondary corrections to existing stock forecasts and evaluate those corrections from July 2024. Test one date at a time as one market observation. Do not multiply the sample size by the number of pairs.

## Information and comparisons

- Compare against earlier unconditional frequency and a price-only model with prior correlation, changes, VIX, prior market moves and volatility. Compare the same model plus recorded macro announcements, coverage controls, news text, pre-open price responses, and their combination. Check incremental contributions versus price and coverage, and compare against 20-session-delayed signals.
- Primary test of content adds macro, trade and risk news plus announcement flags and release-response interactions to coverage and price inputs. Use first 15-minute price responses through 08:45 and only news published before that early cutoff. Separately inspect later news through the cutoff, existing language model features and calendars that would require advance knowledge of release schedules. No revised economic values, predictions about actual macro surprises or future release results.
- Use fixed regularized models with training-only preprocessing. Primary jump metric is out-of-sample Brier score. Report relative error reductions, discrimination, alert precision, capture, false alarms and lead time, plus continuous correlation MSE. Use a fixed 20% predicted probability threshold for alarms and a matched highest-decile ranking for retrospective comparison. Do not select a cutoff to maximize realized test results.
- For the existing forecasts, use the protected one-session ETF and the combined correction with repeated company bias on the other three targets. Keep the preceding study's four original baselines as a secondary check. Estimate common shifts from earlier average unprotected residuals only. Score all rows by Fisher-z MSE and raw correlation MSE, including separate results for jumps and non-jumps. No change to the protected forecasts.

## Robustness

Use paired 10- and 20-session date-block resampling within test halves and grouped comparisons with simultaneous intervals. Check five staggered non-overlapping starts, per-half results, the post-2024 H1 coverage period, excluding windows over April 7, 2025, and excluding 2025 H1. Inspect whether warnings precede the jump or merely persist across overlapping forecasts. The study reuses historical data and is exploratory.
