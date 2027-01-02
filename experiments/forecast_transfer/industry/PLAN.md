# How much should the five industries share?

Cover one- and five-session ETF and leave-one-out (LOO) correlations for the existing 30 stocks. Use the 09:00 New York information set and only completed earlier target windows in each fit. Keep the [scorecard](../scorecard/README.md) models as references. Training is retrospective on the existing archive ending June 30, 2026. Leave 2027, trading and the model registry alone.

## Comparisons

1. Retain the current model family and inputs. One session uses the short-history Elastic Net and XGBoost blend. Five sessions use the 25-input Lasso. Compare a shared fit, partial pooling by shrinking each industry's forecast 75% toward the pooled fit, and five separately fitted industry models. Train the local fits on the same six stocks per industry. Choose blend weights or Lasso penalties on the earlier validation half. Check a 50% local share and common tuning separately. Evaluate the pure fits before earnings calibration as well as the full forecasts. Fixed shared tree and Elastic Net settings allow us to isolate the effect of using fewer training stocks.
2. Fit a second family using the same 25 Fisher-transformed correlation inputs across all four targets. Compare global ridge, a common vector with regularized industry-specific coefficients, and independent local ridge. This checks whether the results hold under coefficient sharing rather than forecast averaging.
3. For the latest complete models also test pooled, partially pooled and separate incremental regressions on their errors. This smaller check starts scoring in January 2025 to allow a half-year of prior residuals.
4. For the primary model family, test a prior-only choice of industry weight based on completed earlier half-years. Compare a common choice with sector-level choices. Make no changes based on future segment scores.

## Evaluation

Use the original expanding time folds, with held-out predictions starting in 2022 H2 for calibration history. Score July 2024 to June 2026 on the scorecard's exact 501 one-session and 485 five-session origins. Hold the earnings protection mask and the protected pooled forecasts fixed across final candidates. Re-estimate the same later calibration, residual and pre-open rules using each candidate's own earlier errors. These shared later stages are deliberate. The raw fits measure how much the base models can learn independently.

Evaluate pooled Fisher-z MSE and raw correlation MSE on identical rows. Report gains versus the corresponding pooled fit and versus the scorecard candidate. Check individual sectors, each half, unprotected dates, jump vs non-jump, excluding 2025 H1, excluding April 7 windows, and five nonoverlapping schedules. Use 2,000 paired 10- and 20-date block draws within half-years with all stocks on a date kept together. Report simultaneous uncertainty for the primary local-vs-pooled comparisons. Treat subgroup and follow-up results as exploratory. A change should be stable across time and sectors and should improve on the current candidate, with the extra complexity justified by the size of the gain.
