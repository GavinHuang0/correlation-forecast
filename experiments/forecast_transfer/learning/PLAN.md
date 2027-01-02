# Experiment 1A — number of training stocks and length of history

Use the [existing 30 names](../../../config/price_universe.json), sector funds and five-name leave-one-out (LOO) peer baskets throughout. Retain the [industry study](../industry/README.md) and scorecard test periods, July 2024 through June 2026, four out-of-sample half-years. Score the same 501 one-session and 485 five-session forecast dates for both benchmarks. No 2027 data, trading or registry changes. This is retrospective development.

## Crossed learning curves

- Vary training width over 2, 3, 4, 5 and 6 labelled stocks per industry and refit length over 1, 2, 3, 5 calendar years and all eligible history. Windows end before the forecast half-year and include the preceding six months for validation. Earlier prices remain available to form lagged predictors and fixed labels. Exclude outcomes crossing train, validation or test boundaries.
- Use 25 transformed correlation features and ridge regression for a controlled comparison of the same estimator across all four targets. Compare a pooled model, five independent fits and a 75% pooled + 25% industry blend in Fisher z. Choose penalties on the earlier validation half using only the selected names. Refit on train plus validation. Use observed training means for missing inputs, training-only scaling and an unpenalized intercept.
- At each width sample 60 balanced configurations, covering every possible within-industry subset equally often. Randomly pair subsets across industries with a fixed seed. Count all six exactly once when all names enter. Average losses over assignments, not predictions. Hold all 30 names in evaluation. The main comparison scores only cases where the predicted stock's own history was included, with equal weight per stock-date. This isolates the value of additional peers. Also score all names and names omitted from fitting separately. The latter remain part of the peer universe and underlying inputs. They are unseen as training labels only.
- Inspect width 2→6 and 5→6, and the full-width window comparisons on matched dates. Measure Fisher-z MSE, raw correlation MSE, sector and half stability, jump and non-jump periods, 2025 H1 sensitivity and nonoverlapping offsets. Use paired calendar blocks. Do not infer improvement beyond six from a fitted extrapolation.

## Current model families

Repeat the history experiment at full width with the one-session Elastic Net/XGBoost blend and five-session Lasso, including pooling, industry-specific fits and the same 25% blend. Compare the base fits and the recalibrated models with earlier error corrections. Reuse the existing protected earnings forecasts across final variants. Keep prior-only calibration history fixed in length so this comparison varies the underlying training windows. Compare to both the matched all-history refit and the prior research benchmarks. Short-window results can reflect changes in historical feature availability. They do not establish what a pre-2016 archive would do.

## Separate feasibility assessment

Check whether free intraday data could extend the archive to 2005. Distinguish vendor history from zero-cost entitlements, actual availability for project instruments and compatibility with current price construction.
