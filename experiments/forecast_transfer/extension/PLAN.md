# 1F.2 — continuous training-price extension

Start prices in January 2013, for the original 30 stocks and their five funds. Require the existing 500-session warm-up, exchange calendar and target completeness rules. Expect first usable labels around December 2014. Join eligible older rows before the 2017-12-28 start of the original panel. Keep every original row untouched. Never fill missing bars, borrow another fund or change a five-peer basket. Use only eligible data before each historical cutoff. This is a retrospective exercise on a survivor universe. Trading remains paused, the registry and 2027 evaluation remain untouched.

## Main test

Compare the current models against adding older observations in Financials, Industrials, Health Care and Energy. Keep semiconductor forecasts exactly as in the reference for the primary policy, including calibration. Score these 24 stocks separately and also report all 30. Diagnose indirect effects on semiconductor forecasts via the pooled model separately. If any earlier semiconductor dates meet the original SOXX rules, additionally fit them, measuring the incremental effect of those records. Report actual per-industry stock-days, missingness and price overlap.

Use the original one-session 59-input Elastic Net / XGBoost model with incumbent fold-specific settings, refitting preprocessing and models. Use the five-session 25-input Lasso with penalties reselected on earlier validation examples. Also run 59-input Lasso on both five-session targets with identical inputs for the extended and shorter archives, and the matched one-session 1A search. Separate changes in features and historical coverage. Where possible include a one-year extension and the full additional history to assess sensitivity to length.

## Evaluation

Preserve full prior-error calibration, corrections, premarket information and protected earnings predictions. Compare on the same July 2024–June 2026 halves as 1D. Also evaluate matched base models before calibration over 2020–2026 as in 1E, including market stress. Compare Fisher-z MSE and raw correlation MSE. Use 2,000 matched block resamples of dates, averaging all eligible observations and preserving the time and stock dependence. Examine sectors, jump dates, ordinary dates, omission of 2025 H1 and five-session offsets. Report instability and avoid selecting a model from the same outcomes used to measure the effect.
