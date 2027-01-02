# Incremental industry calibration

Start from the [scorecard](../../scorecard/README.md) candidates, using the same earnings protection. Train additions on earlier unprotected forecast errors, one fit per calendar half. Use 2024 H2 for the first fit and evaluate 2025 H1 through 2026 H1. The base models are fixed and remain pooled.

Estimate a linear correction to forecast Fisher z, with an intercept and nine predictors. Include the current forecast relative to each company's earlier average, prior 5- and 21-session pair correlations, previous log VIX and its change, previous signed and absolute market return, and signed and absolute SPY overnight return through 08:30 New York time. Use only the training sample for stock centers and industry standardization. Apply the same preprocessing to all models.

- The pooled correction uses one shared coefficient vector.
- The separate correction allows an independent vector for each industry.
- The partially pooled correction adds a penalty on each industry's departure from the common vector, twice the ordinary ridge penalty.

Use the mean squared training error plus the squared coefficient norm, including intercept, with industry contributions proportional to the number of eligible rows. No tuning. Compare each correction against the unchanged scorecard and each other using pooled Fisher-z MSE, then raw correlation MSE. Keep earnings-protected rows unchanged and include them in all-date scores. Check the three halves, five industries, jump and non-jump starts and staggered five-session windows. This exploratory comparison asks whether a targeted calibration of the existing model is useful. The separate base-model study tests whether to split the underlying training.
