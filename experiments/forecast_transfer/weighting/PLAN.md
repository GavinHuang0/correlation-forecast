# Experiments 1B.2, 1B.3 and 1C

## Fixed design

The [1B.1 data and definitions](../expansion/README.md) remain frozen. Test the original 30 companies on the four 2024 H2 to 2026 H1 halves. Assert identical labels, dates and previously protected earnings forecasts. The training-only names never enter evaluation, calendar calibration, peer baskets of the 30, market state or sector context. Use the same pre-2027 archive and chronological training windows. This is historical model development. No trading or registry changes.

## 1B.2 — fraction of one original observation

Keep the original rows at unit weight. Use 0, 0.25, 0.50, 0.75 and 1 per additional row, removing zero-weight rows. Weight preprocessing and the fit itself. Fit the same one-session Elastic Net and XGBoost blend and five-session Lasso with validation and a refit including the validation period. For a specified weight, apply it to fitting, validation of model settings and refitting to reproduce both endpoints of 1B.1. Additionally apply the original six-name settings unchanged at each fraction as a diagnostic.

Keep pooled, separate and 75% pooled / 25% industry models. The primary comparison uses the latter after the standard earlier-error corrections. Compare all fractions against zero. Also allow the preceding validation half to select one weight per target and model using losses on only the original 30 stocks. Selection is before calibration. It shares validation observations with hyperparameter tuning, so assess the selection rule on later test dates only. Avoid selecting the best historical result as a deployment rule.

## 1B.3 — similarity to original stocks

If the additional names differ in apparent usefulness across weights, industries or forecasts, test two predetermined similarity rules. Select the closest two per industry or weight the four by decreasing rank. Compute similarity using aligned, matured training dates before the validation period. Both approaches allocate two original stocks' worth of weight per industry when coverage is complete. Compare against uniform 0.50, zero, and the 1B.1 two-group eight-stock mean loss. Freeze the rule through validation and refitting.

## 1C — joint breadth and history

Test whether the benefit of additional stocks depends on training history. Use the available 6, 8 and 10 stocks per sector with fixed evaluation observations. Cross 1, 2, 3, 5 and all available calendar years in a controlled ridge comparison. Repeat at least 2, 5 and all with the current model families and corrections. Each window includes the preceding six-month validation set and retains the usual feature warm-up and prior calibration record. Check for suitable data before extending beyond eligible coverage. No proxy prices for periods before listing, no interpolated intraday returns and no extrapolation of actual results to unavailable years or companies.

## Comparisons

Report percent reductions in Fisher-z MSE, raw correlation checks and consistency by test half, industry, jumps, ordinary dates and exclusions. Use paired resampling of consecutive ten-date blocks within each half, preserving all stocks together. Check twenty-date blocks and simultaneous comparisons within each family. Keep the research benchmark unless gains survive uncertainty, period dependence, raw-scale checks and comparison with earlier tuned forecasts.
