# Experiment 1B.1 — ten training stocks per industry

## Primary question

Does adding four labelled companies per industry improve our forecasts on the existing 30, after the standard earnings and error adjustments? Use the [1A all-history comparison](../learning/README.md) as the matching control. The primary contrast is ten versus six stocks for the 75% pooled / 25% industry blend. Also test the fully pooled and independent models, before and after corrections. Compare each final model with the earlier [independently tuned industry blend](../industry/README.md).

## Companies and prices

Freeze the [configuration](../../../config/price_expansion.json) before scoring. Add four established US-listed names per industry, chosen for coverage of related businesses and likely availability across the existing price period. This is a fixed retrospective selection of survivors. It does not test a historical index membership rule.

| Industry | First two additions (8a) | Second two additions (8b) |
|---|---|---|
| Semiconductors | TXN, AMAT | ADI, LRCX |
| Financials | USB, SCHW | PNC, BK |
| Energy | OXY, VLO | PSX, HAL |
| Health Care | LLY, UNH | BMY, MDT |
| Industrials | HON, CSX | FDX, GD |

Use Alpaca SIP 15-minute bars with all adjustments from January 2016 through June 2026. Regular hours use the existing exchange calendar and the same complete-grid requirements. From November 2022, also use the original premarket and aftermarket windows. The original price and feature archives are read-only. No additional news or earnings event data is required. Keep 2027 sealed and trading paused.

## Design

- Use the original 30 for scoring, calibration history, sector context, market state and earnings protection. Hold their features, sector funds, five-name equal-weight leave-one-out (LOO) peer baskets and evaluation dates fixed. For each new company, construct five peers from the original six. In addition order leave out original names 1, 2, 4, 5 respectively (one-based). No additions appear as peers for any existing stock.
- Use all eligible expanding history with a 500-session warm-up. Form features on the trading calendar before applying the original sector-date eligibility filter for each target. Apply original maturity, label and persistence checks to every new row. No earlier window may use a label crossing the next boundary. Missing historical observations stay missing. Log realized sample size at each nominal width.
- Compare six, two complementary groups of eight, and ten names per industry. Each eight-stock design is fitted separately and scored on the same rows. The headline eight-stock loss is the mean of the two losses. Compare the two groups to detect dependence on composition.
- Use the [same model families](../learning/native/README.md), features, validation and refitting procedures as 1A. One session uses 59 features with Elastic Net and shallow XGBoost. Five sessions use 25 with Lasso. Select hyperparameters on a preceding validation half-year at the same width as training. Refit on eligible training plus validation. Check all ten stocks again with the original six-stock tuning choices held fixed to separate the effect of changing settings from changing the sample.
- Calibrate each candidate on its own earlier errors for the original 30 only. Freeze the original earnings-protected outputs. Use July 2022 onward for out-of-sample calibration inputs and July 2024 through June 2026 for four evaluation halves. Benchmark all four forecasts on exactly the 1A keys, outcomes and earnings flags. These are retrospective development dates.

## Evaluation

Report percent reduction in Fisher-z MSE, plus raw correlation MSE, error by industry and stock, market jumps, earnings, ordinary days and sensitivity to removing 2025 H1 and April 7. For the five-session horizon also check all five non-overlapping offsets. Use paired resampling of ten-date blocks within each half-year, keeping all stocks together, with twenty-date sensitivity and joint intervals over widths eight and ten. Inference reflects test-date variation conditional on these names and fits.

A change in research reference needs repeatable gains after all corrections, with support on the raw scale and across periods. Gains only for independent fits against their own weaker baseline do not by themselves justify switching. Do not change registered models or the evaluation universe.

## Additional diagnostic after price inspection

Six companies showed large opening reversals on January 24, 2023. Compare the [1A ridge estimator](../../../scripts/learning_grid.py) over 60 balanced eight-name configurations as well as six and ten. Repeat after dropping training and validation labels intersecting January 24–31, 2023. This exploratory check leaves the main model fits and evaluation rows unchanged.
