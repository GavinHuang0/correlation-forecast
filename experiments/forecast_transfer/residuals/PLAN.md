# Residual error study

The starting forecasts are the [protected ETF candidates](../protected/README.md) and the uniformly calibrated direct peer forecasts. Keep the complete reference on all extended earnings windows for every experiment. Use the fixed 30 stocks and five sectors through 2026 H1. No registry, trading or reserved test changes.

## Questions

Compare Fisher-z RMSE, signed forecast minus realization, absolute error and total squared loss by stock, sector, lagged VIX, own and relative volatility, previous market direction, co-movement, dispersion and forecast level. Check raw correlation too. Quantify common error, concentration by date and persistence at non-overlapping lags. High error by itself does not mean that a constant bias adjustment will help. Report the fraction of squared error attributable to a constant retrospective mean and directly test past-only corrections.

## Comparisons

The first baseline check already identifies semiconductor names, stock offsets and five-session volatility sensitivity. Use pooled specifications with the same settings across stocks, sectors and targets. Do not hand-pick issuers or tune different thresholds on their later losses.

- **Levels.** Shrink an intercept, sector and stock deviations toward zero. Compare against pooled and sector-only versions. Test calibration by predicted level and by shared versus local forecast changes. Compare paired ETF and peer information at the same origin.
- **Risk.** On prior half-years only, regress forecast errors with ridge shrinkage on market stress and relative stock volatility. Separate market-wide signals from company-specific ones. Test interactions with predicted correlation and compare with stale inputs.
- **Before the open.** Test common breadth and stock-specific shocks scaled to past volatility. Include a 20-session lag control.
- **Updates.** Use market, sector and stock deviations in exponentially weighted errors of matured forecasts only. Include faster and delayed rules. After seeing negative local autocorrelation at the first non-overlapping lag, add an exploratory local reversal and a version with market persistence. Check against delayed signals.
- Evaluate a small fixed blend of independent signals only if supported by the component evidence. Any follow-up after inspecting results is exploratory.

Use 2024 H1 for initial estimation, then score the four halves from 2024 H2 through 2026 H1 on identical rows for all methods, including protected rows. Also give full-period estimates with any warm-up and a secondary score restricted to unprotected rows. Half-year updates fit earlier mature labels. Daily updates require end date strictly before origin. Use 2,000 paired moving-block draws within halves, grouping all stocks on a date, with 10- and 20-date lengths. Report pointwise and within-target simultaneous intervals, sector and half exclusions, and all five non-overlapping date rotations. Reuse of the research archive and follow-up choices limit inference.
