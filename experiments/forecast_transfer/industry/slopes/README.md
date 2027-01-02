# Industry-specific corrections to the current forecasts

**Keep the [scorecard candidates](../../scorecard/README.md) unchanged in this check.** An extra industry-specific error model failed to improve consistently on the existing stack. Sharing some coefficients beat fully independent corrections on all four targets in aggregate. For peer forecasts, the pooled correction lost the least.

This supplementary test changes only the final correction. The earlier pooled forecasting model, earnings calibration, error adjustments and five-session pre-open adjustment are held fixed. The [plan](PLAN.md) uses July–December 2024 to initialize the fits and evaluates the three following half-years through June 2026. Direct base-model comparisons can use longer histories, so their gains should be evaluated separately.

## Results over 44,040 stock forecasts

Each entry is the percent reduction in pooled Fisher-z MSE over the unchanged current forecast. Positive numbers mean less error. The last row uses the same forecasts and evaluates raw correlation MSE instead.

| Correction | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Shared coefficients | −0.44 | −0.92 | +0.01 | −0.55 |
| Partially pooled | −0.26 | −1.37 | +0.18 | −1.36 |
| Separate | −0.30 | −1.98 | −0.20 | −2.33 |
| Partially pooled, raw correlation | −0.13 | +0.08 | −1.14 | −1.33 |

The partial correction's five-session ETF gain had a paired 95% interval of −0.95% to +1.08%. Three of five staggered start schedules improved. Excluding 2025 H1 from scoring changed the gain to a loss of 0.46%. On five-session LOO, separate corrections raised error 2.33% versus the candidate and 1.77% versus a shared correction. The latter loss had a paired interval of 0.50% to 3.25%.

### Industry results for partial pooling

| Industry | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Energy | +0.28 | −0.15 | +0.57 | −0.44 |
| Financials | +0.21 | −4.76 | +1.15 | −6.81 |
| Health Care | −1.72 | −2.19 | −3.72 | −3.45 |
| Industrials | −0.32 | −0.01 | +1.13 | +0.48 |
| Semiconductors | +0.07 | +0.12 | +0.92 | +1.92 |

The 2025 H1 stress period accounts for much of the poor one-session performance. Omitting that half left +0.56% and +0.55% on the two one-session targets. On [jump dates](../../jumps/README.md), partial pooling raised one-session errors by 7.38% and 10.03% and reduced five-session errors by 3.36% and 1.28%. For five sessions, the losses on non-jump windows were 0.40% and 1.87%. These subgroup results reuse the same three test periods.

## Design and checks

We fit a correction to realized minus forecast Fisher z using only earlier completed, unprotected outcomes. The inputs were the stock forecast relative to its earlier mean, the stock's 5- and 21-session correlations with its benchmark on the Fisher scale, prior log VIX and VIX change, prior signed and absolute market returns, and signed and absolute overnight SPY returns through 08:30 New York time. Each industry used its training means and standard deviations for all three approaches, with features clipped at four standard deviations. Pooled coefficients thus operate on standardized features.

For each industry, add the squared coefficient norm to mean squared training error, including the intercept in this penalty. Weight industry losses by the number of eligible training rows. Separate fits minimize these losses independently. The partial fit also adds twice the squared distance from the row-weighted common coefficient vector to each industry's objective. The pooled fit forces all coefficient vectors equal. These penalties were fixed before scoring.

Each stock's existing earnings protection was retained exactly, affecting 6,612 rows across the four targets. All other scores include those rows. Forecasts span 373 one-session dates and 361 five-session dates for every stock. We used 2,000 paired ten-date block bootstrap samples within halves and also checked twenty-date blocks. Simultaneous bands cover six comparisons within each target, scale and sample. They condition on the earlier research selections and fitted forecasts.

- [Paired comparisons](scores.csv) and [absolute errors](metrics.csv) cover all dates and each industry.
- [Subgroups](subsets.csv) include earnings, jumps, staggered schedules and omitted periods or sectors.
- [Training ledger](training.csv), [coefficients](coefficients.csv) and [input and prediction hashes](audit.json) support reproduction.

Run from the repository root with the previously generated forecasts.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.industry_slopes
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_industry_slopes.py'
```
