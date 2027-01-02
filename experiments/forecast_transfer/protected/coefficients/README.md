# Holding earnings coefficients fixed

**Freezing the coefficients alone left the announcement forecasts vulnerable.** The fitted stock, sector and common levels can still move a forecast on an earnings date. For five-session forecasts, freezing the post-announcement term also sacrificed gains.

## Matched comparison

The [implementation](../../../../scripts/protected_coefficients.py) fits the original joint calibration by ordinary least squares using all mature earlier folds from November 30, 2022 onward. At each half-year boundary it locks the three calendar coefficients, reporting-peer count and post-notice coefficient. It then subtracts their fitted contribution on the same training rows and estimates stock and sector offsets and the intercept by weighted least squares. No current half-year outcomes enter either fit.

The table shows percentage reductions in Fisher-z mean squared error versus uniform joint calibration, January 2024 through June 2026. The first value uses unrestricted weighting and the second holds the five earnings-related coefficients fixed. Negative values mean higher error. Event flags come from the forecast-time calendar. Remaining rows split into post-notice starts and all other starts, which can include reporting peers. Post covers one or two sessions after a notice for one-session forecasts and the first subsequent start for five-session forecasts.

| Target and rule | Event | Post only | Other | All |
|---|---:|---:|---:|---:|
| One-session ETF, 126-session half-life | −2.94 → −0.74 | 0.67 → 0.35 | 0.51 → 0.52 | 0.44 → 0.49 |
| One-session peers, 126-session half-life | −1.38 → −0.67 | 0.64 → 0.33 | 0.14 → 0.17 | 0.12 → 0.15 |
| Five-session ETF, 252-session half-life | 0.06 → −0.18 | 4.15 → 0.30 | 0.53 → 0.52 | 0.53 → 0.45 |
| Five-session ETF, 126 plus volatility similarity | 0.11 → −0.63 | 5.96 → 0.75 | 1.16 → 1.10 | 1.13 → 0.93 |
| Five-session peers, 126 plus volatility similarity | −0.82 → −1.32 | 2.90 → 0.15 | 0.34 → 0.20 | 0.26 → 0.04 |

## Which terms moved the forecasts?

The [decomposition](decomposition.csv) assigns each term its change in forecast multiplied by the sum of the two signed errors, measured as unrestricted minus frozen. Summing these contributions gives the exact difference in squared errors. Positive values favor freezing. Contributions describe the fitted comparison and do not establish causality. Divide sums by the uniform sum of squared errors for the same rows and multiply by 100 to get percentage points of gain.

- One-session ETF, 126-session half-life. On 360 event rows, freezing recovered 2.20 percentage points, including 1.97 from the observed-or-announced term. Both variants increased event error in all five halves. In the first half the adaptive coefficient was −0.105 versus −0.134 under uniform weighting. It reduced the downward earnings correction at a time when this hurt forecasts.
- Five-session ETF, 126-session decay and volatility similarity. On 297 post-notice starts, the post coefficient contributed 5.63 percentage points in favor of adaptation. Across the five halves the [uniform post coefficient](coefficients.csv) moved from +0.021 to −0.039. The adaptive coefficient averaged −0.0138 by the second half of 2024 when the uniform estimate was still +0.0048. On 1,659 event rows the reporting-peer coefficient contributed 1.00 percentage point in favor of adaptation.

## Audit and reproduction

The [fold checks](training.csv) cover all 73,800 forecast rows and the 126-session, 252-session and combined rules. The uniform replay differed from the archive by at most 8.44 × 10⁻¹⁵ Fisher z. Each unrestricted weighted replay matched exactly and locked coefficients had zero drift. [Hashes](audit.json) identify the local inputs and predictions. With the [previous adaptive outputs](../../regimes/adaptive/README.md) available, run from the repository root.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.protected_coefficients
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_protected_coefficients.py'
```
