# Does recent or similar volatility history help calibration?

**The strongest evidence was for five-session ETF forecasts.** Weighting
earlier dates both by age and by proximity to current volatility reduced
Fisher-z MSE 1.125% versus uniform weights. The pointwise 95% interval was
[0.507%, 1.724%]. It won three of five halves, losing 0.783% in 2026 H1.
Keep the uniform reference for prospective comparison.

These results reuse previously examined observations through June 2026.
They evaluate changes in the residual correction to the [feature-transfer
models](../../PLAN.md). They do not measure a percentage change relative
to the active registry.

## Results

Percentage reduction in Fisher-z MSE versus the same forecast and joint
calendar controls with equal historical weights. Positive is better.

| Calibration history | One, ETF | One, peers | Five, ETF | Five, peers |
|---|---:|---:|---:|---:|
| 63-session half-life | 0.422 | 0.063 | 0.512 | −0.213 |
| 126-session half-life | 0.442 | 0.120 | 0.689 | 0.076 |
| 252-session half-life | 0.294 | 0.079 | 0.535 | 0.130 |
| Similar VIX | 0.013 | −0.058 | 0.290 | 0.293 |
| Similar realized volatility | 0.110 | 0.101 | 0.250 | 0.128 |
| Both volatility measures | 0.048 | −0.020 | 0.382 | 0.281 |
| Both plus 126-session decay | **0.484** | 0.121 | **1.125** | 0.259 |

- On five-session ETFs, the combined rule improved 0.439% [0.157%, 0.697%]
  against 126-session decay alone. Compared with a 20-session delay of both
  volatility inputs it gained 0.580% [0.080%, 1.078%]. The latter interval
  spans zero after adjusting for all four timing contrasts. Raw correlation
  MSE improved 1.142% [0.427%, 1.961%] versus uniform weights.
- Excluding 2025 H1 from scoring left 1.057% on five-session ETFs. Excluding
  any one sector left gains of 0.840% to 1.410%. The largest improvements
  came from Energy and Industrials. Loss rose slightly in Financials and
  Health Care. On 38 dates with lagged VIX at least 25 the gain was 0.702%,
  compared with 1.167% on the other 567 dates.
- On one-session ETFs, the combined rule gained 0.484% [0.212%, 0.732%]
  versus uniform weights and just 0.042% [−0.066%, 0.141%] versus the
  126-session decay. The evidence for a further benefit from volatility
  similarity is limited. On both peer targets the combined rule's interval
  versus uniform weights included zero.
- The [prior-only selection](selection.csv) picked the combined rule in
  all four later halves for five-session ETFs. It won two of four, reducing
  pooled error by 1.075% [0.398%, 1.728%]. Earlier choices are made among
  the seven live alternatives and the uniform reference on the basis of
  cumulative prior test SSE. No stale control participates in selection.

## Timing and estimation

The [runner](../../../../scripts/regime_adaptive.py) keeps the underlying
out-of-sample quantitative forecast and joint calibration columns unchanged.
These include the as-of earnings calendar, centered stock offsets, sector
intercepts, count of reporting peers and the target's post-earnings window.
It re-estimates their coefficients by weighted least squares. Only earlier
folds with all labels mature before the current half-year enter the fit.
The current date supplies only pre-open explanatory data. The fit uses all
30 stocks with the same weight on each historical forecast date.

Recency weights decay exponentially with age in official trading sessions.
Volatility inputs are prior VIX and median lagged realized volatility across
the 30 stocks. Log differences between each earlier date and the current
forecast date are divided by 0.25 for VIX and 0.35 for realized volatility.
For the selected measures, sum squared standardized differences to get D.
The proximity factor is 0.1 + 0.9 exp(−D/2), retaining some weight for
unusual conditions. The combined rule multiplies this by the 126-session
decay. Timing controls lag both training and current volatility by another
20 trading sessions. No within-fold outcome updates are allowed.

The [replay](audit.json) verifies equal-weight forecasts to within
6 × 10⁻¹⁵ Fisher z on all 73,800 test rows. [Training records](training.csv)
give the last eligible label and effective date counts. The
[paired results](scores.csv) use 2,000 draws of contiguous ten-date blocks
within each half, with 20-date sensitivity and approximate simultaneous
95% intervals within each target, scale and family. The simultaneous
interval for the combined rule on five-session ETFs is [0.346%, 1.905%].
[Bias and error metrics](metrics.csv) and [subset contrasts](subsets.csv)
include the other checks. Estimates condition on fitted forecasts and
do not account for all prior research choices.

From the repository root with the first-stage outputs present, run

```powershell
.\.venv-training\Scripts\python.exe -m scripts.regime_adaptive
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_regime_adaptive.py'
```
