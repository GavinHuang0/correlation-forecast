# A separate mean forecast for raw correlation

**Test a second output for one-session raw squared error.** A curvature adjustment lowered mean squared error for the ETF and peer targets while increasing mean absolute error on both. Five-session results were uncertain. These adjustments leave the original Fisher-z predictions and all extended earnings windows unchanged.

We repeated the [earlier raw-scale test](../../../forecast_review/quant/README.md) on the newer [protected ETF forecasts](../../protected/README.md) and the equal-weighted direct peer forecasts. This comparison uses those starting forecasts independently of any additional residual corrections. It does not estimate the combined gain from stacking corrections.

## Results

Percentage reductions in raw correlation MSE relative to applying tanh to the forecast z. All methods are scored from 2024 H2 to 2026 H1. The brackets show paired pointwise 95% intervals for the curvature adjustment.

| Forecast | Prior offset | Curvature | Halves won by curvature | Empirical average |
|---|---:|---:|---:|---:|
| One session, ETF | 2.98% | **3.07%** [2.00%, 4.08%] | 3/4 | 3.09% |
| One session, peers | 3.63% | **3.92%** [2.78%, 4.88%] | 4/4 | 3.79% |
| Five sessions, ETF | −0.21% | 0.34% [−1.14%, 1.86%] | 2/4 | 0.08% |
| Five sessions, peers | −0.22% | 0.41% [−1.27%, 1.65%] | 2/4 | −0.03% |

On one-session forecasts, average overprediction fell from 0.0390 to 0.0059 for ETFs and from 0.0465 to 0.0107 for peers. Mean absolute error rose from 0.1415 to 0.1445 and from 0.1576 to 0.1599, respectively. Curvature gained 0.09% over a simple offset on one-session ETFs [−0.13%, 0.29%] and 0.31% on peers [0.03%, 0.54%]. The full empirical average gave no convincing advantage over curvature. Each metric has its own objective, and raw correlation gains should not be added to Fisher-z gains.

## Estimation and timing

The inverse of a mean Fisher-z forecast can differ from the mean correlation. The [runner](../../../../scripts/residual_raw.py) uses three estimates. Write r = tanh(z), and let e denote historical realized z minus forecast z.

- **Offset** adds the mean historical raw residual to r.
- **Curvature** uses the second-order approximation r − r(1 − r²) × mean(e²), treating the forecast as centered on the Fisher scale.
- **Empirical average** computes the mean of tanh(z + e) over all eligible historical residuals for the target. It preserves any historical bias in that residual distribution.

The first two estimates are bounded at ±1. For each half-year, the pooled fit uses only unprotected forecasts with outcomes fully observed before that half, beginning with 2024 H1. Protected rows retain r, which can change their ranking relative to adjusted rows. The [training record](training.csv) shows 1,569 protected observations among 15,030 one-session forecasts per benchmark and 2,803 among 14,550 five-session forecasts. The [scores](scores.csv) include direct paired comparisons, bias, RMSE, MAE, per-half gains and the subset outside protection. Intervals use 2,000 paired moving-block draws of ten forecast dates within each half, with all 30 stocks kept together. These exploratory intervals condition on fitted forecasts and reuse development dates.

From the repository root, run

```powershell
.\.venv-training\Scripts\python.exe -m scripts.residual_raw
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_residual_raw.py'
```
