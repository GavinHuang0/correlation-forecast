# A covariance matrix with a valid correlation by construction

The [paired regression](../../../../scripts/component_psd.py) forecasts the
two realized variances and their covariance through the logarithm of their
symmetric 2 × 2 matrix. All three entries use the same inputs and ridge
penalty. Applying the matrix exponential to their predictions makes both
variances positive and the implied correlation lie between −1 and +1.
We divide covariance by the geometric mean of the variances and apply the
same Fisher transform as in the direct model. The target is an estimate in
log-matrix space. Exponentiating the conditional mean of the log matrix need
not recover the arithmetic mean of each component.

- `logmatrix` predicts two diagonal and one off-diagonal entry of the matrix
  logarithm. `logdirect` predicts Fisher z directly. Both use the same 22
  transformed correlation inputs, six regular-session correlations over 1,
  5, 10, 21, 63 and 126 completed sessions, and four log1p-transformed
  lagged variables covering stock volatility, sector volatility, sector
  dispersion and VIX. All correlations used as predictors are clipped
  to ±0.995 and Fisher-transformed.
- Both use the same v2 train, validation and test rows. For each fold and
  method, choose a penalty on validation z MSE from 0.00001, 0.0001, 0.001,
  0.01, 0.1 or 1. Multiply by training size for the summed squared error
  ridge fit. Refit on train plus validation with the selected penalty.
  Median imputation and standardization are fitted only on each estimator's
  own history. Five-session outcomes are purged at both boundaries.
- The output covers folds 03–13 with 36,564 forecasts for each one-session
  target and 35,052 for each five-session target. Keys and outcomes match
  the original v2 archive. Calendar adjustments are evaluated separately.
  All predicted matrices were positive definite. No reconstructed forecast
  exceeded the ±0.995 clipping threshold. The maximum absolute difference
  between the original realized correlations and those reconstructed from
  the log matrices was below 3.1 × 10⁻¹⁵.

See the [fold audit](training.csv) and [input hashes and features](audit.json).
After generating the [regular-session histories](../../history/README.md),
run from the repository root.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.component_psd
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_component_psd.py'
```
