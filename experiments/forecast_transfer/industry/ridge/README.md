# Industry pooling in a common ridge model

The [ridge study](../../../../scripts/industry_ridge.py) holds the estimator and feature set fixed for all four targets. Each uses the 22 core correlations plus 1-, 5- and 21-session regular-hours correlations. We use the same Fisher transform as the prior short-history direct fits. The outputs here are **before earnings calibration and subsequent corrections**.

| Model | Fitting rule |
|---|---|
| Pooled | Estimate one intercept and 25 slopes across all 30 companies. |
| Partial | Jointly estimate the common terms and five sets of deviations from them. Each industry can have its own intercept and all 25 slopes. A larger penalty on deviations brings every industry closer to the pooled model. |
| Separate | Fit five independent models. Each industry's imputation, scaling, validation and refit use only rows from that industry. |

The pooled and individual objectives minimize mean squared Fisher-z error plus the penalty times the sum of squared slopes. The shared intercept has no penalty. The partial model starts from the pooled penalty, fixed at its validation choice. It adds a second penalty times the average across industries of the squared length of their deviation vectors, including the intercept deviations. The shared slopes and deviations are re-estimated together at each value of the second penalty. A block cross-product solver gives the same predictions as an explicit interaction design.

## Timing and validation

Each target uses eight expanding v2 test folds from 2022 H2 through 2026 H1. The first forecasts provide history for later calibration. Training labels must mature before validation begins, and validation labels must mature before testing begins. We select each penalty on the preceding half-year using Fisher-z MSE. Pooled and partial models each use one shared validation loss across names. Each independent model uses its own industry loss. We refit on the permissible training and validation rows before the test, fitting median imputation and standardization anew.

The [audit](audit.json) lists the common grid, features and file digests. The [fit log](fits.csv) records the winning penalties, sample sizes, validation loss and calendar boundaries. For partial fits, `alpha` is the industry deviation penalty and `shared` is the common slope penalty. The largest deviation penalty of 100 won in 7 of 32 fits. This allows near-complete pooling when local flexibility does poorly. The smallest grid value won in 8 of 32 pooled fits and 39 of 160 independent fits. Boundary choices should be considered when interpreting the sensitivity check.

The four prediction files (`outputs/forecast_transfer/industry/ridge`) contain 29,628 rows each for one session and 28,668 each for five sessions. Of those, 26,910 and 25,950 rows per target align with the balanced earnings-calibration history beginning November 30, 2022. The [tests](../../../../tests/test_industry_ridge.py) verify training-only preprocessing, equivalence to a full interaction regression, the strong-shrinkage limit, industry isolation and independence from test outcomes.

Run from the project root with the existing v2 and regular-session feature archives.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.industry_ridge
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_industry_ridge.py'
```
