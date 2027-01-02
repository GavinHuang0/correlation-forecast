# Component forecast comparison

For each target, keep the previous earnings benchmark and a stronger direct benchmark. Use the short transformed 1/5/21-session inputs plus jointly estimated calendar, sector, stock, peer-count and post controls. The one-session models use the Elastic Net/tree blend and both five-session models use core Lasso. This is a development choice following the transfer test. The five-session peer version already exists in the prior research.

Use a fixed depth-three tree for each of three normalized responses, with signed asinh covariance and log variances. Compare reconstructed z to a direct z fit with exactly the same predictors. The primary practical test gives the reconstructed z 25% weight with the stronger direct benchmark, fitting the same controls to both. Test standalone predictions, alternative arithmetic, regularized linear and positive-definite matrix methods, and other blend fractions separately. Quantify out-of-bounds rates before clipping. Apply identical split purging to all three responses.

Advance if all four targets can be reconstructed from realized components on matching rows and every forecast uses only lagged features and fully observed training responses. A loss to the direct model leaves a valid direct benchmark for testing regimes.
