# Experiment 2 • forecasting covariance and variances

**Keep forecasting correlation directly.** The [planned](PLAN.md) component blend increased error on all four targets. Enforcing a valid covariance matrix fixed the reconstruction problem, but none of the corresponding 25% blends reliably beat the direct model.

## Results

Each gain is the percentage reduction in Fisher-z mean squared error against the same direct forecast with joint calendar controls. Negative numbers mean higher error. Blends give 25% weight to the component forecast in Fisher z before fitting those controls. The invalid counts refer to the tree forecasts before clipping and blending. Brackets give paired pointwise 95% intervals.

| Target | Invalid tree correlations | Tree blend gain | Matrix alone | Matrix blend gain |
|---|---:|---:|---:|---:|
| [One session, ETF](t1_etf/scores.csv) | 968 / 18,750 (5.16%) | −10.67% | −1.93% | 0.06% [−0.16%, 0.27%] |
| [One session, peers](t1_loo/scores.csv) | 812 / 18,750 (4.33%) | −9.47% | −2.49% | −0.004% [−0.27%, 0.28%] |
| [Five sessions, ETF](t2_etf/scores.csv) | 672 / 18,150 (3.70%) | −24.21% | −0.39% | 0.18% [−0.16%, 0.68%] |
| [Five sessions, peers](t2_loo/scores.csv) | 563 / 18,150 (3.10%) | −21.79% | −2.47% | −0.21% [−0.60%, 0.22%] |

The tree blend also raised error on earnings-flagged rows by 8.76%, 8.54%, 24.00% and 25.74%, respectively. Clipping predictions near ±1 can produce extreme values on the Fisher scale. On the raw correlation scale, the five-session tree blends still raised error by 14.30% and 11.99%. On the one-session targets their raw effects were small and uncertain.

## Diagnosis

- The [component audit](history/README.md) recovered every available realized correlation from the original two variances and covariance. Lagged values matched the regular-session histories to within 3.4 × 10⁻¹⁶. The invalid estimates originated in forecasting.
- The [independent models](../../../scripts/forecast_components.py) used lagged log variances and the full transformed six-lag feature set. We scaled daily components with previous 21-session variances, falling back to 5, 1 and training medians. Three depth-three, 180-round XGBoost regressions predicted signed asinh covariance and log variances. Inverting each separately can yield a covariance larger in magnitude than the geometric mean of the predicted variances. The scoring code records violations and clips to ±0.995 before the Fisher transform. Separate ridge regressions had the same problem. Arithmetic ridge also produced some nonpositive variance estimates.
- The [log-matrix model](psd/README.md) produced valid estimates throughout. Against a direct ridge using its identical predictors and validation grid, gains were −0.08%, −0.52%, +0.24% and −0.09%. The only positive estimate had a 95% interval of [−0.06%, 0.53%].
- We also tested 10% and 50% mixtures. Allowing components in a selection among direct models and component variants based only on prior halves changed subsequent loss reductions by −0.07%, −0.34%, +0.33% and −0.39%. Each interval included zero.

The [direct references](../transfer/README.md) replayed on precisely the same inputs and dates. We kept those references fixed for the [regime tests](../regimes/README.md). Each target folder contains per-fold validity counts in `audit.csv`, and scores, metrics, subset comparisons and earlier-only choices in the other CSV files.
