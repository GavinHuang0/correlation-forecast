# What the C6 correction actually improves

**Keep the long-history ensemble as the primary T2 ETF forecast.** The archived
XGBoost + C6 forecast beats it by only 0.056% in Fisher-z MSE on identical
dates, with a paired 95% interval from −1.444% to +1.654%. Refitting C6 on
the ensemble helps against the uncorrected ensemble, but the tests below
give little support for attributing that improvement to the timing or
stock-level content of the articles.

## Matched comparisons

All rows use the same 18,150 forecasts across 605 dates and 30 stocks.
Positive values mean lower Fisher-z MSE for the candidate relative to the
reference. Intervals and fold counts compare the two forecasts directly.

| Candidate | Reference | Gain | Paired 95% interval | Wins in five folds |
|---|---|---:|---:|---:|
| Archived XGBoost + C6 | XGBoost | +1.384% | [+0.343%, +2.623%] | 3 |
| Archived XGBoost + C6 | Ensemble | +0.056% | [−1.444%, +1.654%] | 2 |
| Ensemble + refitted C6 | Ensemble | +0.679% | [+0.078%, +1.431%] | 3 |
| XGBoost + C6 | XGBoost + quality only | +0.146% | [−0.293%, +0.604%] | 1 |
| Ensemble + C6 | Ensemble + quality only | +0.009% | [−0.472%, +0.451%] | 1 |
| XGBoost + C6 | XGBoost + stale C6 | +0.005% | [−0.354%, +0.350%] | 1 |
| Ensemble + C6 | Ensemble + stale C6 | +0.237% | [−0.109%, +0.519%] | 2 |
| XGBoost + C6 | XGBoost + permuted scores | +0.290% | [−0.249%, +0.790%] | 1 |
| Ensemble + C6 | Ensemble + permuted scores | +0.506% | [+0.130%, +0.869%] | 2 |
| XGBoost + C6 | XGBoost + wrong sector | −0.393% | [−1.085%, +0.433%] | 2 |
| Ensemble + C6 | Ensemble + wrong sector | +0.259% | [−0.218%, +0.863%] | 3 |

The ensemble result against permuted scores is worth revisiting. Most of
that advantage comes from 2025 H2. Against the quality control, the
ensemble version improved Fisher-z RMSE from 0.227109 to 0.227098 while
raw correlation RMSE increased from 0.124485 to 0.124652. Neither anchor
passes the full set of comparisons.

[Omitting one half-year at a time](omissions.csv) while keeping predictions
fixed shows how much depends on 2025 H2. Excluding that period from
scoring lowers the gains over XGBoost and the ensemble to 0.515% and
0.168%. Both versions then slightly underperform the shrunk intercept
and the score permutation. The remaining forecasts still use their
original training history, including 2025 H2 for the final fit.

## Where the gain comes from

For every forecast error, take its half-year fold mean, then the difference
from that mean to the date mean, the difference from the date mean to the
sector-date mean, and the remaining stock error. These nested components
are orthogonal. Their mean squares sum to total MSE. The table shows
each reduction divided by the uncorrected anchor's MSE, in percentage
points. This is an after-the-fact breakdown of losses. No future mean was
used as a forecast.

| Anchor with C6 | Half-year mean | Date within half-year | Sector within date | Stock within sector-date | Total |
|---|---:|---:|---:|---:|---:|
| XGBoost | +1.699 | −0.162 | −0.153 | 0.000 | +1.384 |
| Ensemble | +0.838 | −0.116 | −0.043 | 0.000 | +0.679 |

**All of the net gain comes from lower half-year bias.** During the first
three folds C6 made exactly the same adjustment as a validation-shrunk
intercept, to rounding. In 2025 H2 both anchors overpredicted realized z
by roughly 0.077 on average. Corrections that pushed the overall level
down helped in that period. The [fold diagnostics](diagnostics.csv) show
the mean and standard deviation of the changes for both anchors.

C6 subtracts target-specific and peer-specific mass with identical
coefficients. The selected article pools and weights here make all six
features identical across stocks in a sector on a given test date to
within 3.34 × 10⁻¹⁶. The same-sector wrong-stock test therefore changes
predictions by at most 2.23 × 10⁻¹⁶. It cannot identify stock-specific
information. A fixed swap across sectors is a stronger test. It preserves
the daily average and produces a **+1.770%** gain on XGBoost, compared with
+1.384% for the correctly assigned C6. The difference remains uncertain.

## Simpler controls and a stability failure

| Correction | Gain vs XGBoost | Gain vs ensemble |
|---|---:|---:|
| Earlier mean residual with validation shrinkage | +0.838% | +0.223% |
| OLS recalibration of the forecast | +0.098% | −0.881% |
| Last 63 available daily errors, frozen at fold open | +0.557% | −0.119% |
| Last 63 available daily errors, updated daily | −0.148% | −0.084% |
| Article role contrasts without an LLM | +0.814% | +0.170% |
| Role contrasts and C6 together | +1.465% | +0.476% |
| Quality and coverage only | +1.240% | +0.670% |
| Same-day C6 average across the universe | +1.348% | +0.014% |
| C6 lagged 20 sessions | +1.379% | +0.443% |

The no-LLM variants reuse selected K16 assignments and aggregation weights.
For each stock-date, I, P, and C are the normalized weights of target,
peer, and common news. Empty days get zero. Each feature has a companion
equal to its difference from a 63-session prior-only exponentially
weighted mean with half-life 21. The single contrast uses C − I − P.
The two-contrast variant also uses I − P. Adding C6 to those four inputs
improves on them by 0.657% [−0.021%, +1.345%] for XGBoost and
0.307% [+0.031%, +0.583%] for the ensemble. The ensemble wins only
one of five folds.

The initial six-input role-only variant exposed a problem. The shares
sum to one throughout training before 2024 H2, then fall to zero on
66 test rows with no selected articles. The largest absolute correction
on those rows reached 2.38 z units on XGBoost and 1.76 on the ensemble.
Pooled MSE increased by 34.91% and 18.81%, respectively. The two-contrast
variant above was added after observing this failure. Its maximum change
on those empty rows was below 0.033 for both anchors. Future extraction
tests should include explicit empty-news behavior and preserve target
and peer identity separately.

## Reproduction and scope

From the repository root, using the local quant environment and the
original quant-v2, v3 assignment and v4 cached artifacts, run

```powershell
.\.venv-training\Scripts\python.exe -m scripts.forecast_c6_audit
.\.venv-training\Scripts\python.exe -m unittest tests.test_forecast_c6_audit -v
```

The [runner](../../../scripts/forecast_c6_audit.py) verifies v4 source
hashes and reproduces the archived XGBoost + C6 forecasts exactly. It
matches both frozen quant-v2 forecasts and outcomes by fold, target, date,
stock, sector and benchmark. Tests cover 2024 H1 through 2026 H1. The last
forecast date is June 24 and the last outcome ends June 30. For test fold
j, residual fits start in November 2022, validate on fold j−1 and refit
on all earlier folds. Five-session labels must finish before the next
partition begins.

Each residual block uses the v4 median imputation, scaling, 28 Elastic Net
settings, and five shrinkage levels including zero. The intercept uses a
constant feature. The OLS control refits a line on the anchor. The two
63-date alternatives tune only shrinkage on the previous fold. Their
inputs use out-of-sample residuals with label ends strictly before the
forecast date. The online variant can use earlier predictions in the
same test fold as their outcomes mature.

The stale control lags the six features by 20 sessions. Wrong stock
rotates I and P within sector on each date. Permutation rotates complete
article score vectors within date and sector before aggregation, with a
single frozen mapping. Quality uses order divergence, entropy, unclear
mass, selection coverage and the no-article flag. It still requires LLM
scores. The wrong-sector control assigns the next alphabetic sector's
same-day C6 mean, cycling at the end.

[Comparisons](comparisons.csv) contain fractional MSE reductions,
2,000 paired ten-session moving-block resamples within folds using seed
2943, and fold gains. A comparison passes with lower pooled loss, a
negative upper 95% bound on the paired loss difference, and at least
three winning folds. Numerical differences within 10⁻¹² count as ties.
[Losses](losses.csv) provide both RMSE scales and additive MSE terms.
[Audit metadata](audit.json) records the feature sets and reproduction
checks. Local predictions and settings are in
`outputs/forecast_review/c6/`.

These are retrospective development comparisons on previously inspected
dates. The news archive lacks historical version guarantees. The
intervals condition on the five observed folds and do not adjust for
multiple testing, selection or changes in future market conditions.
