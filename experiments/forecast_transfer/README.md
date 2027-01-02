# Correlation forecast experiments

The [protected calibration follow-up](protected/README.md) tests how much
of the weighting benefit survives when earnings forecasts stay fixed.
The [residual study](residuals/README.md) examines stock, sector, volatility
and market errors on those candidates and tests further corrections.
The [market jump study](jumps/README.md) tests whether announcement timing,
pre-open prices and news can anticipate sudden increases in correlation.
The [industry comparison](industry/README.md) measures how much to share
across sectors using the [four current research forecasts](scorecard/README.md).
The [learning curves](learning/README.md) vary training history and the number
of stocks per industry. The [price audit](learning/source/README.md) evaluates
whether public minute data can extend the sample to 2005.
The [ten-stock pilot](expansion/README.md) tests whether 20 extra training
stocks improve forecasts for the original 30 over the same history.
The [weighting and history study](weighting/README.md) varies the weight of
those additions, selects similar companies and compares training periods.
The [adaptation and stress study](adaptation/README.md) tests how to weight the
past, update calibration and use older prices from 2015 and 2008.
The [2013 history extension](extension/README.md) retests all four forecasts
with 59 quantitative inputs and a separate semiconductor analysis.
The [overnight and jump experiments](shocks/README.md) measure market, sector
and stock shocks, forecast correlation jumps and test forecast blends.
The [macroeconomic surprise experiments](macro/README.md) match first
releases to dated expectations and test their value beyond pre-open prices
for all four forecasts and for market-wide jumps.
The [quantitative model comparison and freeze](selection/README.md)
selects the four v1 research forecasts for testing news features.
The [5A–5B news study](news/README.md) checks historical news coverage
and timing, then compares local models for event and company classification.
The [5C router](news/routing/README.md) preserves company involvement in shared
reports. The [5D reference](news/reference/README.md) checks incoming stories
against earlier reports and tests whether the router retains central firms.
The [5E comparison](news/extractors/README.md) measures event, scope and
company classification on later stories. The [5F study](news/providers/README.md)
checks additional news and issuer disclosures on the same forecast mornings.
The [5G forecast study](news/forecast/README.md) tests 31 news designs on all
four targets. The [5H.1–5H.3 study](news/relative/README.md) compares unusual
news activity, event breadth and the value of current versus delayed reports.
The [timing audit and 5H.4–5H.5](news/timing/README.md) test timestamped filings
and an industry signal used on pre-forecast warnings. Keep v1 on all four targets.

**Use regular-session history in the next direct forecasts. Keep the post-earnings terms. Test recency weighting on ETFs with a short list of fixed alternatives.** The component and broad market-condition models gave no consistent incremental benefit.

All three stages of the [plan](PLAN.md) passed their data and timing checks. Results are exploratory. We used the existing 30 stocks in five sectors through June 2026. The [active registry](../../models/active/registry.json) is unchanged, trading remains paused and the reserved 2027 test remains unused.

## What improved

Values are percentage reductions in mean squared error. Positive numbers mean lower forecast error. The first two columns use the [previous earnings-adjusted models](calibration/README.md) as the reference. The last two use the registered forecasts. The columns are alternative comparisons and should not be added.

| Forecast | Input change only, z | Direct candidate, z | Direct vs registered, z | Direct vs registered, raw correlation |
|---|---:|---:|---:|---:|
| One session, ETF | 2.39% | 3.11% | 3.47% | 4.47% |
| One session, peers | 2.73% | 3.24% | 4.01% | 3.35% |
| Five sessions, ETF | 5.44% | 6.59% | 11.54% | 14.94% |
| Five sessions, peers | Already tested | Same as prior | 13.09% | 11.77% |

“ETF” refers to the stock's sector fund. “Peers” refers to the equal-weighted basket of the other five stocks in its sector. The [five-session peer correction](../earnings_calendar/peer_bias/README.md) predates this study. We carried its results forward to keep the comparison consistent.

1. **[Regular and overnight history](transfer/README.md).** Adding six regular-session correlation histories and transforming correlation inputs improved every half-year and sector on all three new targets. The 1-, 5- and 21-session histories accounted for most of it. Additional overnight history was inconclusive. For the later stages we chose a short-history linear/tree blend for one session and a short-history Lasso for five sessions, with joint stock, sector, calendar, peer-count and post-earnings controls. This choice followed the input tests. The post term by itself reduced error another 0.15%, 0.14%, 0.06% and 0.08%, respectively, against the same direct candidates without that term.
2. **[Covariance and variance forecasts](components/README.md).** The separate tree estimates implied impossible correlations on 3.10–5.16% of forecasts. Even a 25% blend raised Fisher-z error by 9.47–24.21%. Predicting a positive-definite matrix eliminated invalid forecasts. Its blends gave no reliable improvement, so we retained the direct models.
3. **[Market conditions and historical weighting](regimes/README.md).** Explicit regime variables, thresholds and interactions failed to improve consistently. For five-session ETFs, weighting the calibration data by recency and volatility similarity cut error another 1.13% versus the direct candidate. A 252-session half-life alone gained 0.53% and won all five halves. For one-session ETFs a 126-session half-life alone gained 0.44%, with higher error on earnings-flagged rows. Neither peer forecast showed a convincing improvement in Fisher z from the weighting rules.

## Decision for the next evaluation

Keep the four direct candidates with uniform calibration as references. Compare only 126-session decay on one-session ETFs and 252-session decay plus a separate 126-session-and-volatility alternative on five-session ETFs. Keep the peer models fixed. Report earnings and ordinary dates separately, alongside pooled Fisher-z and raw correlation errors, on genuinely fresh data. These are recommendations for validation. No model has been promoted.

There is a cost to selecting from a large set of variants. In a [walk-forward simulation](selection.csv), we chose the model with the lowest cumulative squared error in earlier test halves, then scored that selection on the next half. On five-session ETFs, selecting across the entire set increased error 3.18% [1.42%, 5.00%] versus the fixed direct reference, losing each of the four later halves. Restricting the choice to the reference and seven [weighting alternatives](regimes/adaptive/README.md) reduced error 1.08%. Both candidate lists and the fixed reference reflect research on this archive.

## Evaluation and audit trail

- January 2024 through June 2026 covers 625 one-session origins and 605 five-session origins per stock. Starts whose outcomes cross a half-year boundary are excluded. The [benchmark replay](calibration/replay.csv) matched all 73,800 forecasts to within 4.45 × 10⁻¹⁶ Fisher z. Forecasts use information available by 09:00 New York time. Calibration and model selection use earlier completed outcomes only. The historical input test also examines 2021–2023 before calendar corrections.
- [Scores](scores.csv) use 100 × (1 − candidate squared error / reference squared error), with errors summed on identical rows. Primary scale `z` uses Fisher-transformed correlations. Scale `rho` transforms predictions back with tanh. [Metrics](metrics.csv) include RMSE, MAE and mean forecast minus realization. In the tables, `active` is registered, `prior` is the previous earnings benchmark and `anchor_joint` is the direct candidate.
- Pointwise 95% intervals use 2,000 paired draws of ten-date blocks within each half, keeping all stocks on a date together. The tables include 20-date sensitivity and simultaneous intervals within each comparison family, target and scale. These condition on the fitted forecasts and cannot account for reuse of the archive across projects.
- [Subsets](subsets.csv) include earnings dates, sectors, stress and one-half-at-a-time omissions. Folds 09–13 run from 2024 H1 through 2026 H1. [Non-overlapping forecasts](nonoverlapping.csv) use each of five possible starting offsets on the exchange calendar. [Prediction hashes](prediction_hashes.json) cover the matched local files used in the [summary](../../scripts/forecast_study_summary.py).

## Reproduction

Use the existing v2 panel, archived rung-3 fits, exchange and intraday data, completed calendar and previous earnings/peer study outputs. Run from the repository root with the original training environment. The fit stages write local predictions in `outputs/forecast_transfer`. The last command alone rebuilds the summary from those prediction files.

```powershell
$python = '.\.venv-training\Scripts\python.exe'
$stages = @(
    'transfer_history', 'transfer_calibration', 'forecast_transfer',
    'forecast_evidence', 'transfer_windows', 'component_history',
    'component_psd', 'forecast_components', 'forecast_components --score',
    'regime_history', 'forecast_regimes', 'regime_adaptive', 'forecast_study_summary'
)
foreach ($stage in $stages) {
    $arguments = ("scripts." + $stage).Split(' ')
    & $python -m @arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed $stage" }
}
foreach ($suite in 'transfer','component','regime','earnings','peer') {
    & $python -m unittest discover -s tests -p "test_$suite*.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed $suite tests" }
}
```
