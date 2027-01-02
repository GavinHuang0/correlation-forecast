# Using and verifying the quantitative research benchmark

[Results](README.md) · [Selection rules](PLAN.md) · [Version 1 manifest](frozen/v1/manifest.json) · [Validation record](verification.json)

## Read v1

From the repository root, use [selection_benchmark.py](../../../scripts/selection_benchmark.py). Loading only the forecasts requires pandas, NumPy and the four local CSVs. The files are in outputs/forecast_transfer/selection/frozen/v1, one per target. The corresponding manifest in the experiment directory records their checksums and recipes. Generated outputs stay local under the project's existing ignore rules.

~~~python
from scripts.selection_benchmark import CHOICES, attach, load

for target in CHOICES:
    forecasts = load(target)
    print(target, forecasts.shape)

# For a full evaluation panel containing one target and all its keys
paired = attach(evaluation_panel, "t2_loo")
~~~

The key is target, fold, forecast_date, sector and stock. If the panel supplies end_date, that field must also match. The attach function checks complete one-to-one coverage, preserves row order and checks extended against protected if provided. It deliberately rejects partial or duplicate panels. When comparing news coverage, start with the complete panel, left-join the news features as of the forecast cutoff, then report any subsets alongside pooled estimates. A missing story should never erase an evaluation row.

| Field | Meaning |
|---|---|
| target | t1 or t2 for one or five sessions, with etf or loo suffix |
| fold | fold_10 to fold_13, successive halves from July 2024 through June 2026 |
| forecast_date, end_date | First and last sessions of the outcome window |
| sector, stock | Industry and ticker in the original universe |
| protected | True where the prior earnings-window forecast is preserved |
| benchmark_z, benchmark_rho | Frozen v1 Fisher-z prediction and its hyperbolic tangent |
| previous_2c_z | Same-row previous choice for sensitivity checks |

The files contain forecasts and identifying information only. Actual outcomes, market jumps, subgroup labels and model selection scores are excluded. The benchmark is a locked retrospective forecast series on these rows. Applying the recipe to new dates requires upstream model updates and timing checks. The live model registry is unchanged.

## 4A. Common panel

[Panel construction](../../../scripts/selection_panel.py) reads the prior studies' historical forecasts. The four task panels align on all metadata, label values, earnings masks and stock identities within task. Each has 30 stocks on each date, six per sector. A five-session forecast is excluded if the outcome crosses the next half-year boundary. Each half-year fit uses only labels completed before its first forecast. Daily error calibration can use completed earlier labels in the same half. No realized jump or future return is available to a forecast rule.

| Reference key | Definition |
|---|---|
| registered | Original registered quantitative forecast, with no optional news overlay |
| benchmark | Tuned partially pooled forecast before experiment 1D. This historical column differs from the frozen v1 loader's benchmark_z |
| current | Previous selected 2C forecast, combined at one session and prior_only at five |

The earlier [2C scorecard](../scorecard/through_2c.md) defines the archived alternatives. We added match, smooth_online63 and online252 from [1D](../adaptation/METHOD.md) and guarded_long from [2C](../shocks/METHOD.md). The last uses the extended forecast for 24 stocks and the original history for semiconductors. The active model's earnings forecast can differ from the later protected research model. Every new candidate preserves the latter exactly.

## 4B. Combinations and timing

The [hybrid replay](hybrid/README.md) reconstructs the daily 1D calibration and refits its overnight corrections. One-session risk models combine Elastic Net and shallow XGBoost using 59 features. Five-session risk models use 25 inputs with Lasso. Each combines 75% pooled predictions and 25% independent industry predictions. The base forecast in the lagged and quarter history blends can additionally use the earlier 59-input history for the 24 eligible non-semiconductor stocks. The [2A overnight study](../shocks/METHOD.md) defines the SPY, industry and stock measurements.

The 1D risk score weights lagged VIX by one half and stock volatility and five-session peer correlation by one quarter each. The hard rule uses the higher-risk forecast at scores of 0.5 and above. The suffix 63 or 252 measures the daily calibration half-life in sessions. Input normalization, training weights and the maturity conditions for daily updates are documented in [1D methods](../adaptation/METHOD.md).

All mixtures average in Fisher z. The reduced market path uses the overnight SPY gap, its magnitude, the 08:30–08:45 move and its magnitude, path and reversal. It retains the relative sector and stock corrections. The full adjustment also uses breadth. The path specification applies the entire estimated correction. Combined and the standard refitted variants apply half. The overnight increments use prices through 08:45 Eastern. Some inherited 59-input fields include bars ending at 09:00 Eastern, and historical calendar revisions are incompletely timestamped. This makes live availability a separate engineering question.

| Key | Recipe |
|---|---|
| path_lag, path_quarter | Replace combined with path_local inside prior_only or fixed25, retaining the respective history contribution |
| mix_history | Average prior_only and fixed25 |
| mix_63, mix_252, mix_split | Average current and the corresponding hy_refit forecast |
| mix_three | Equal shares of current, path_quarter and hy_refit252 |
| mix_four | Add hy_refit63 to those three, then assign equal quarters |
| past_best | Choose the mix_four member with lowest prior cumulative unprotected squared error |
| past_weights | Nonnegative weights summing to one on the four members, estimated on completed earlier halves |
| ppi, report_prices, report_both | Transfer the corresponding [experiment 3](../macro/METHOD.md) adjustments to current. Add the incremental PPI shift only once |
| mix_ppi, mix_prices, mix_both | Transfer the same changes to mix_three |

The two evolving mixtures start with full weight on current. From January 2025 each update uses all earlier unprotected rows. The weight objective is mean squared forecast error plus a multiple of squared distance from equal weights. The multiple equals the historical mean squared deviation of member predictions from the date-stock average of those members. This keeps the penalty in forecast-error units. We enumerate all 15 nonempty subsets, solve the equality-constrained quadratic on each and use the best feasible solution. When forecasts coincide, return equal weights. [Weight records](weights.csv) include each cutoff and the last usable outcome.

The [post-selection check](../../../scripts/selection_reports.py) keeps the v1 archive fixed. Transfer reuses the original 3B/3C adjustments trained on 2C errors, covering 84 report dates. Refit reconstructs a daily average of earlier unprotected forecast errors using the previous calibrated forecast in 2024 H1 for initialization and v1 thereafter. This fit uses all 85 report mornings irrespective of survey availability. It applies half the calendar and price prediction and, on 23 PPI dates only, half the incremental change from adding the two PPI terms. The price-only prediction omits every numerical survey field. [Training dates](report_tests/fits.csv) · [Scores](report_tests/scores.csv) · [Hashes](report_tests/audit.json)

## 4C and 4D. Selection and reproducibility

The [score calculation](../../../scripts/selection_scores.py) pools squared errors, weighting each row equally. Gain is 100 times one minus candidate loss divided by reference loss. Intervals resample entire dates in 2,000 moving-block replicates within halves. The main intervals use 10 dates and the sensitivity uses 20. Simultaneous bands use centered maximum standardized deviations within target, reference family and error scale. They cannot account for all prior research on these dates. [Subgroup checks](robustness/README.md) include forecast windows intersecting the spring 2025 shock, episodes with equal weight and all five staggered offsets.

The [fixed rule](PLAN.md) uses a 0.05% minimum gain over the previous choice, raw and Fisher-z metrics, time and industry consistency, jump and ordinary performance, and pointwise uncertainty versus the tuned partially pooled model. The jump guard uses Fisher z. The [screen](screen.csv) lists every exclusion. The projection to raw correlation can change the relative losses on jumps. The top passed specification in each task became v1. No new model is chosen by later checks.

[Freezing](../../../scripts/selection_freeze.py) reconstructs selected forecasts from component archives, independently checks pooled and half-year gain calculations, compares the screening results to the 4C cohorts, verifies inputs and timing logs, writes full-precision outcome-free files and rereads them exactly. An existing version can be replayed if identical. A changed file or choice fails verification. For future model revisions keep v1 and use a separate version.

## Reproduction

The existing study outputs through experiment 3 must be available locally. Run at the repository root. The first command rebuilds the hybrid forecasts from earlier fitted models and recalibrates them. It requires the prior training environment. Subsequent steps reconstruct the comparisons, freeze or verify v1, and test the report adjustments separately.

~~~powershell
$python = ".\.venv-training\Scripts\python.exe"
foreach ($step in @("hybrid", "panel", "scores", "robustness", "freeze", "benchmark", "reports")) {
    Write-Output $step
    & $python -m "scripts.selection_$step"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $step" }
}
& $python -m unittest discover -s tests -p "test_selection*.py"
~~~
