# Experiments 3A–3D, methods and reproduction

[Results](README.md) · [Original comparison plan](PLAN.md) · [Model shortlist through 2C](../scorecard/through_2c.md)

## Data and clocks

Use the [matched archive](enhanced/matched.csv) for a single file with release date, Eastern release time, reference month, unit, first published value, expectation, signed error and source links. Its standardized value uses all dated supplements. Payroll units are thousands of jobs. Inflation and unemployment use percentage units. In the file an unexpectedly high unemployment rate has a positive error. We reverse its sign only when building the labor-market signal. Earlier observations without six previous forecast errors have blank standardized values.

The [weekly-only and calendar data](inputs/prints.csv) contain separate series for the primary and retrospective experiments. The unprefixed forecast field is Investing.com, ff_forecast is Forex Factory and weekly denotes the Bloomberg consensus column in First Trust's reports. [Release-level evidence](bls/releases.csv), [PDF index and metadata](weekly/index.csv), [weekly values](weekly/survey.csv) and [supplementary articles](supplement/ledger.csv) support the matched file. The supplement fills exactly the 14 missing keys on release date, indicator and period and leaves the other 302 untouched. The printed dates on 115 PDFs, release time, consensus column, reference period and latest available metadata timestamp were checked by [independent extraction](input_audit/README.md). We used the 07:30 Central rows for 08:30 New York releases and excluded ambiguous or late values. These data do not establish an exact vendor arrival time or the last forecast before publication.

The [policy file](inputs/fed.csv) has 107 scheduled meetings starting in 2013. Only the 36 meetings from 2022 in the economic calendar include a target consensus. The default rate-path series is the mean change in implied rates on the first four quarterly futures contracts in basis points over the entire event. The default post-November 2022 window spans 13:50 to 15:30 New York time. See [policy measurement and availability](fed/README.md).

A 09:00 forecast may use a release only after its public time plus a 15-minute buffer. An employment report on Good Friday rolls to the next trading day. Fed information enters on the next trading morning. We never attach an 08:30 price response to a release from a prior date. Over 917 sessions starting in November 2022, 129 BLS and 30 Fed releases mapped to 158 distinct mornings with one overlap. The evaluation period contained 85 such dates. [Dated assignments](input_audit/availability.csv) and [weekly event features](inputs/events.csv) record the alignment.

## 3B and 3C

For each series, subtract the expectation from the first reading. Divide by the root mean square of its last 24 available forecast errors, requiring six previous observations. Clip at ±3. Average the signed surprises and, separately, their absolute values within CPI, PPI and jobs. An available single component suffices for the primary study. The strict sensitivity requires both. For Fed decisions use analogous scaling of the observed rate-path change. We test statement-only repricing, omitting Fed surprises and target-rate misses divided by 25 basis points as alternatives.

The [four reference series](../../../scripts/macro_stock.py) are overnight for one session and prior_only for five. The latter varies the longer-history model weight for 24 stocks, with semiconductor forecasts using the overnight correction. A separate fixed25 test reconstructs its own residual history. All four scores include all 30 names. The first half of 2024 supplies initial residuals from the earlier calibrated model. Later training uses the actual past errors of the relevant reference. Only labels completed before the next half enter training. The later sensitivity starts with zero adjustment in 2024 H2 so training can use only observed 2C errors thereafter. See the [fold log](stock/fits.csv).

1. Average actual minus predicted Fisher z by date over stocks outside the protected earnings interval. Fit separate models by target and horizon. The weekly fits had 21, 43, 64 and 81 previous usable release dates. Training treats a release date as one observation.
2. Train a ridge regression with a free intercept and penalty equal to the training count. Use training means and standard deviations, clip inputs to ±3 and set constant columns to zero. Controls include four report types, the earlier SPY gap, the signed and absolute 08:30–08:45 response, and the signed and absolute response on same-morning reports. A second fit adds the eight numerical surprises.
3. Add half the difference between these two predictions to the reference for each unprotected stock on an eligible date. Outside those dates the forecast stays fixed. This isolates the incremental prediction of the surprise block. The separate prices comparison adds half the controls-only prediction directly. The complete comparison applies half the prediction of the full model including interactions.
4. For 3C, multiply the signed BLS surprise by the negative of the same-morning normalized SPY response, clipped at ±1.5 before multiplication. Multiply absolute surprise size by the absolute clipped response. Fit with both additional terms. Local variants use stock and sector responses centered within the date and interact them with macro surprise size. The three- and five-session variants halve the weight each session and stop at the designated window.
5. Source, missing-component and lag tests can change both the eligible dates and the fits. The PPI analysis followed inspection of the report subsets. In only_days and augmented_ppi we fit across eligible releases but allow a change only on PPI dates. In weekly_isolated we fit only on earlier PPI dates, comparing against the same price controls. Other isolated variants use the same dates with a different survey, a single feature, or the previous release as a placebo.

## 3D

The [market experiment](jump/README.md) refits the earlier 2B model with matched price and release controls for 501 one-session and 485 five-session evaluation dates. A release with no usable surprise is represented by the announcement flag and zero numerical inputs. Re-estimating slopes can change predictions on other days as well. Expected excess equals jump probability times the estimated conditional amount above the 0.15 increase threshold.

The stock tests use one quarter of the change in the market prediction on the Fisher scale, clipping market levels to ±0.98 before transformation. For excess size we add the change in expected excess to the reference market level before converting. The comparison called tail_response_add controls for prices and SPY response. Release-only variants restrict this change to report dates. The alternative gate ranks the predicted excess against the preceding 63 forecasts to alter the 2C blend. Compare gate_response_add with gate_response to hold the choice of blending rule fixed. All transfers preserve protected rows.

## Scoring and checks

The [scoring code](../../../scripts/macro_score.py) pairs forecasts by date, stock and fold. A gain is 100 times one minus candidate squared loss divided by reference squared loss, aggregating before taking the ratio. Scores include the Fisher scale and raw correlation. The [bootstrap](../../../scripts/forecast_evidence.py) resamples 2,000 matched sets of contiguous dates within each half, keeping stocks together. Pointwise intervals use 10-session blocks with 20-session checks. Simultaneous bands cover their named comparison family, not all historical model searches. Omissions change the dates scored without retraining the fitted models. The five-session start dates overlap. Days crossing a half-year boundary are excluded at that horizon.

[Stock verification](verification.json) checks 59,160 rows, unchanged protected forecasts, chronology, file digests and 768 paired score rows including both error scales. It independently reconstructs the main and supplemented numerical and interaction forecasts for the primary and fixed 25% references. [Market verification](jump/verified.json) checks 500 paired gains and ten training windows. The additional [supplemented market table](enhanced/market.csv) includes 18 comparisons with April 4 omissions. No 2027 evaluation outcomes enter these calculations.

## Reproduce from the project root

The earlier 1F.2 and 2A–2C outputs, BLS release records and supplemental ledger must be present. The weekly PDF parser uses Poppler's pdfinfo and pdftotext programs. The following sequence ran with the existing caches under outputs/forecast_transfer/macro. For missing calendar downloads use the [calendar acquisition instructions](calendar/README.md) first. The [Fed workbook](fed/README.md) and [weekly reports](../../../scripts/macro_weekly_fetch.py) download on a cache miss. The public files can change over time. Check their digests before comparing a new run.

~~~powershell
$python = ".\.venv-training\Scripts\python.exe"
$steps = @(
    "bls", "calendar", "calendar_verify", "fed", "weekly_fetch", "weekly",
    "features", "input_audit", "jump", "jump_scores", "jump_verify",
    "stock", "score", "followup", "enhanced", "verify"
)
foreach ($step in $steps) {
    Write-Output $step
    & $python -m "scripts.macro_$step"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $step" }
}
& $python -m unittest discover -s tests -p "test_macro*.py"
~~~
