# Protecting earnings forecasts during adaptive calibration

**The ETF forecasts kept most of their ordinary-day gains with no change to any forecast around a company's own earnings in this archive.** Use the full, equally weighted calibration on those windows. Freezing the earnings coefficients alone left the forecast exposed to changes in stock and sector levels. The peer gains were too uncertain to recommend a change.

This [study](PLAN.md) extends [the earlier weighting tests](../regimes/adaptive/README.md) on 30 stocks and five sectors from January 2024 through June 2026. No registered model changed. Trading remains paused and the reserved 2027 data were unused.

## Forecast rule and results

Use the original direct model with its joint calendar, stock and sector calibration fitted on all mature earlier folds as the reference. For ordinary forecasts, give previous forecast errors a 126-session half-life. For five-session forecasts also give more weight to dates with similar lagged VIX and median stock volatility. The same weighting rule applies to both benchmarks at each horizon.

The **extended protection rule** uses the entire reference forecast whenever the company's own reaction is flagged in the forecast window, a notice indicates a reaction one session beyond that window, or the start is one or two sessions after the reaction. It also protects uncertain dates using the history-based safeguard below. All other forecasts use the unrestricted adaptive estimate. Eligibility uses only information available by the 09:00 New York cutoff.

Percentage reductions in Fisher-z mean squared error versus equal weighting are positive when the forecasts improve. Brackets are paired pointwise 95% intervals. Both ordinary-day columns use the same dates, including any false alarms that led to a protected forecast.

| Forecast | Ordinary, unrestricted | Ordinary, protected | All dates, protected | All dates, raw correlation MSE gain |
|---|---:|---:|---:|---:|
| One session, sector ETF | 0.46% | **0.46%** [0.26%, 0.66%] | **0.45%** [0.25%, 0.61%] | 0.69% |
| One session, other five stocks | 0.10% | 0.11% [−0.06%, 0.29%] | 0.12% [−0.06%, 0.27%] | 0.41% |
| Five sessions, sector ETF | 1.14% | **1.02%** [0.34%, 1.63%] | **0.91%** [0.30%, 1.42%] | 0.88% |
| Five sessions, other five stocks | 0.32% | 0.30% [−0.34%, 0.87%] | 0.27% [−0.30%, 0.76%] | 0.24% |

The protected rules retained **98.7% and 89.4%** of the respective ordinary-day ETF gains, using unrounded estimates. On ordinary forecasts where none of the other five sector stocks reported within the target, the gains were 0.45% and 0.91%. One-session peer forecasts improved on the raw scale, but both peer intervals included zero on the primary Fisher scale.

## What was protected

We independently matched forecasts to [300 actual announcements](actual/README.md) after prediction. Day zero is the first market session affected by the news. A post-close report moves day zero to the next exchange session. The extended evaluation window includes forecasts ending one session before day zero, forecasts containing day zero, and forecasts starting on +1 or +2. For five-session targets these are starts −5 through +2.

| Per benchmark | One session | Five sessions |
|---|---:|---:|
| Forecasts ending immediately before the reaction | 300 | 300 |
| Forecasts containing the reaction | 300 | 1,494 |
| Forecasts starting on +1 or +2 | 600 | 595 |
| Total near earnings | 1,200 | 2,389 |
| **Forecasts changed in those windows** | **0** | **0** |
| Ordinary observations outside those windows | 17,520 | 15,732 |
| Total forecasts assigned the uniform rule | 1,959 | 3,501 |

All **7,178** near-earnings predictions across the four targets equaled the reference exactly on both scales. This follows from the forecast switch and its observed coverage. A late or revised notice could still cause a future miss. Another 30 rows per target whose forecasts ended on June 30, 2026 could not be classified as ordinary because the next trading day was outside the calendar. They remain in the all-date results. Half-year purging also removes a few five-session starts near June reports, detailed in the [report ledger](actual/coverage.csv).

### Why a fallback was necessary

The primary rule used the [previous notice, filing and projection flags](../calibration/README.md) and the existing post windows of +1/+2 for one session and +1 for five. It protected all 300 one-session releases but missed [12 of 1,494 five-session windows](actual/missed.csv) across ten reports. Those forecasts raised release-window error by 0.066% for ETFs and 0.042% for peers, despite exact protection on every flagged window.

For origins with no nearby schedule available at the cutoff, we projected reports at least 60 days old forward by 13 and 52 weeks. We allowed both possible release sessions and expanded the projected start range by ten trading sessions on either side. The existing as-of calendar defines a nearby schedule using a 20-session radius. A narrower five-session buffer also caught all 12 historical misses. Both are exploratory choices informed by known weaknesses in this archive.

The first implementation assigned every projection past June 2026 to the same end position. We corrected the distance calculation and reran all results. The fallback counts weekdays only for the part of a projected distance beyond the available exchange calendar, where future closures are unavailable. The historical target windows, actual reactions and post windows all use official sessions. The [boundary test](../../../tests/test_protected_calibration.py) checks the truncated calendar against an extended weekday grid.

## What the alternatives showed

All entries below are all-date Fisher-z MSE reductions in percent, using the main weighting rules. The [score tables](scores_z.csv) also include each alternative under 126-session, 252-session and combined volatility weights.

| Calibration choice | One ETF | One peers | Five ETF | Five peers |
|---|---:|---:|---:|---:|
| Unrestricted adaptation (`full`) | 0.442 | 0.120 | 1.125 | 0.259 |
| Lock only earnings coefficients (`freeze`) | 0.491 | 0.154 | 0.927 | 0.043 |
| Protect existing calendar and post windows (`guard`) | 0.482 | 0.128 | 1.029 | 0.298 |
| Same switch, estimate on ordinary history only (`quiet_fit`) | 0.453 | 0.089 | 0.881 | 0.216 |
| Add a five-session projection buffer (`week`) | 0.472 | 0.132 | 0.949 | 0.298 |
| Add a ten-session projection buffer (`buffer`) | 0.468 | 0.133 | 0.921 | 0.274 |
| Ten-session buffer, earlier warning and two post starts (`extended`) | **0.445** | **0.120** | **0.905** | **0.273** |
| Apply the buffered rule across the sector (`sector`) | 0.314 | 0.034 | 0.417 | −0.045 |
| Ten-session buffer and release flag only (`release`) | 0.489 | 0.154 | 1.007 | 0.317 |

- **Freezing coefficients fell short.** Unrestricted one-session ETF adaptation raised actual reaction-day error by 3.02% [1.21%, 4.97%], losing all five halves. Locking the earnings terms still raised it by 0.68%. Changes to the reporting-stock adjustment accounted for most of the difference on forecast-time flags. The [coefficient attribution](coefficients/README.md) also shows how adaptive stock and sector levels move the forecast even with every earnings term fixed.
- **Protection has an opportunity cost after earnings.** On five-session forecasts starting on +1, unrestricted weighting cut ETF error by 5.96% [2.35%, 9.50%] and peer error by 2.90% [0.46%, 5.27%]. In 2026 H1 the same adjustments increased error by 2.13% and 3.07%. The extended switch gives up that average gain to preserve every post forecast. On all five-session ETF rows its error was 0.22% higher than unrestricted adaptation. Its one-session ETF error was essentially unchanged versus unrestricted adaptation.
- **Protecting the whole sector was expensive.** The sector rule freezes all six names whenever any member has a buffered flag. The extended company-specific rule improved five-session ETF error by 1.34% on rows with another stock reporting and no own release or usual post flag. Sector-wide protection gave up much of that opportunity.
- **Slower decay is a useful comparison.** With the extended rule, 252-session decay alone gained 0.28% and 0.43% on the two ETF targets. With the narrower existing guard on one session and five-session projection buffer on five sessions it gained 0.30% and 0.44%, winning all five halves. Those narrower versions leave some adjacent days exposed.

## Stability and decision

Both extended ETF rules won four of five halves. One-session ETFs lost 0.13% in 2024 H2. Five-session ETFs gained 2.81% in 2025 H2 but lost 0.39% in 2026 H1. Omitting any single half left positive pooled gains of 0.28–0.58% and 0.45–1.18%, respectively. Each of five non-overlapping start schedules on five-session ETFs gained 0.83–0.99%. Gains depended on sector, with Energy and Industrials strongest and Health Care slightly negative on both horizons.

Keep the extended rule as a **prospective ETF candidate** alongside uniform calibration. Retain the uniform peer forecasts. The primary switch was narrower, and we favor the extended version for its historical coverage. The archive has been used repeatedly for development. The evidence does not establish future coverage, and no model has been promoted.

## Audit and reproduction

All [73,800 forecasts](audit.json) for the reference and unrestricted rules reproduced exactly. Each [calibration fold](training.csv) uses only outcomes that ended before the first forecast date in that half-year. The earliest calibration history begins November 30, 2022, with less complete advance notices before 2024. The support is unchanged across candidates.

- [Summary](summary.csv), [Fisher-z scores](scores_z.csv) and [raw correlation scores](scores_rho.csv) use 100 × (1 − candidate SSE / reference SSE). Each row identifies the weight rule and arm. Reference `anchor_joint` is the uniform direct forecast. Reference `full` is unrestricted adaptation with identical weights. Bias is prediction minus observation.
- `ordinary` and `protected` use the original forecast-time flags. `actual_event`, `actual_post` and `actual_ordinary` use realized dates with the original post durations. `near` and `outside` are the extended evaluation windows used in the main table above. `outside_sector` further excludes concurrent peer reports. See [forecast changes](coverage.csv) and [sensitivity results](sensitivity.csv).
- Pointwise 95% intervals resample 2,000 paired ten-date blocks within halves, keeping stocks together, overlapping targets in sequence and dates with zero subset rows on the grid. The tables include 20-date sensitivity, four-target Bonferroni intervals for a fixed comparison, and simultaneous intervals over arms and weighting rules within a given target, subset, reference and scale. These checks condition on the fitted forecasts. They cannot adjust for all prior model and data choices.

From the repository root with the archived [adaptive forecasts](../regimes/adaptive/README.md) available, run the following. The first two scripts produce forecasts. Realized event labels enter the last two scripts for scoring only.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.protected_coefficients
.\.venv-training\Scripts\python.exe -m scripts.protected_calibration
.\.venv-training\Scripts\python.exe -m scripts.protected_actual
.\.venv-training\Scripts\python.exe -m scripts.protected_scores
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_protected*.py'
```
