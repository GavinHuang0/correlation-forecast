# Where the four market-data forecasts miss

The clearest weakness is **overprediction on the raw correlation scale**.
The best improvement in the primary Fisher-z metric came from correcting
persistent differences between stocks. Gains in that metric depended heavily
on the sector sample. Leave the registered models unchanged.

## Results

Each gain below is a percentage reduction in pooled MSE relative to the
active model on identical rows. Brackets are paired 95% intervals. The five
folds contain 18,750 rows on 625 dates for T1 and 18,150 on 605 dates for T2.

### Raw correlation

| Target | Active mean error¹ | Active → Taylor RMSE | Taylor gain | Stocks improved | Stock offset gain² |
|---|---:|---:|---:|---:|---:|
| T1 ETF | +0.0489 | 0.2046 → 0.1987 | +5.72 [4.88, 6.85] | 24/30 | +6.33 [5.36, 7.64] |
| T1 LOO | +0.0453 | 0.2251 → 0.2204 | +4.17 [3.10, 5.28] | 19/30 | +5.01 [4.07, 5.87] |
| T2 ETF | +0.0268 | 0.1259 → 0.1232 | +4.26 [2.73, 5.85] | 20/30 | +4.41 [1.41, 7.89] |
| T2 LOO | +0.0125 | 0.1437 → 0.1429 | +1.05 [−0.93, 2.79] | 13/30 | +2.37 [0.50, 3.93] |

¹ Forecast minus realized correlation. ² Post hoc. Stock counts refer to
the Taylor adjustment. A single pooled offset already gains 5.51%, 3.79%,
3.92% and 0.64%, respectively. The intervals compare each correction to the
active model and cannot establish superiority over other corrections.

The Taylor adjustment preserves every within-date stock rank in the sample.
It reduces MSE at the cost of **higher absolute error** on both T1 routes
and T2 LOO. It increases XOM's T2 ETF MSE by 22.37%. Excluding Industrials
from scoring leaves gains of 4.27%, 2.63%, 2.67% and 0.02%. A check on
earlier 2021–2023 tests gives +3.19%, +1.72%, +1.80% and −2.02%, with only
T1 ETF's interval entirely above zero. The stock offset also reversed on
earlier T2 LOO (−3.70%). Prioritize T1 ETF calibration if raw MSE is the
objective. Retain separate z predictions.

### Fisher-z

| Target | Active RMSE | Combined ridge gain | Centered stock offset gain² | Folds improved² | Stocks improved² |
|---|---:|---:|---:|---:|---:|
| T1 ETF | 0.35936 | −0.38 | +0.14 [−0.34, 0.72] | 2/5 | 13/30 |
| T1 LOO | 0.36955 | −0.22 | +0.88 [0.41, 1.17] | 5/5 | 18/30 |
| T2 ETF | 0.22787 | −1.33 | +1.31 [−0.50, 3.13] | 3/5 | 15/30 |
| T2 LOO | 0.24011 | −0.91 | +2.60 [1.37, 3.61] | 5/5 | 13/30 |

² Post hoc centered stock offset. On the earlier tests, the same method
gained 1.03%, 1.02%, 4.46% and 2.86%. On the recent tests T2 LOO's gain
falls to **−0.14% excluding Energy**. Subtracting the sector mean instead
of the overall mean gives +2.73% [1.76, 3.43] and −0.05% excluding Energy.
T1 LOO's centered gain drops to +0.13% excluding Industrials. Exclusions
rescore the same predictions. A broader universe is needed before drawing
conclusions about transfer to other stocks.

The affine, calendar, gap, breadth and combined ridge corrections all raised
pooled z MSE on every target. The active routes nevertheless overpredicted
z by 0.066–0.078 on the roughly 3% of rows with a large relative gap.
Applying the combined correction only on those rows improved pooled MSE
by 0.09%, 0.17%, 0.40% and 0.54%. All four intervals included zero.
Reusing these gaps as a gate was a follow-up prompted by subgroup results.

The date mean and sector-within-date mean together account for 47% to 59%
of squared z errors. For T2 ETF alone, the split is 25.49% date, 28.48%
sector within date and 46.04% stock within sector and date. This is an
accounting identity from observed errors. It does not measure how much of
each component can be forecast. FOMC days did not have larger pooled RMSE
than other days on any route. Only 21 such dates were available.

## Design

Use the four [registered quantitative forecasts](../../../models/active/registry.json)
and cached pre-09:00 inputs through June 2026. First check whether all 13
outer folds reproduce the registered scores and measure changes in sample
coverage. Restrict residual experiments to the five 2024-H1 through 2026-H1
folds so the stocks have a common history of premarket features. For each
fold, refit only on registered out-of-sample errors from 2023 onward whose
target ends precede the test. Leave the active forecasts and trading studies
untouched.

1. Decompose baseline squared error into date, sector within date and
   stock within date-sector components. Check conditional misses on FOMC
   dates and on stock moves of at least two percentage points relative to
   the ETF between the prior close and 09:00.
2. Fit fixed ridge corrections to Fisher-z errors. Compare affine calibration,
   a release/weekday calendar, the size of stock and ETF premarket shocks,
   and cross-sectional measures of common movement and disagreement. Compare
   their combination with a 20-session delayed version. Include the saved
   XGBoost forecasts as separate benchmarks for the two five-day routes.
3. Check whether transforming a conditional mean in Fisher space directly
   with tanh systematically overstates raw correlation. Apply a second-order
   Taylor adjustment using the prior out-of-sample mean squared error.
   Evaluate it as a raw-correlation forecast only.

Report percent MSE reduction versus the matched active route, fold wins and
paired 95% moving-block percentile intervals. Resample ten consecutive dates
within each fold, keep stocks together and pool squared losses over all rows.
These comparisons reuse previously inspected dates. Intervals are marginal
and exploratory, without adjustment for the model search. No result is a
promotion or independent test.

## Implementation and checks

- The registered predictions reproduce all four 13-fold z RMSE values to
  within 1e-12. The earlier sample is unbalanced. For example, 2022-H1
  averaged just 8 stocks per day on T2, versus 30 on every recent date.
  Earlier checks refit on all prior eligible errors starting in 2020 and
  evaluate 2021–2023. These dates also informed model selection.
- Every ridge fit minimizes mean squared error plus 0.1 times the sum of
  squared standardized slopes. Use training medians and scales, an unpenalized
  intercept and the active z forecast. Calendar adds FOMC, scheduled
  pre-open release count and Monday/Friday indicators. Gap adds absolute
  stock-minus-ETF and ETF overnight moves, relative premarket volume and
  missingness flags. Breadth adds the stock's absolute deviation from its
  other sector stocks' mean (at least two available), its missing flag,
  absolute median overnight moves and median absolute deviations across
  sector and universe. Magnitudes use log(1 + absolute percentage points).
  Volume uses log(1 + ratio). The lagged control shifts the added signals
  by 20 sessions on the dense panel before target-end purging.
- Let r = tanh(z forecast) and v be prior mean squared z error. The
  Taylor-adjusted forecast is r − r(1 − r²)v.
  This approximates the conditional mean assuming centered z errors with
  a shared second moment. Raw offsets add the prior mean raw residual
  across all rows or by stock. Raw predictions are bounded to [−1, 1].
- Follow-ups after inspecting the first results include the offset controls,
  earlier-period checks, group exclusions and gap gates. Each stock offset
  adds its own historical mean of actual minus forecast. In z space, compare
  that correction with versions subtracting the market-wide or sector-wide
  historical mean residual. The simple gap control instead adds the prior
  mean residual among large gaps only, with a matching 20-session placebo.
- Bootstrap intervals use 2,000 draws with seed 724. Blocks do not wrap.
  The last block of each fold is trimmed to preserve its date count. The
  intervals condition on fitted forecasts and this universe.

From the project root, using the [quantitative dependencies](../../../requirements-quant.txt)
and the cached inputs identified by [their hashes](inputs.json), run

```powershell
.\.venv-training\Scripts\python.exe -m scripts.forecast_quant_audit
.\.venv-training\Scripts\python.exe -m unittest tests.test_forecast_quant_audit -v
```

The run writes [fold gains and intervals](comparisons.csv), [conditioned errors](diagnostics.csv),
[coverage](coverage.csv), [earlier tests](earlier.csv) and [stock and sector contributions](groups.csv).
Recent predictions and training cutoffs stay local under
`outputs/forecast_review/quant/predictions.parquet`.
