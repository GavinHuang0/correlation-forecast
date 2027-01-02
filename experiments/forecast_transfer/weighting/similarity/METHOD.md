# Experiment 1B.3 — weighting by historical similarity

The [ranking rule](../../../../scripts/weight_similarity.py) asks whether distributing a fixed amount of training weight toward companies that historically behaved like the original six improves forecasts. The comparison is with an equal half weight for each addition.

Within each industry, forecast target and half-year fit, take only the [purged training rows](../../../../scripts/expansion_fit.py) before validation. A date contributes only if all six original and four added stocks have complete labels for the same horizon. This common-date restriction applies to measuring similarity. The forecast fits retain their eligible training dates. Weights remain fixed during validation and refitting. No later outcomes enter the ranking.

## Distance

All calculations use realized Fisher-z labels. Compare each additional stock with its industry using three distances between zero and one.

| Component | Calculation |
|---|---|
| Co-movement | Compute Spearman correlation with the date-by-date median of the original six. The distance is half of one minus this correlation. Average tied ranks and use correlation zero when either series is constant. |
| Typical level | Take the absolute difference between the stock's median and the median of the six original stock medians. Divide by that difference plus the median of the six original interquartile ranges. |
| Dispersion | Take the absolute difference between the stock's interquartile range and the median of the six original interquartile ranges. Divide by their sum. |

A zero denominator gives zero distance for level or dispersion. Average the three components with equal weights. Rank from smallest to largest distance and break exact ties alphabetically by ticker. Medians, ranks and interquartile ranges limit the impact of isolated outliers.

## Weights per eligible stock row

| Rule | Most similar | 2nd | 3rd | Least similar |
|---|---:|---:|---:|---:|
| Uniform half weight | 0.5 | 0.5 | 0.5 | 0.5 |
| Closest two (`near`) | 1 | 1 | 0 | 0 |
| Gradual ranking (`rank`) | 0.875 | 0.625 | 0.375 | 0.125 |

Each original name retains unit weight. Each rule adds two units of nominal weight per industry when all four additions are available. Actual total weights can differ slightly because of missing observations. Ranks measure similarity of historical correlation outcomes, which does not guarantee similarity of forecasting errors or of model coefficients.

[Synthetic tests](../../../../tests/test_weight_similarity.py) check the cutoff, missing-date handling, score components, weight totals, deterministic ties, horizon alignment and separation of industries.
