# Experiment 1C — history and universe size in the ridge model

This controlled study uses the 25 transformed predictors and ridge estimator from [1A](../../../learning/README.md), before earnings or calibration adjustments. The [1B.1 cohort](../../../expansion/PLAN.md) supplies four additional training stocks per industry. The 30 original stocks, their target definitions, peer baskets and evaluation dates stay fixed.

## Result

**The wider sample cannot replace the time history.** With ten stocks, expanding from one year to all available history reduced Fisher-z MSE for all four blended forecasts. At five years, adding four companies to each sector gave mixed results. None of the four five-year, ten-name combinations clearly beat the six-name expanding reference on Fisher z.

Each entry is a percentage reduction in Fisher-z MSE for the 75% pooled / 25% industry blend. The first two comparisons hold one dimension fixed. The last comparison changes both dimensions and includes a pointwise 95% interval.

| Forecast | All history vs 1 year at 10 | 10 vs 6 at 5 years | 10 at 5 years vs 6 at all history |
|---|---:|---:|---:|
| One ETF | +2.121% | +0.109% | +0.008% [−0.161, +0.226] |
| One LOO | +1.840% | −0.115% | −0.203% [−0.471, +0.130] |
| Five ETF | +8.528% | +0.432% | +0.365% [−0.235, +1.210] |
| Five LOO | +7.014% | −0.416% | +0.183% [−0.313, +1.003] |

For five ETF, adding four companies improved error by 0.432% with five years and worsened it by 0.655% with all history. The difference between these gains is +1.087 percentage points [0.527, 1.710]. The five-year ten-name result against the six-name expanding reference looked stronger on raw correlation MSE at +0.739% [0.021, 1.611]. This exploratory result is sensitive to the test period. Excluding the first half of 2025, the two positive five-session Fisher-z gains in the last column reverse to −0.207% and −0.568%.

On the 40 one-session and 23 five-session jump origins, moving from six to ten at the same five-year training window increased Fisher-z MSE by 0.838%, 1.268%, 1.040% and 1.142% in table order. The small jump subsets contain related market episodes and support no conclusion about earlier financial crises.

## Checks

All 600 aggregate loss cells were recomputed from stock-level results, including the two eight-stock compositions and their mean. The largest absolute six-stock row difference versus 1A was 1.22 × 10⁻¹². Ten-stock expanding gains and their intervals reproduced 1B.1 within 5.1 × 10⁻¹¹ percentage point. The six unit tests include a direct scikit-learn refit for the first five-session ETF evaluation half at five years. That test independently checks both error scales at all fitted widths when the completed archive is available.

## Design

- Six stocks per industry uses the original names. Each of the two groups of eight includes the same six and a different pair of additions. Ten uses all four additions. The headline eight-stock result averages squared losses from the two groups on each stock-date after conversion to the requested scale. The separate group results are labelled 8a and 8b.
- Each width is fitted with one, two, three and five calendar years of labels and with all eligible labels. All history starts on December 28, 2017. The first forecast half has approximately 6½ years available and the last has approximately eight. The data cannot identify what would happen with a 12- or 20-year training window.
- The last six months of each window serve as validation. The model chooses its penalty on the selected names' validation rows, then refits on training and validation. Every outcome must finish inside its partition. Imputation and scaling use only the applicable fitting rows. Earlier prices remain available to form lagged inputs. Additions can enter only on eligible original industry dates.
- The pooled model fits all industries together. Separate models fit each industry independently. The partial model uses a 75% pooled and 25% industry blend in Fisher z. This compares model training data before further corrections. The resulting metrics should be interpreted separately from the final current-model forecasts.
- Test dates span four half-years from July 2024 through June 2026, for 501 one-session and 485 five-session forecast origins per stock. The test periods were previously used for research. Data end June 2026 and the original eligibility rules restrict inputs and labels to the same historical panel.

## Reading the evidence

The [full grid](grid.csv) reports squared error on Fisher z and raw correlation (rho), plus RMSE and gains versus six stocks. [Paired scores](scores.csv) give percentage reductions in MSE. Positive values mean the model trained with the indicated history and width has lower error than its reference. Each pair uses the same estimator and evaluation rows.

| Family | Comparison |
|---|---|
| width | Eight or ten versus six at a common history |
| composition | Either group of eight versus six at a common history |
| increment | Ten versus mean loss across the two groups of eight |
| history | All eligible history versus one of four rolling windows at a common width |
| joint | A shorter window and the indicated width versus the six-stock all-history baseline |

The [interaction table](interactions.csv) subtracts the all-history width gain from the corresponding short-history width gain. Positive values mean the extra companies help more, or hurt less, with fewer years of labels. Units are percentage points. An interaction can be positive even when neither alternative beats six stocks with all history.

Intervals use 2,000 paired moving-block resamples within half-years with all stocks kept together. Ten-date intervals are primary, with twenty-date intervals for sensitivity. The two widths at a given history and the four shorter histories at a given width also have separate 95% simultaneous bands. These bands do not adjust across all estimators, outcomes and exploratory checks. The [segments](segments.csv) include market-correlation jumps, other dates, sectors, removal of 2025 H1, removal of windows containing April 7, 2025 and non-overlapping five-session offsets. Groups based on realized market outcomes are retrospective.

## Reproduction

Run from the project root with the 1A and 1B.1 data and model archives present.

```powershell
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_weight_history_grid.py'
.\.venv-training\Scripts\python.exe -m scripts.weight_history_grid
```

[The script](../../../../../scripts/weight_history_grid.py) writes [fit dates and sample sizes](fits.csv), [input and output hashes](audit.json) and stock-level losses (`outputs/forecast_transfer/weighting/history/grid`). It checks all six-stock losses row by row against 1A over all five lengths, three models and two scales. For the ten-stock all-history results it checks the 24 gains and their confidence limits against the archived 1B.1 ridge sensitivity study. The latter used a larger set of eight-stock combinations than the present comparison.
