# Experiment 1B.1 — training on 50 stocks and forecasting the original 30

**Keep the six-stock, 75% pooled / 25% industry blend as the research reference.** Adding 20 training stocks produced small one-session improvements concentrated in 2025 H1. Neither five-session forecast improved on the primary measure. Independent industry models still had higher aggregate error than the blend on all four targets at ten stocks. This sample gives little reason to expand straight to 15 or 20 stocks per sector.

## Results after all corrections

Positive entries are percentage **reductions in Fisher-z mean squared error** versus the six-stock model with the same fitting procedure. ETF forecasts use the sector fund. LOO forecasts use a fixed equal-weight basket of five peers. The eight-stock column averages losses from two complementary groups. The intervals are pointwise 95% estimates from 2,000 paired resamples of ten-date blocks, keeping all 30 stocks together.

| Forecast | Blend, 8 vs 6 | Blend, 10 vs 6 [95% interval] | Raw correlation MSE, 10 vs 6 | Halves improved | Stocks improved |
|---|---:|---:|---:|---:|---:|
| One session, ETF | +0.084% | **+0.160%** [−0.183, +0.461] | +0.153% | 1/4 | 18/30 |
| One session, LOO | +0.101% | **+0.123%** [−0.128, +0.428] | +0.104% | 2/4 | 19/30 |
| Five sessions, ETF | −0.180% | **−0.203%** [−0.401, −0.017] | −0.203% | 2/4 | 13/30 |
| Five sessions, LOO | −0.035% | **−0.053%** [−0.221, +0.159] | +0.035% | 3/4 | 15/30 |

No ten-stock blend has a clear gain. For five ETF, the ten-stock deterioration is evident with both ten- and twenty-date pointwise intervals and all five non-overlapping starting offsets. Its interval includes zero after accounting for the two expansion sizes or the four targets. Five LOO is effectively flat after corrections and changes sign on raw MSE. [All scores](evidence/scores.csv) include the joint intervals. [Absolute errors](evidence/metrics.csv) include bias, MAE and RMSE.

The matched one-session control is the [1A shallow-tree comparison](../learning/native/README.md). The previous [independently tuned six-stock blend](../industry/README.md) used a larger tree search. Relative to that earlier tuned reference, the gains are just **+0.073% for one ETF and +0.083% for one LOO**, both uncertain. The two five-session references coincide.

### Could more stocks rescue independent models?

Each of the first three columns compares ten with six for the specified model. The last two compare the ten-stock models with one another.

| Forecast | Pooled | 25% industry | Independent | Blend vs pooled at 10 | Blend vs independent at 10 |
|---|---:|---:|---:|---:|---:|
| One ETF | +0.356% | +0.160% | +0.015% | +0.432% | +0.234% |
| One LOO | +0.235% | +0.123% | −0.007% | +0.445% | +0.200% |
| Five ETF | −0.133% | −0.203% | −0.064% | +0.352% | +0.070% |
| Five LOO | +0.077% | −0.053% | +0.649% | +0.154% | +0.682% |

The strongest independent result is five LOO, where the model with ten names gained 0.649% [−0.022, +1.516] versus its six-name counterpart. It still lost 0.740% against the original six-name blend. All four blend-versus-independent pointwise intervals include zero at ten. More names helped in some comparisons but do not establish a general advantage for fully independent training.

### What changed the result?

| Forecast, 25% blend | 10 vs 6 before corrections | 10 vs 6 after corrections, fixed tuning | 8a vs 6 final | 8b vs 6 final | 10 vs 6 final excluding 2025 H1 |
|---|---:|---:|---:|---:|---:|
| One ETF | +0.188% | +0.091% | +0.162% | +0.006% | −0.150% |
| One LOO | +0.129% | +0.015% | +0.139% | +0.064% | −0.069% |
| Five ETF | +0.060% | −0.173% | −0.183% | −0.178% | −0.336% |
| Five LOO | −0.540% | +0.060% | +0.014% | −0.084% | −0.095% |

- The ten-stock ETF and LOO one-session gains in 2025 H1 were 1.038% and 0.678%. Both reverse outside that half. Excluding only April 7 leaves gains of 0.212% and 0.057%. These are exclusions from scoring only.
- Five LOO deteriorated before calibration with both groups of eight and at ten. Re-estimating the error corrections reduced its ten-stock deficit from 0.540% to 0.053%. For five ETF, the small base gain reversed after corrections.
- Holding six-stock tuning choices fixed while refitting on ten makes a modest difference. For five LOO the fixed result is slightly positive. This result alone does not justify switching.

## Where the blend helped and hurt

Final ten versus six, using the same percentage reduction as above. The [segment results](evidence/segments.csv) also cover individual companies, half-year exclusions, earnings and non-overlapping five-session starts.

| Sample | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Energy | +0.284 | −0.416 | +0.109 | −0.195 |
| Financials | +0.079 | +0.190 | −0.038 | −0.486 |
| Health Care | +0.407 | −0.084 | −0.365 | +0.210 |
| Industrials | +0.106 | +0.461 | +0.083 | +0.027 |
| Semiconductors | −0.036 | +0.411 | −0.649 | +0.106 |
| Ordinary, outside protected earnings | +0.179 | +0.138 | −0.256 | −0.067 |
| Protected earnings | 0 | 0 | 0 | 0 |
| Market correlation jumps | −1.093 | +0.831 | −0.188 | +0.324 |
| Other market dates | +0.286 | +0.051 | −0.205 | −0.112 |

All **8,744 protected stock forecasts** are identical by construction. The jump sample has 40 one-session dates and 23 five-session origins, with some overlapping. A jump is an increase of at least 0.15 in average realized market correlation versus the previous five sessions. These are descriptive outcome groups, unavailable at forecast time.

The added stocks sometimes have materially different relationships with the original five peers. On [matched training dates before July 2024](training_profiles.csv), five-session LOO correlations averaged 0.703 for added Financials versus 0.792 for the original six. In Health Care the averages were 0.472 versus 0.575. In Industrials the direction reversed at 0.594 versus 0.517. This suggests testing how heavily to weight additional companies. It does not establish the cause of any one change in forecast error.

### Additional check on stock selection

A separate [ridge comparison](sensitivity/scores.csv) uses the 1A controlled estimator with 25 predictors before calibration. It covers all six pairs of additions per industry equally often over [60 configurations](sensitivity/assignments.csv). The eight-stock blend beat six on 38, 9, 16 and 0 of 60 configurations for one ETF, one LOO, five ETF and five LOO respectively. The repeated combinations share evaluation data and are not independent trials. At ten names the ridge blend changed by −0.013%, −0.116%, −0.655% and −0.406%. [Removing training windows around the unusual January 2023 opens](REPRODUCE.md) changed those four gains by less than 0.05 percentage point each. This check applies to ridge only.

## Scope and data integrity

- Four additions per industry are defined in the [plan](PLAN.md) and [configuration](../../../config/price_expansion.json). They are a retrospective selection of established companies. They supply training and validation labels only. Original sector features, peer definitions, test labels and stock composition remain unchanged. The new names use five original peers per [fixed assignment](core/availability.csv). This answers the training-size question for this cohort. It does not evaluate a nine-peer target, performance on new stocks or a historical index universe.
- [Alpaca SIP prices](prices/coverage.csv) cover 2,637 sessions from January 2016 through June 2026. We obtained 1,366,171 of 1,366,200 expected regular bars. Twenty-nine missing intervals affected 18 stock-days. None were filled. [Historical ticker mapping](REPRODUCE.md) recovered all 27 sessions after the BK to BNY change.
- [Two sessions per year on five original controls](prices/overlap.csv) matched all 2,860 timestamps and volumes. Adjusted prices differ slightly across retrieval dates. The median of the 55 within-sample median absolute return differences was 0.116 basis point. The largest difference was 3.051 basis points. The original archive was kept intact. [Opening reversals](context/README.md) and the change in data vintage limit interpretation of small differences.
- [Core forecasts and lagged inputs](core/README.md) and [context features](context/README.md) were checked on 9,750 original company-dates. The 20 additions produced 39,000 candidate stock-dates before target-specific eligibility checks. Coefficients and tuning use only outcomes complete before each chronological boundary. The first usable labels are from December 2017 after the warm-up. See [training support](training_counts.csv) and [fit summaries](fit_summary.csv).
- The one-session models use Elastic Net and shallow XGBoost. Five-session models use Lasso. The 25% industry weight is applied in Fisher z before adjustment. Each candidate uses its own past errors on the original 30. No earnings calendar was reconstructed for training-only additions. No new news, external LLM inputs or pre-2016 data entered the fits.
- Four historical test halves span July 2024 through June 2026. The original 30 companies supply 501 one-session and 485 five-session dates per target, or **59,160 stock forecasts** per complete comparison. These dates have been used during model development. Trading, the registered models and the reserved 2027 evaluation were left unchanged.

## Decision and reproducibility

Keep the 20 additions available as a separate research panel. Before adding more companies, test reduced weights for the additional rows, selecting weights solely on earlier original-stock validation losses. Include zero and full weight as controls. The main remaining question is whether the added histories help during stress without diluting ordinary-day forecasts.

[Reproduction commands](REPRODUCE.md) · [Scoring definitions](evidence/README.md) · [Verification](verification.json) · Base predictions (`outputs/forecast_transfer/expansion/base`) · Final forecasts (`outputs/forecast_transfer/expansion/final`)
