# Four correlation forecasts before the next news study

Use the [frozen v1 forecasts from experiments 4A–4D](../selection/README.md)
for new paired news comparisons. This page records the earlier models.

See the [updated model shortlist through 2C](through_2c.md) for the subsequent
industry, calibration, history and overnight experiments on this same sample.

**The largest improvements are at five sessions.** The pooled Lasso with regular-session history, earnings calibration, past-error corrections and a pre-open adjustment is the most promising five-session specification. Keep the one-session blend and validate the smaller corrections separately.

This comparison scores saved forecasts for all 30 stocks on identical rows within each target from July 2024 through June 2026. The first half of 2024 initializes the recent error corrections. There are 501 one-session and 485 five-session forecast dates per stock. Each five-session forecast begins that day. We exclude starts whose outcomes cross the half-year boundary. ETF means the sector fund. LOO is the equally weighted basket of the other five stocks in the same sector.

## Two starting points

The [registered quantitative models](../../../models/active/README.md) are the starting point for the recent work. Persistence carries forward the previous one or five regular sessions' realized correlation. Each percentage compares pooled mean squared errors on the same dates. Fisher z is the primary scale. The final column transforms the same forecasts back to raw correlation. The [metrics](metrics.csv) also include bias, MAE and RMSE.

| Forecast | Registered model | Registered → candidate z RMSE | z MSE reduction vs registered, 95% interval | z MSE reduction vs persistence | Raw MSE reduction vs registered |
|---|---|---:|---:|---:|---:|
| One ETF | XGBoost | 0.3625 → 0.3563 | **3.37%** [2.33, 4.31] | 44.24% | 5.01% |
| One LOO | XGBoost | 0.3727 → 0.3653 | **3.93%** [2.67, 4.99] | 43.60% | 4.98% |
| Five ETF | Elastic Net / XGBoost | 0.2301 → 0.2143 | **13.23%** [9.93, 16.59] | 37.48% | 16.22% |
| Five LOO | Core-22 Lasso | 0.2474 → 0.2267 | **16.08%** [12.67, 19.43] | 38.73% | 15.66% |

All four candidates improved on the registered model in every half-year and in each sector pooled over the four halves. [Paired intervals](scores.csv) resample ten-date blocks 2,000 times within half-years and keep stocks together. They condition on the fitted models. The same history informed multiple feature and model choices. The registry remains unchanged and 2027 remains reserved.

## What we would validate

All four use Fisher-transformed correlation features, recent regular-session correlations over 1, 5 and 21 sessions and a joint calibration based on company, sector, earnings timing, number of reporting peers and post-earnings effects. Use only information available at 09:00 New York time. Use the previous equally weighted direct forecast on protected earnings windows. The candidate replay matches it exactly on all 8,744 protected rows.

- **One ETF** uses the Elastic Net / XGBoost blend and a 126-session half-life on ordinary-day calibration data. Keep this reference while evaluating faster error updates separately.
- **One LOO** uses the same blend with uniform calibration. Add a 63-session half-life update to market, sector and stock errors, a large premarket gap adjustment estimated from prior gaps and a repeated stock-bias check. Validate the update with and without the gap term because the [stock assignment check](../residuals/gap/README.md) was weak.
- **Five ETF** uses Lasso on the 22 core correlations and three regular-session lags. Apply 126-session decay and volatility similarity weighting on ordinary dates.
- **Five LOO** uses the same Lasso structure with uniform calibration.
- **Both five-session candidates** correct for forecast extremes relative to stock history, VIX, market returns and the most recent completed five-session error. A common error tends to persist while stock deviations tend to reverse. Check for repeated company bias in two disjoint blocks. Finally, apply a common correction based on premarket data through 08:30, mostly the signed and absolute SPY return from the prior close scaled by trailing volatility. On the one-session targets the same final correction raised jump-date errors despite small overall gains.

### Cumulative improvement over registered models

| Stage on identical dates | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Direct fit with earnings and joint controls | 2.87% | 3.52% | 9.47% | 13.45% |
| Protected adaptive calibration on ETFs | 3.37% | 3.52% | 10.26% | 13.45% |
| Selected residual corrections on three targets | 3.37% | 3.93% | 12.47% | 15.30% |
| Final choices, adding pre-open corrections at five sessions | **3.37%** | **3.93%** | **13.23%** | **16.08%** |

Each row measures the entire forecast against the registered one. Adding the percentages would double count the earlier work.

### Which variants had the lowest historical errors?

The [81 residual and jump variants per target](variants.csv) form a retrospective ranking. The 21-session market, sector and stock error update led one ETF at 3.63%. The early price correction plus an alert-triggered combined macro and news adjustment led one LOO at 4.08%. The early block omitting stock breadth and move size led five ETF and five LOO at 13.28% and 16.15%. The latter retained stock coverage, the overnight SPY pair and the absolute 08:15–08:30 SPY move. All four gains here are against registered forecasts. The differences from the validation picks are 0.05–0.27 percentage points. The one-session leaders' incremental intervals span zero. At five sessions the overnight SPY pair alone produced 13.22% and 16.08%, making it a useful simpler comparison.

## What the experiments changed

1. [Model selection](../../quant_training/v2/README.md) covered persistence, HAR and SHAR regressions, OLS, Lasso, Elastic Net, XGBoost, blends and DCC-GARCH. We used expanding time splits and earlier validation periods. The later [refits](../transfer/README.md) compared input sets using the original fold-specific tree parameters, Elastic Net penalties and blend weights. The core Lasso penalty was selected on the previous validation half.
2. [Earnings](../../earnings_calendar/README.md) progressed from historical projections to dated advance evidence covering 300 announcements, including release sessions, filing signals and a fallback for uncertain schedules. We tested 11 post windows. The retained terms cover starts +1 and +2 for one session and +1 for five. The broader [protection window](../protected/README.md) controls when later adjustments are allowed.
3. [Price features](../history/README.md) separated regular trading from overnight history. Aligning inputs with regular-session outcomes and transforming the correlation inputs helped, particularly for linear models. Longer overnight correlation histories added little. The current morning's SPY return is a distinct signal.
4. [Alternative formulations](../README.md) included forecasting covariance and variance separately, enforcing positive-definite matrices, explicit market regimes, different decay rates and volatility weighting. The direct forecasts were more dependable. Broad historical selection sometimes hurt. A separate [raw output adjustment](../residuals/raw/README.md) improved one-day squared error while raising absolute error.
5. [Residual diagnostics](../residuals/README.md) led to the updates above. [Jump experiments](../jumps/README.md) checked macro release times, pre-open prices, news volume and topics, existing FLAN features and alert-triggered changes. The archive lacks verified first prints and consensus estimates. The [news review](../../forecast_review/README.md) found that the old C6 adjustment lost company identity and stale controls often matched it. Local Qwen tests did not establish a reliable forecast advantage.

## Proposed sequence before expanding the LLM work

1. Freeze the four validation candidates. Compare the full 08:30 block against the two overnight SPY inputs and a simple asymmetric response to large declines. Keep separate jump, non-jump, protected and nonoverlapping evaluations.
2. Test pooled, partially pooled and independent industry fits on the same time splits. The previous direct models pooled companies by target. We tested sector offsets, histories, peer counts and sector error updates. There is no archived comparison of five independently trained industry forecasters per target. The DCC comparison fits individual pairs.
3. Begin with LOO. Additional within-sector co-movement accounts for 33.4% and 31.8% of the earlier one- and five-session LOO error second moments. The [decomposition](../residuals/common/README.md) cannot say how much is predictable. With six related stocks per group, first allow sector-specific sensitivities to recent correlation, volatility and overnight returns, shrinking them toward the pooled estimates. Compare with unrestricted separate fits and the original pooled model. Keep earnings logic and tuning budgets comparable.
4. Check stability across sectors, periods, earnings windows and stress episodes. Test numerical macro surprises only if point-in-time first prints and expected values can be obtained. Set aside fresh observations for confirmation. For subsequent news work, preserve company identity, distinguish new information from recaps, retain first-seen timestamps and require improvement over the revised quantitative model and delayed or mismatched news controls.

| [Industry gains vs registered](industries.csv) | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Energy | 2.77% | 4.55% | 17.33% | 21.01% |
| Financials | 2.53% | 3.31% | 14.42% | 22.10% |
| Health Care | 0.57% | 1.58% | 9.58% | 12.73% |
| Industrials | 7.94% | 7.01% | 18.10% | 15.21% |
| Semiconductors | 3.18% | 3.67% | 7.43% | 10.63% |

Run `.venv-training\Scripts\python.exe -m scripts.forecast_scorecard` from the project root to reproduce the tables from the archived forecasts. The [scoring script](../../../scripts/forecast_scorecard.py) checks date and stock keys, outcomes, benchmark predictions and earnings protection. It trains no new models.
