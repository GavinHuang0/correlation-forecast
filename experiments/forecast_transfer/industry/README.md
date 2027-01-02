# Should the five industries share a correlation model?

**Keep most of the weight on the pooled forecast.** Giving each industry 25% of the base forecast reduced final squared error on all four targets. Fitting independently helped Industrials in particular, but large losses in Health Care and Financials make a wholesale split unattractive. The strongest one-session result came from retuning the local models, then blending them with the pooled fit.

This is [experiment 1](PLAN.md) from the [forecast scorecard](../scorecard/README.md). These estimates use historical data already used in development. Trading stayed paused, the registered models are unchanged and the reserved 2027 test remained sealed.

## Headline comparison

All gains are percentage reductions in Fisher-z mean squared error relative to the current pooled research forecast on identical dates. Negative values mean larger errors. ETF uses the stock's sector fund. LOO uses the equal-weighted basket of its other five industry peers. A five-session forecast includes the forecast day.

| Forecast | 25% industry, 95% interval | 50% industry | 100% industry | 25% industry, halves improved | Stocks improved |
|---|---:|---:|---:|---:|---:|
| One ETF | **+0.35%** [0.10, 0.60] | +0.46% | −0.04% | 4/4 | 24/30 |
| One LOO | **+0.38%** [0.15, 0.65] | +0.49% | −0.06% | 4/4 | 25/30 |
| Five ETF | **+0.42%** [0.14, 0.77] | +0.61% | +0.21% | 3/4 | 19/30 |
| Five LOO | **+0.28%** [0.01, 0.58] | +0.21% | −1.11% | 4/4 | 18/30 |

The main comparison fits every local base model on its own six stocks. The one-session models retain the pooled Elastic Net and tree settings and choose their own blend weights. The five-session models choose their own Lasso penalty. A 25% blend combines 75% pooled and 25% industry predictions in Fisher space **before** recalibration. The percentages refer to the base forecast. All variants share the subsequent adjustment rules and use their own earlier errors.

**Fully independent tuning.** In a second one-session run, each industry also chose its Elastic Net settings, tree configuration and stopping iteration on its own validation half. The separate models improved ETF by 0.10% and LOO by 0.53%. Both pointwise intervals included zero. With 25% weight on these independently tuned models, gains reached **0.44% [0.17, 0.72] and 0.57% [0.43, 0.82]**. Both blends won every half and every industry in aggregate. The five-session main fits already tune independently. See [base training](base/README.md) and [tuning comparisons](scores.csv).

The 25% main blend reduced raw-correlation MSE by 0.41%, 0.43%, 0.49% and 0.30%, respectively. Relative to the older [registered quantitative models](../../../models/active/README.md), total Fisher-z MSE reductions moved from 3.37%, 3.93%, 13.23% and 16.08% to **3.71%, 4.30%, 13.60% and 16.32%**. These figures were scored directly rather than added across stages.

## Where industry models help

Each cell gives the **25% blend / 100% industry** improvement over the pooled model in percent. All five industries have six stocks. The [industry table](by_industry.csv) includes absolute RMSE and the fully retuned one-session comparisons.

| Industry | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Energy | +0.33 / −0.04 | +0.16 / −0.58 | +0.07 / −1.14 | +0.002 / −1.07 |
| Financials | +0.74 / +0.96 | +0.58 / +0.43 | +0.45 / +0.55 | −0.06 / −6.30 |
| Health Care | −0.05 / −1.73 | +0.23 / −1.33 | −0.62 / −4.65 | −0.15 / −2.50 |
| Industrials | +0.58 / +1.02 | +0.63 / +1.24 | +1.18 / +3.72 | +0.71 / +1.31 |
| Semiconductors | +0.18 / −0.35 | +0.33 / +0.08 | +0.79 / +1.64 | +0.72 / +1.83 |

The clearest contrast is five-session ETF. The independent fit gained 3.72% for Industrials and lost 4.65% for Health Care. Both differences remain visible after adjusting for the ten industry comparisons on this target. On five-session LOO, the adjusted interval for Financials spans −13.56% to +0.97%. The sample is too small to recommend fixing a different weight for each industry based on this table.

We also chose one of 0%, 25%, 50% and 100% local weight at each half-year boundary using earlier unprotected forecast errors only. A separate choice per industry gained 0.43%, 0.33%, 0.61% and 0.27% versus pooling. Against choosing a common weight from the same past data, only the five-session ETF pointwise interval excluded zero. The automated choice lost five-session LOO accuracy on the raw scale. See [past choices](choices.csv).

## Why the result changes after calibration

| Stage, measured against its own pooled counterpart | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Independent base, before calibration | +0.34% | +0.30% | +2.84% | +2.56% |
| Independent base after calibration and earnings protection | −0.04% | −0.20% | +1.44% | +0.04% |
| Independent base after all corrections | −0.04% | −0.06% | +0.21% | −1.11% |
| 25% blend, before calibration | +0.51% | +0.54% | +1.30% | +1.46% |
| 25% blend after calibration and earnings protection | +0.35% | +0.39% | +0.85% | +0.71% |
| 25% blend after all corrections | +0.35% | +0.38% | +0.42% | +0.28% |

The original five-session fits benefit substantially from specialization before calibration. Much of that advantage disappears once the pooled model can use the existing sector and company offsets, reporting-peer counts, past forecast errors and pre-open adjustment. The blend keeps some local information with less exposure to unstable local fits.

**Does the grouping matter?** In a [follow-up](FOLLOWUP.md), three balanced partitions mixed unrelated industries in groups of six. Each kept the same ETF and LOO labels. The 25% real-industry blend beat every mixed partition on every target. Compared with the mean mixed-group loss, the gains were 0.30%, 0.40%, 0.27% and 0.45%. The [control results](control_scores.csv) support a role for industry membership. Three partitions cannot establish how rare the result would be under arbitrary assignments.

## Other approaches to partial pooling

- [Shared ridge with industry coefficients](ridge/README.md) used the same 25 correlation inputs across all targets. Industry-specific intercepts and slopes were penalized toward a shared fit. Relative to pooled ridge, the joint fit gained 0.22%, 0.19%, 0.15% and −0.03%. Independent ridge gained −0.05%, +0.17%, −1.59% and −1.55%. Relative to the current scorecard, joint ridge lost about 2% on both one-session targets. Five-session ETF gained 0.73%, although pooled ridge already gained 0.58%. The evidence for the extra industry coefficients is weak.
- [Additional industry corrections](slopes/README.md) held the scorecard fixed and estimated new error regressions with common, partly shared or independent coefficients. On 44,040 forecasts beginning January 2025, partial pooling beat independent corrections on all four targets. Neither was a consistent improvement over the current models. Independent corrections increased five-session LOO error by 2.33%.

## Risk and decision

- **Jumps remain a weakness.** Using the [previous definition](../jumps/README.md) of a 0.15 rise in mean pairwise correlation, the primary 25% blend raised one-session ETF and LOO errors by 1.10% and 0.78% across 40 jump dates. Independent fits raised them by 5.82% and 4.50%. The fully retuned 25% blends raised ETF error by 0.95% and lowered LOO error by 0.03%. At five sessions, the main blend changed error by less than 0.05% on 23 jump starts. These are realized subgroups, unavailable when forecasting.
- **Sensitivity.** All four main blends retained positive gains when omitting any single industry, 2025 H1, or windows covering April 7, 2025. Every staggered five-session schedule gained, from 0.30% to 0.51% for ETF and 0.17% to 0.46% for LOO. The separate five-session LOO fit lost on every offset. [Segment results](segments.csv) include biases, industry omissions, jump dates and ordinary dates.
- **Next validation.** Keep pooling as the reference. Carry the fixed 25% blend at both horizons, with fully local validation tuning as the preferred one-session challenger. On five-session ETF keep the 50% blend as a secondary check. The one-session ETF jump tradeoff needs particular attention in the planned overnight-shock experiments. Avoid switching industries independently based on the same evaluation data.

## Evaluation and reproducibility

The [fit logs](base/README.md) cover eight expanding half-year tests from 2022 H2 through 2026 H1, using only completed prior labels. Early validation coverage is sparse in four industries for the first warm-up fold. Calibration history begins November 30, 2022. The 2024 H1 forecasts initialize the subsequent corrections and selection. The main scorecard period is July 2024 through June 2026 with 501 one-session and 485 five-session origins per stock. The forecast cutoff is 09:00 New York time. No five-session label crosses a half-year boundary.

[Replaying the pooled models](replay.json) matched the scorecard within 4.45 × 10⁻¹⁶ Fisher z. [Verification](verified.json) covered all 59,160 rows. All 8,744 protected earnings forecasts stayed identical across the final candidates. Pure base-fit comparisons are separately labeled `raw_`. Here `raw_` means before calibration. The `rho` scale always means raw correlations. Models prefixed `cal_` include calibration and protection, before later residual corrections.

[Paired scores](scores.csv) and [absolute metrics](metrics.csv) retain all stocks from each date together. The pointwise 95% intervals use 2,000 paired ten-date block draws within half-years, with twenty-date checks. In [adjusted intervals](intervals.csv), the overall main family uses Bonferroni correction over eight comparisons. The 25% gains for one-session LOO and five-session ETF remain above zero. The others include zero. Sector bands use a simultaneous maximum standardized deviation over ten comparisons within each target and family. None of these intervals cover all earlier research choices or replace independent validation.

Run the scripts from the repository root with the original inputs and previous scorecard outputs present. All files are local. The forecast archive (`outputs/forecast_transfer/industry`) includes per-row predictions.

```powershell
foreach ($stage in 'base','ridge','forecasts','evidence','slopes','placebo','control','verify') {
    .\.venv-training\Scripts\python.exe -m "scripts.industry_$stage"
    if ($LASTEXITCODE -ne 0) { throw "Industry study failed at $stage" }
}
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_industry*.py'
```
