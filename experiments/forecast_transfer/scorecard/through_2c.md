# Correlation forecast shortlist through experiment 2C

**My validation picks are the overnight correction at one session and the overnight correction plus a blend driven by lagged market conditions at five sessions.** The one-session choice favors a direct improvement on each target with limited complexity. At five sessions the preferred version wins all four test halves, every staggered starting offset, and both jump and ordinary dates against the partially pooled benchmark. Keep the fixed 25% blend and the earlier risk-weighted alternatives in contention.

## Matched comparisons

These are **total percentage reductions in Fisher-z MSE against the registered quantitative models** on the same 30 stocks from July 2024 through June 2026. We scored 501 one-session dates and 485 five-session starts. The five-session models exclude outcomes crossing half-year boundaries. The reference excludes the optional news overlay. Percentages are calculated from the actual predictions, so do not add rows together.

| Saved forecast | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Earlier fully pooled research model | 3.37% | 3.93% | 13.23% | 16.08% |
| Tuned 75% pooled, 25% industry benchmark | 3.79% | 4.49% | 13.60% | 16.32% |
| Overnight correction | **3.96%** | **4.69%** | 13.77% | 16.53% |
| Reduced SPY path and local corrections | 4.01% | 4.72% | 13.96% | 16.75% |
| Overnight plus blend driven by the primary jump score | 3.96% | 4.71% | 13.94% | 16.73% |
| Overnight plus blend driven by lagged conditions | 3.96% | 4.71% | **13.99%** | **16.79%** |
| Overnight plus fixed 25% extended-model weight | 3.99% | 4.73% | 13.98% | 16.79% |
| Overnight plus fixed 50% extended-model weight | 4.00% | 4.75% | 13.99% | 16.86% |
| Risk and recency weighting with separate error half-lives | 4.23% | 4.57% | 13.35% | 15.93% |
| Hard risk threshold with daily calibration, 63-session half-life | 4.17% | 4.69% | 14.32% | 16.70% |
| Hard risk threshold with daily calibration, 252-session half-life | 3.94% | 4.90% | 14.07% | 16.74% |
| Smooth risk weighting with daily calibration, 252-session half-life | 3.92% | 4.88% | 14.05% | 16.66% |

## How to choose among them

The highest point estimates all have incremental 95% intervals that include zero against the tuned benchmark. The four validation picks have positive pointwise intervals against that benchmark. The comparison uses the same archive that informed model selection. Treat the differences as a shortlist for further testing, with no change to the [registry](../../../models/active/README.md).

| Forecast | Main competitor | Why keep both |
|---|---|---|
| One ETF | Joint risk and recency weighting with market, sector and company error half-lives of 21, 63 and 252 sessions | Lowest mean error in this comparison. It improved only two halves and raised jump error 2.56% against the tuned benchmark. |
| One LOO | Hard risk threshold and 252-session calibration | Lower mean error than the overnight choice. It improved jump and ordinary dates, but its incremental interval spans zero. Smooth risk weighting with the same calibration is close. |
| Five ETF | Hard risk threshold and 63-session calibration | Strongest ordinary-date result. The gain on jumps was only 0.04% versus 2.48% for the lag-driven blend. The 252-session alternative is more consistent across halves. |
| Five LOO | Fixed 50% extended-model weight plus overnight correction | Highest mean gain. The lag-driven weight was stronger after excluding 2025 H1. The simpler fixed 25% version essentially ties the lag-driven result overall. |

The risk-weighted training models from [1D](../adaptation/README.md) are separate alternatives to the [overnight and blending models](../shocks/README.md). A combined training, daily calibration and new overnight procedure has yet to be evaluated. The 25% industry share is a weight inside the original model. The later 25% or 50% extended-model share is a separate blend of completed forecasts. The six semiconductor forecasts receive the new overnight correction but keep the original training history. The [2013 archive](../extension/README.md) supplies the other four industries with roughly three more years of eligible training dates.

## Reproduction

Run `.venv-training\Scripts\python.exe -m scripts.forecast_shortlist` from the project root. The [script](../../../scripts/forecast_shortlist.py) checks stock keys, targets, dates, tuned forecasts and 8,744 protected earnings predictions, then scores saved forecasts without refitting. The [full table](through_2c.csv) has both reference choices, Fisher-z and raw errors, paired block intervals, half-years and jump and non-jump subsets. All 96 overlapping benchmark comparisons match the individual studies at their saved precision.

In row order, the model keys are pooled, benchmark, combined, path_local, both, prior_only, fixed25, fixed50, joint_split, match_online63, match_online252 and smooth_online252. The table also contains smooth and online63 controls. The registered comparison uses each target's original quantitative forecast. The benchmark comparison isolates the incremental change from the research model before 1D. The CSV's jump, nonjump and omit_2025H1 columns always use the reference on that row.
