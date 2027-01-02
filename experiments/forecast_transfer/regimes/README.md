# Experiment 3 • market conditions and calibration history

**Keep the direct forecasts and test recency weighting prospectively for the ETFs.** Adding market and sector predictors to the forecast correction gave no dependable improvement. Giving more weight to recent calibration errors helped both ETF horizons. The two peer results remain inconclusive on our primary metric.

## Results

Percentage reduction in Fisher-z MSE against the same direct model with uniform historical weights and joint controls. Positive values indicate lower error. The first column is the [planned primary test](PLAN.md). The other rules are exploratory. Brackets show paired pointwise 95% intervals.

| Target | Continuous predictors | High-state flags | 252-session half-life | 126-session half-life plus volatility similarity |
|---|---:|---:|---:|---:|
| [One session, ETF](t1_etf/scores.csv) | −0.50% | 0.14% | 0.29% | 0.48% [0.21%, 0.73%] |
| [One session, peers](t1_loo/scores.csv) | −0.85% | 0.002% | 0.08% | 0.12% [−0.11%, 0.33%] |
| [Five sessions, ETF](t2_etf/scores.csv) | −0.30% | −0.006% | 0.53% | 1.13% [0.51%, 1.72%] |
| [Five sessions, peers](t2_loo/scores.csv) | 0.32% | 0.05% | 0.13% | 0.26% [−0.38%, 0.87%] |

The [continuous model](../../../scripts/forecast_regimes.py) estimated 16 additional coefficients with ridge shrinkage. It used [prior market and sector correlations](history/README.md), changes between five and 21 sessions, dispersion, the leading eigenvalue share, VIX, relative volatility and stock-specific movement. The earnings, company and sector terms were unpenalized. Thresholds used the top fifth of the training distribution. Other fits varied shrinkage, added interactions, used premarket observations or isolated groups of features. Neither delaying the continuous signals by 20 sessions nor rotating local inputs to a different sector revealed a reliable advantage for the correctly timed and assigned signals.

The [weighting tests](adaptive/README.md) left the predictors unchanged. They refitted the joint correction with exponentially declining historical weights, with weights based on proximity to current lagged VIX and median realized volatility, or with both. Against uniform weighting the combined rule still had positive simultaneous intervals across 21 regime and weighting alternatives per target, 0.10% to 0.87% on one-session ETFs and 0.21% to 2.04% on five-session ETFs. This adjustment excludes the earlier model search.

## Robustness and limitations

- **Five-session ETF.** The combined rule won three of five halves. Its gain fell to 0.55% when 2025 H2 was omitted and it lost 0.78% in 2026 H1. A 252-session half-life alone won every half and gained 0.53% [0.25%, 0.83%] overall. In a follow-up paired comparison the combined rule gained 0.59% [0.18%, 0.98%] over that simpler rule. This advantage fell to 0.22% without 2025 H2 and reversed to −1.02% in 2026 H1. Across five [non-overlapping start schedules](../nonoverlapping.csv), gains against uniform weights ranged from 1.03% to 1.28% for the combined rule and 0.50% to 0.60% for the slower decay.
- **One-session ETF.** A 126-session half-life alone gained 0.44% [0.22%, 0.64%]. Volatility similarity added only 0.04% [−0.07%, 0.14%] over that. Among the 360 earnings-flagged forecasts, the 126-session and combined rules raised error by 2.94% and 3.14%, respectively. Those small subsets warrant separate monitoring.
- **Peers.** On one-session peers the combined rule did reduce raw correlation MSE by 0.57% [0.32%, 0.81%]. The corresponding Fisher-z gain changed sign when either of the last two halves was excluded. Keep the direct reference for each peer target pending new data.

See the [paired scores](../scores.csv) and [subset results](../subsets.csv) for comparisons on identical rows. Omission tests remove observations from scoring only. The historical forecasts and their training data remain fixed.
