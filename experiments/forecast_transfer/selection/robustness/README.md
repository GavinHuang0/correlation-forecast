# 4C. Robustness of the quantitative forecasts

**The four selected forecasts improved on the 2C models overall, including after omitting any single validation half, industry, stock, date or jump episode.** Their ability to anticipate jumps remains uncertain. Excluding the spring 2025 shock reverses three of four gains on jump dates. Raw correlation error also rises on jump dates in three cases.

[Selection plan](../PLAN.md) · [Candidate screen](../screen.csv) · [All subgroups](segments.csv) · [Summary and omissions](summary.csv) · [Jump episodes](episodes.csv) · [Input and output hashes](audit.json)

## Where the gains came from

Gains are percentage reductions in pooled Fisher-z mean squared error against the [previous 2C choice](../../scorecard/through_2c.md). Positive values favor the new forecast. ETF refers to the industry fund and LOO to the other five industry stocks. The four columns use mix_three, hy_path252, mix_four and hy_path252 respectively.

| Subset | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| All | +0.188% | +0.472% | +0.566% | +0.440% |
| Outside protected earnings windows | +0.210% | +0.530% | +0.714% | +0.561% |
| Previous VIX below 15 | +0.153% | +0.545% | +1.440% | +0.447% |
| Previous VIX from 15 to below 25 | +0.167% | +0.145% | +0.417% | +0.220% |
| Previous VIX at least 25 | +0.458% | +3.781% | +0.780% | +2.114% |
| Non-jump dates | +0.169% | +0.383% | +0.643% | +0.199% |
| Jump dates | +0.373% | +1.343% | +0.042% | +2.013% |
| Jump dates outside spring 2025 shock | +0.165% | −0.978% | −2.695% | −1.753% |
| All dates outside spring 2025 shock | +0.167% | +0.227% | +0.462% | +0.010% |
| Jump episodes weighted equally | +0.241% | +0.434% | −0.586% | +0.542% |

The spring exclusions in this table remove every forecast window intersecting March 24 through April 11, 2025. They leave 486 one-session and 466 five-session starts, including 36 and 16 jumps respectively. The five-session LOO gain falls to 0.010% in Fisher z but retains a 0.301% gain on the raw scale. The reduced SPY path with the lagged blend (path_lag) gained less overall on five-session LOO (+0.252%) but retained +0.132% outside the spring window and improved all five industries and all five offsets.

Each horizon had only 38 high-VIX dates. Both lagged volatility regimes, defined by the previous five sessions' mean median stock variance exceeding or falling below the 21-session reference, showed improvements for every choice. The 8,744 protected rows, including the earnings announcement, post-release dates and surrounding guard, had exactly unchanged forecasts across all candidates.

## Concentration by time and industry

| Check | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Half-years improved | 4/4 | 3/4 | 4/4 | 4/4 |
| Industries improved | 4/5 | 5/5 | 5/5 | 3/5 |
| Stocks improved | 19/30 | 23/30 | 22/30 | 17/30 |
| Non-overlapping five-session offsets improved | — | — | 5/5 | 4/5 |
| Minimum gain omitting one half | +0.089% | +0.208% | +0.416% | +0.271% |
| Minimum gain omitting one industry | +0.144% | +0.388% | +0.463% | +0.305% |
| Minimum gain omitting one stock | +0.174% | +0.431% | +0.505% | +0.361% |
| Minimum gain omitting one date | +0.162% | +0.311% | +0.536% | +0.343% |
| Minimum gain omitting windows touching one jump episode | +0.162% | +0.289% | +0.464% | +0.013% |

One-session ETF lost 0.036% in Financials. Five-session LOO lost 0.198% there and 0.023% in Energy, while gaining 0.804% in Health Care, 0.625% in Industrials and 0.810% in Semiconductors. Its worst individual result was BAC at −1.323%. One-session LOO had a weaker second half of 2024 (−0.363%). All five-session offsets contain non-overlapping starts within each offset. The five offsets share underlying sessions with one another.

## Why jump performance needs further work

The market label compares mean realized correlation over all 435 pairs against the prior five sessions. A rise of at least 0.15 defines a jump. We observed 40 one-session jumps in 38 episodes and 23 five-session positive starts in eight episodes. Nine one-session starts and six five-session starts reached 0.25. Five of the six extreme five-session starts belonged to the same episode ending April 11, 2025.

| Jump dates only | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Raw correlation MSE gain | +0.325% | −1.697% | −1.236% | −0.444% |
| Previous raw bias | −0.0443 | −0.0544 | −0.0799 | −0.0964 |
| Selected raw bias | −0.0437 | −0.0542 | −0.0811 | −0.0974 |
| Episodes improved on Fisher z | 19/38 | 17/38 | 3/8 | 4/8 |

All four forecasts still underestimate correlations during jumps. The Fisher transformation gives errors near the correlation limits more weight. The raw-scale reversals and sensitivity to a single episode make a claim of better jump forecasting premature. These outcomes and retrospective episode labels are evaluation diagnostics only.

## Reading and reproducing the files

* [segments.csv](segments.csv) covers 119 one-session and 124 five-session cohorts per series. The gain column uses current, the 2C choice. The vs_registered column uses the original quantitative forecast. Bias is prediction minus outcome. The z and rho scales use Fisher-transformed and raw correlations, respectively. The standard ex_spring exclusion drops only starts inside the shock period. The stricter ex_spring_windows also removes earlier starts overlapping the period.
* [summary.csv](summary.csv) gives the count of winning subgroups and the smallest aggregate gain after separately omitting each group. Ties do not count as wins. The episode_balanced entry compares the means of episode-level MSEs with equal weight per episode.
* [episodes.csv](episodes.csv) groups contiguous or overlapping jump outcomes using the existing [stress labels](../../../../scripts/adapt_stress_market.py). The omit column removes an episode's positive starts. The other_jumps column scores only the remaining jumps. The omit_windows column excludes every target window overlapping the episode. Omissions affect scoring only and keep the historical fits fixed.
* Results describe July 2024 through June 2026 on the reused validation sample. The [script](../../../../scripts/selection_robustness.py) aligns each panel against earlier forecasts and labels, checks earnings protection, and compares subtraction-based omissions with direct rescoring. It reads saved forecasts and market classifications without fitting. After the selection panel exists, run the following from the project root.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.selection_robustness
.\.venv-training\Scripts\python.exe -m unittest tests.test_selection_robustness
~~~
