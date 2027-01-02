# Daily updates from mature forecast errors

The 63-session average helped both one-session targets. Five-session errors showed a different pattern. A follow-up that lets local errors reverse direction while the average error persists improved both five-session forecasts. All comparisons use the [previous protected ETF and equally weighted peer forecasts](../../protected/README.md) from January 2024 through June 2026.

## Matched comparisons

Each number is the percentage reduction in pooled Fisher-z mean squared error across all dates. Positive values mean lower error. Every forecast remains unchanged on the company's extended earnings window, during the initial training period and where the required prior observation is unavailable.

| Update | One ETF | One peers | Five ETF | Five peers |
|---|---:|---:|---:|---:|
| 63 sessions, common mean | 0.082 | 0.119 | −0.098 | −0.181 |
| Add sector departure | 0.140 | 0.208 | −0.125 | −0.157 |
| Add stock departure, primary | 0.204 | 0.260 | −0.029 | −0.083 |
| Shorten half-life to 21 sessions | 0.276 | 0.296 | −0.110 | −0.466 |
| Delay primary by 20 sessions | 0.155 | 0.243 | −0.086 | 0.023 |
| Exploratory local reversal with common persistence | −0.078 | −0.229 | 0.594 | 0.815 |
| Exploratory local reversal alone | −0.211 | −0.289 | 0.191 | 0.571 |
| Delay reversal with common persistence by 20 sessions | −0.561 | −0.484 | −0.951 | −0.607 |

The slow update on one-session peers still helped after delaying historical errors by 20 more sessions. This limits evidence that timing is important for that correction. For five-session targets, on the dates when both versions had exact prior observations, the immediate reversal with common persistence beat its delayed comparison by 1.85% on ETFs and 1.73% on peers. These follow-ups were motivated by inspecting this same sample, so they need fresh dates for confirmation.

## Rules and timing

Use only forecast errors whose entire target period ended before the current forecast date. Update at the start of every exchange session. The 63 prior completed forecast dates required for initialization put the first live corrections on April 3, 2024 for one session and April 9 for five sessions. Overlapping five-session targets still count as separate observations, so the number of independent observations is smaller.

- For `upd_hier`, use realized minus forecast z on earlier rows outside extended protection. Form averages with a 63-session exponential half-life using the end session of each observation. Add 35% of the overall average, 25% of the sector departure from that average and 15% of the stock departure from that sector. Means are weighted over eligible stock observations. If a group has no usable history its departure is zero. `upd_market` and `upd_sector` stop after the first and second terms. `upd_fast` uses 21 sessions. `upd_stale` delays the original 63-session rule by 20 sessions.
- For `upd_reversal`, define prior signed bias as forecast minus realized z, using all 30 names from the same horizon ending at yesterday's close. Subtract 10% of average bias, then add 10% of the sector departure and 10% of the stock departure. These last two terms together are 10% of stock bias relative to the overall average. `upd_reverse_local` omits the common term. `upd_reverse_stale` uses the entire rule with the outcome ending 21 sessions earlier. Each variant requires the exact historical end session. It skips gaps near half-year boundaries. The live rule has eligible observations on 562 of 625 one-session dates and 522 of 605 five-session dates.
- The current forecast remains untouched whenever its as-of extended earnings flag is set, including the reversal variants. All adjustments are computed from the earlier baseline forecasts and never fed back into future residuals.

[Daily availability](history.csv) gives the latest eligible outcome and the exact-session flags. [Score checks](checks.csv) show results on the full sample, unprotected rows and common dates after warmup. The `common_exact` subset also requires both reversal observations. [Audit](audit.json) identifies baseline columns, input hashes and forecast files.

Run from the repository root with the previous protected study's local outputs present.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.residual_updates
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_residual_updates.py'
```

See the [implementation](../../../../scripts/residual_updates.py) and [tests](../../../../tests/test_residual_updates.py).
