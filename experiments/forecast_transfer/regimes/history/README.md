# Prior common movement across the 30-stock universe

The [history builder](../../../../scripts/regime_history.py) uses adjusted 15-minute regular-session bars from all 30 stocks. Every signal is known at the preceding official close. On a given forecast date, the market summaries use all 30 names and each sector summary uses all six members, including the stock being forecast. These describe the fixed research universe.

Each session starts with the log return from the opening price to the first bar's close. Subsequent intervals use adjacent closes. There are no overnight returns. Every stock uses the exact same official interval timestamps, including early closes. Missing required bars cause the builder to stop.

Over the preceding 5 and 21 exchange dates, the script sums the cross-products of aligned returns and divides by the geometric mean of the corresponding sums of squares. This follows the target's non-demeaned correlation convention. The 30-stock matrix and each six-stock sector submatrix supply three summaries.

- `pc` is the largest eigenvalue divided by matrix trace. Higher values indicate more of the movement is concentrated in one direction.
- `mean` is the average distinct-pair correlation across 435 market pairs or 15 sector pairs.
- `sd` is the population standard deviation of the same off-diagonal correlations.

Column prefixes `m_` and `s_` indicate market and sector. Suffixes 5 and 21 count completed sessions.

The [audit](audit.json) records hashes and coverage. All 727,620 required bars were available across 937 source sessions from October 3, 2022 through June 29, 2026. All 28,110 reconstructed daily stock variances matched the archived daily components within 3.5 × 10⁻¹⁸. The output contains 27,510 rows with all 12 features present. It covers all 917 exchange days from November 1, 2022 through June 30, 2026. This gives exactly 20 prior sessions for a stale comparison on November 30, 2022.

Run from the project root with the price archive available. The output is `outputs/forecast_transfer/regimes/history.parquet`.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.regime_history
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_regime_history.py'
```
