# Prior regular-session and overnight history

The [builder](../../../scripts/transfer_history.py) produces 26 features for every row of the frozen 30-stock modeling panel. All 18,750 stock-days from January 2024 through June 2026 have complete inputs. [Coverage](coverage.csv) is lower in older training history, particularly for 126-session estimates. The table counts available feature rows before filtering target labels.

- **Regular hours** (`etf_r*`, `loo_r*`). Sum the prior 1, 5, 10, 21, 63 or 126 regular sessions' 15-minute covariance and variance components and normalize once. The 1-, 5- and 21-session values reproduce both benchmarks' archived lag features exactly, including missing entries.
- **Overnight** (`etf_o*`, `loo_o*`). Form log returns from the exact previous regular close to the next regular open. Use the official calendar, including early closes. The ETF return uses its own bars. The peer basket converts the five other stocks' log returns to simple returns, averages them with equal weights and converts the result back to a log return. Compute non-demeaned correlations over the last 5, 10, 21, 63 or 126 completed overnight returns.
- **Prior gap** (`*_stock_gap`, `*_benchmark_gap`). Keep both legs of the most recently completed session's overnight move. A one-observation non-demeaned correlation would contain only sign information for nonzero returns. The gap fields are log returns and stay on their original scale.

All histories end at the preceding exchange session. For a Monday forecast after a normal Friday close, the latest overnight observation spans Thursday close through Friday open. Monday's opening price occurs after the 09:00 ET cutoff. Rolling windows require every observation on the full exchange calendar. A missing scheduled bar at a gap boundary invalidates that leg. Missing daily components invalidate regular windows. Panel filtering happens after rolling.

[Audit](audit.json) records input hashes, official-session alignment and overlap checks. Run from the repository root with the local bar archive and frozen panels available.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.transfer_history
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_transfer_history.py'
```

The local output is `outputs/forecast_transfer/history.parquet`. The keys are `forecast_date`, `stock` and `sector`.
