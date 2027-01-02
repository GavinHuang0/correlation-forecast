# Realized component histories

The [builder](../../../../scripts/component_history.py) writes 36 predictors on the same 58,500 stock-days as the frozen modeling panel. Each benchmark contributes three components over 1, 5, 10, 21, 63 and 126 previous regular sessions. For example, `loo_cov5`, `loo_var5` and `loo_ref5` are the daily means of realized stock–peer covariance, stock variance and peer variance over the last five complete sessions.

The source is the dense 15-minute component archive used to define daily targets. For each stock we align observations to official exchange sessions, shift by one session, then average all components within each window. A missing source session leaves the window missing. No outcome from the forecast date or later enters the history. The component history is in daily units. The five-session labels are sums. Dividing each component by five leaves the recombined correlation unchanged.

The [audit](audit.json) verifies exact raw correlation reconstruction for every available label on the modeling panel, including 58,308 one-session and 57,438 five-session observations for each benchmark. All six lookbacks per benchmark reproduce the [regular-session history](../../history/README.md) to within 3.4 × 10⁻¹⁶ and retain the same missing rows. The longest window has 11,358 missing histories per feature in the older data. All 18,750 stock-days from January 2024 through June 2026 have complete histories before target filtering.

Run from the repository root after building the regular-session history.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.component_history
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_component_history.py'
```

The local output is `outputs/forecast_transfer/components/history.parquet`. Both the lagged components and the label reconstruction use covariance divided by the square root of the variance product.
