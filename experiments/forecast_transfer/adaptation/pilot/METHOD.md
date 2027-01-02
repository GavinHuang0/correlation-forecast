# 1F pilot design

## Price source

This private pilot uses [pinned monthly Parquet files](https://huggingface.co/datasets/Ashutosh53/OHLCV-1m/tree/c3caa828b462249015462ef9a13f20271fe1b873/data). The [reader](../../../../scripts/adapt_pilot_fetch.py) scans compressed ticker columns and reads timestamp, open and close columns only for groups containing the 12 original Financials and Industrials stocks or their two funds. It uses no credentials. The [transfer log](transfer.csv) counts requested byte ranges including retry reservations. Only quarter-hour bars for these symbols are cached in local outputs (`outputs/forecast_transfer/adaptation/pilot`). No external quotes or raw bars are included in the research reports.

The [previous timestamp census](../../weighting/history/SOURCES.md) suggested these industries could support unchanged peer groups. This is a retrospective survivor cohort. Historical sector membership and permanent security identifiers have not been independently verified. Nothing in these estimates extends to untested firms or dates.

Convert UTC minute starts to New York local time. Keep regular-session bars starting at 09:30, with a 16:00 close or 13:00 on shortened days. See the [2008 trading calendar](https://marketcalendars.com/markets/nyse?year=2008) and NYSE notices for [2015](https://ir.theice.com/press/news-details/2013/NYSE-Euronext-Announces-2015-Holiday-Calendar-and-Early-Closings/default.aspx) and [2016](https://ir.theice.com/press/news-details/2014/NYSE-Group-2016-Holiday-Calendar-and-Early-Closings/default.aspx). Use the first observed open and last observed close per 15-minute bin. Use the first interval's open-to-close log return followed by close-to-close log returns. No overnight returns enter the labels, so a constant adjustment factor within a session cancels. Leave empty intervals missing. An earlier last trade can still make a nonempty interval stale.

The January 2016 public overlap is a quality check only. The [comparison](../../../../scripts/adapt_pilot.py) independently reconstructs the local Alpaca labels in the overlap and checks them against the saved local labels to 10⁻¹⁰. All controls and candidates share identical local features and outcomes from 2016 onward. The public and local price sources are never combined within a target or input window. A difference between trained models still combines the incremental history, the changing market environment and the source change.

## Comparison

Use the existing [target functions](../../../../scripts/correlation_training/build_targets.py) with fixed five-peer baskets and sector funds. Keep only complete stock, peer and fund interval schedules. Sum covariance and variance components before normalizing a five-session target. Generate the external blocks separately so no calculation crosses the gap from December 2008 to January 2015. January 2016 external observations never enter training.

Fit fixed-penalty ridge regressions on prior 1-, 5- and 21-session regular-hours realized correlations, all transformed to Fisher z. Fit the standardizer and ridge separately on each training set. Combine 75% pooled and 25% industry predictions before returning to raw correlations. The fixed penalty of 10 in the sum-of-squares objective avoids reuse of validation periods for pilot selection. The reduced model skips the 500-session warm-up used by the full candidates. It also omits earnings, adaptive calibration and premarket adjustments. Therefore the pilot measures transfer of a small common input set, and cannot establish improvement in the preferred models.

Refit at each half-year boundary from 2020 H1 to 2026 H1. Include only completed earlier outcomes. Exclude five-session windows extending outside the test half. All four training variants use the same local training records and test rows per forecast. Compare the 2016-onward control with adding 2015, adding August–December 2008 and adding both. The primary dates are July 2024 through June 2026. Earlier halves assess sensitivity. The 2008 block is a targeted stress sample. Missing intervening years are never treated as adjacent.

Positive scores are percentage reductions in mean squared error against the corresponding 2016-onward control. Pointwise 95% intervals use 2,000 paired resamples of ten consecutive forecast dates within half-years, preserving all stocks on each date. The [jump check](jumps.csv) uses the original market-wide classification from all 30 stocks after outcomes are known. Those labels never enter the training or prediction rules. Overlapping windows and the limited number of independent market episodes constrain interpretation.

## Reproduce

Run the download command only when local cached monthly files are missing. The remaining commands use local files only.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.adapt_pilot_fetch
.\.venv-training\Scripts\python.exe -m scripts.adapt_pilot
.\.venv-training\Scripts\python.exe -m scripts.adapt_pilot_verify
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p "test_adapt_pilot.py"
```
