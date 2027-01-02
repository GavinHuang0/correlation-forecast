# 1F.2 — one-session context inputs

All 34 columns use the definitions in the [existing panel schema](../../../../scripts/correlation_training/build_modeling_panel.py). The one-session models also receive the 22 core features and three regular-session correlation lags. Both five-session Lasso references use those 25 predictors alone. The expanded five-session comparison includes all 59 inputs.

## Sources and timing

* The [context script](../../../../scripts/extend_context.py) uses the [regular-session aggregation and calendar joins](../../../../scripts/build_additional_quant_features.py) from the original study. It computes realized volatility and relative volume from the prior completed session separately for each stock and industry ETF. Sector dispersion is the lagged standard deviation of all six stocks' daily close returns. Missing 15-minute intervals invalidate the day's corresponding aggregate. There is no compression of the timeline or synthetic trading.
* We retrieved [VIX closes](https://fred.stlouisfed.org/series/VIXCLS) and [two-year](https://fred.stlouisfed.org/series/DGS2), [five-year](https://fred.stlouisfed.org/series/DGS5) and [ten-year](https://fred.stlouisfed.org/series/DGS10) Treasury yields from FRED. The 756 market sessions in 2013–2015 have full VIX coverage. The six missing dates per yield series are carried forward before the lag is applied, following the original convention. VIX levels and changes use one session of delay. Treasury levels and changes use two.
* The original calendar parser selected 64 BLS releases and eight FOMC decisions per year from 2013 through 2015. The [source log](sources.json) lists the URLs and digests for each annual calendar. These are archived schedules, with no historical revision snapshots. The original flags count only scheduled events on a forecast date. For example, the [April 3, 2015 employment release](https://www.bls.gov/schedule/2015/home.htm) occurred on a market holiday, so it does not set a flag for the following trading day. BEA coverage in the existing source begins in 2025.
* The archived premarket and aftermarket supplement begins in November 2022. As in the 2016–2018 controls, the 14 unavailable values stay missing and the three availability flags equal zero. This preserves the forecast feature set without assigning fictitious pre-open activity to earlier sessions.

## Price-source boundary and validation

The January 4, 2016 forecast uses December 2015 regular-session lags and the official market series carry over into January. Beginning with January 5, observed regular-session context comes entirely from the original SIP feed. This keeps price levels and volume normalization inside each feed. The first ten SIP observations after the handoff lack enough within-feed volume history for a ratio. Sector dispersion also requires two SIP closes. The model's original handling of unavailable inputs applies. All 2016–2018 control values were compared before the boundary additions.

The [control rebuild](controls.json) exactly reproduced all 34 values or missing entries for 22,620 stock-dates in the original feature archive, including 6,714 rows shared with the original modeling panel through the end of 2018. The [coverage file](coverage.csv) tabulates available observations by year and industry.

A second check compared the public January 2016 bars with the original SIP bars on all 30 stocks and five sector funds. The same lagged calculations used only the indicated feed. This check is independent of any price-level normalization between feeds. The January public bars were excluded from fitting and evaluation. Statistics below summarize the [35 individual series](comparison.csv).

| Predictor | Matched observations | Median correlation | Median of within-symbol median absolute percentage differences | Maximum absolute percentage difference |
|---|---:|---:|---:|---:|
| Lagged realized volatility | 664 | 0.9989 | 0.79% | 24.75% |
| Lagged relative volume | 314 | 0.9998 | 0.46% | 17.37% |

The overlap covers just one month, with only eight or nine relative-volume comparisons per symbol after initialization. High correlations support the timing alignment. Individual discrepancies can still affect estimated model performance.

## Reproduction

Run from the project root with the extended official calendar, earlier price files and original v2 archive. The first command downloads public context inputs only when absent. The control command can run before the older prices are ready.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.extend_context_fetch
.\.venv-training\Scripts\python.exe -m scripts.extend_context --controls
.\.venv-training\Scripts\python.exe -m scripts.extend_context
.\.venv-training\Scripts\python.exe -m unittest tests.test_extend_context
~~~

See [source retrieval](../../../../scripts/extend_context_fetch.py), [checks](../../../../tests/test_extend_context.py), [feature hashes](audit.json) and the local feature table (`outputs/forecast_transfer/extension/context/features.parquet`).
