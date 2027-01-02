# 1F.2 price extension

**We recovered 702,989 of 704,160 expected regular-session quarter-hours** for the 30 current stocks, five funds and SPY over the 756 exchange sessions from January 2013 through December 2015. The semiconductor fund SOXX accounts for 1,078 of the 1,171 missing bars. We kept all source observations separate from the existing Alpaca files and did not interpolate missing prices.

## Coverage of the original baskets

Each entry shows complete sessions / complete five-session windows within the calendar year. A valid session requires a nonempty bar in each official 15-minute interval for all six original stocks and the fund. This is an upper bound on usable training labels before the model's feature requirements and horizon boundaries.

| Sector | 2013 | 2014 | 2015 |
|---|---:|---:|---:|
| Possible | 252 / 248 | 252 / 248 | 252 / 248 |
| Financials | 252 / 248 | 251 / 243 | 252 / 248 |
| Energy | 252 / 248 | 251 / 243 | 252 / 248 |
| Health Care | 251 / 243 | 249 / 235 | 251 / 243 |
| Industrials | 252 / 248 | 251 / 243 | 252 / 248 |
| Semiconductors | 75 / 9 | 144 / 52 | 237 / 200 |

Even when the SOXX grid looks complete there may be stale trades. Its last observed minute was earlier than the final minute of the quarter-hour for **9,868 of 18,482** nonempty bars. The same count for the other 35 instruments together was 5,223 of 684,507. Gaps affecting multiple stocks occurred on August 22, 2013 and October 30, 2014. See [missing observations](missing.csv), [coverage by instrument](coverage.csv) and [sector coverage](sectors.csv).

## Source and transformation

* We read the [pinned public monthly minute archive](https://huggingface.co/datasets/Ashutosh53/OHLCV-1m/tree/c3caa828b462249015462ef9a13f20271fe1b873/data) for 2013–2015 and January 2016. The [reader](../../../../scripts/extend_prices_fetch.py) selected tickers in Parquet row groups and requested timestamps, opens, closes and volumes. Each quarter-hour uses its first observed open, last observed close and total volume. We checked timestamp uniqueness and financial fields, converted UTC to New York time and filtered to the exchange schedule, including eight early closes. The [transfer log](transfer.csv) counts 5.025 GB across the 37 distinct months. Two concurrent jobs read the same July and August 2014 groups before the cache filled, bringing this run's public minute data transfer to about 5.294 GB. A single sequential-by-year reproduction avoids those duplicate reads. The local price cache and annual extracts occupy about 29 MB.
* The source prices are on their historical share basis. We fetched [daily Yahoo Finance chart data](https://finance.yahoo.com/quote/JPM/history/) separately for each instrument. The [daily request script](../../../../scripts/extend_prices_actions.py) saves each chart URL, daily close, adjusted close, and dividend and split events. We verified that changes over 0.001% in the adjusted-close / close ratio corresponded to reported ex dates. We changed the price multiplier only on those dates, applying the ratio change across the event and suppressing numerical noise elsewhere. We identified 397 distributions during 2013–2015 and four two-for-one splits in GILD, EOG, UNP and MPC. Earlier prices were divided and earlier volumes multiplied by the applicable split factor. See the [events table](events.csv), which also includes the January 2016 overlap.
* To join each symbol to its original price basis, multiply by the ratio of the Alpaca adjusted open to the public open on January 4, 2016. This constant cancels from earlier returns. Across the join the effective overnight return is the public open divided by the prior public close, with the ex-dividend factor of 1.0067084 for JPM. The other 35 instruments had no ex adjustment on that date. The [join table](bridge.csv) also records volume unit multipliers. We inferred whole-number split units from the median daily Alpaca / public volume ratio in the overlap. The nonunit factors are 40 for NVDA, 10 for AVGO, 3 for SOXX and 2 for XLE. The common scale cancels in within-source relative volume features. Vendor trade coverage and dividend adjustment conventions may still differ.
* January 2016 public prices are for alignment and diagnostic checks only. The existing Alpaca data supply the forecasts from 2016 onward. The public feed has no verified exchange-condition filters, adjustment vintage or historical constituent membership for this study. Cross-provider comparison supports a research pilot only.

## Price-quality checks

For the January 2016 overlap, the median per-symbol intraday return correlation with the original feed was 0.99819. AMD had the weakest match at 0.97765 and the largest median absolute difference, 18.85 basis points. The largest individual return gap in the [overlap](overlap.csv) was 115.26 basis points. In 2013–2015 the median across instrument-years of median absolute differences between final intraday closes and a separately scaled daily close was 1.50 basis points. Some daily gaps were substantially larger, including 176.98 basis points for DE on March 21, 2014. The daily close may reflect the closing auction. This check can detect substantial scale errors but cannot identify which price is correct.

[Daily price checks](daily.csv) · [Intraday and overnight extremes](checks.csv) · [Annual files](files.csv) · [Input and output hashes](audit.json)

## Reproduction

Use the project training environment. The first two commands read public data if uncached. The third requires the combined exchange calendar from the feature build. The [verification script](../../../../scripts/extend_prices_verify.py) checks the 110 source and 108 output file hashes, all observed time grids, daily scaling consistency, volume units and each overnight join. The original archive stays unchanged.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.extend_prices_fetch
.\.venv-training\Scripts\python.exe -m scripts.extend_prices_actions
.\.venv-training\Scripts\python.exe -m scripts.extend_prices
.\.venv-training\Scripts\python.exe -m scripts.extend_prices_verify
.\.venv-training\Scripts\python.exe -m unittest tests.test_extend_prices
~~~
