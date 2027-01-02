# Can we extend the 15-minute archive to 2005?

**Free to inspect, with unresolved reuse rights and significant data gaps.** A [public minute archive](https://huggingface.co/datasets/Ashutosh53/OHLCV-1m) passes a small timestamp check against our adjusted Alpaca SIP data. Its card attributes the data to Finnhub. We found no explicit reuse grant for this copy. [Finnhub's terms](https://finnhub.io/terms-of-service) require written approval for redistribution, including derived results, and restrict business use of personal plans. The uploader's permissions are unknown. Keep this audit internal. The experiment uses only existing project data.

## Available alternatives

| Source | What we could verify |
|---|---|
| [Alpaca](https://docs.alpaca.markets/us/docs/about-market-data-api) | The existing provider lists 2016 as the start of US stock history for both Basic and Algo Trader Plus. |
| [Alpha Vantage](https://www.alphavantage.co/documentation/#intraday) | The intraday endpoint includes 15-minute bars by month back to 2000. The provider marks the endpoint as premium. |
| [HF Data Library](https://hfdatalibrary.com/) | Free minute bars begin in March 2022 and cover IEX. |
| [NYSE TAQ](https://www.nyse.com/market-data/academics) | US trades and quotes extend to 1993. Academic access would depend on an applicable license. |

## January 2005 coverage

The [ticker census](coverage_2005_01.csv) covers the full month and all hours. For funds and selected historical tickers we also checked timestamps in regular hours, 09:30 inclusive to 16:00 exclusive in New York. Blank cells mean untested. In 20 regular sessions there were 520 possible quarter-hours. A bin counts as nonempty with any observed minute. The final-minute column tests whether its last minute was observed, a stricter measure of synchronization. A missing minute may reflect thin trading or a data gap.

| Ticker | Nonempty bins | Bins with final minute | Days with all 26 bins |
|---|---:|---:|---:|
| SPY | 520 | 520 | 20 |
| XLF | 520 | 433 | 20 |
| XLE | 520 | 475 | 20 |
| XLV | 520 | 298 | 20 |
| XLI | 520 | 224 | 20 |
| IGW | 512 | 174 | 12 |
| MWD | 520 | 520 | 20 |

SOXX had no rows. The [iShares filing](https://www.sec.gov/Archives/edgar/data/1100663/000119312510216355/d497.htm) records a benchmark change alongside IGW's October 2010 switch to SOXX. [Morgan Stanley](https://www.morganstanley.com/press-releases/morgan-stanley-to-start-trading-under-ms-ticker-symbol_3724) used MWD before January 17, 2006. The 580 rows labelled MS in January 2005 illustrate why a ticker alone cannot establish identity.

The current 30-stock panel cannot be extended intact. [Avago](https://www.sec.gov/Archives/edgar/data/1441634/000119312509253349/d10k.htm) began public trading in 2009, [Marathon Petroleum](https://ir.marathonpetroleum.com/investor/news-releases/news-details/2011/Marathon-Petroleum-Completes-Transformation-To-New-Independent-Public-Energy-Company/default.aspx) became independent in 2011 and [AbbVie](https://news.abbvie.com/2013-01-04-AbbVie-Declares-Inaugural-Dividend) began trading in 2013. Two rows labelled MPC in 2005 do not establish a usable price series. An extension would need security identifiers, listing dates and a point-in-time rule for eligible peers. Test changing peer composition separately from changing training length.

The [target builder](../../../../scripts/correlation_training/build_targets.py) requires the stock, its peers and the sector fund for the paired targets. With the current rules, only Financials and Industrials could in principle have their complete six-company sets in 2005. A pilot should validate security identifiers, corporate actions, historical trading calendars and regular-session grid coverage before constructing training labels. Require the existing complete intraday grid on usable days. Do not fill unavailable stocks or empty intervals with zero returns. Restrict pilot comparisons to unchanged evaluation stocks, dates and peer definitions. Selecting 2005 stocks from today's survivors would itself limit what we could infer.

## January 2016 overlap

We selected the Parquet row group with the most complete project tickers among groups containing a complete benchmark. Here, complete means all rows for that ticker in this file are in that group. Selection used ticker counts alone. The [timing check](overlap_2016_01.csv) covers XLE, BAC, MS, PFE and AMGN. Aggregate minute closes to the last available close in each quarter-hour, align to local regular bars and compare adjacent within-day log returns. This cancels constant daily adjustment factors. Positive offsets move the external sampling window later. No empty bins are filled.

At zero offset, all 2,375 returns matched in time across 19 sessions. Correlations by instrument ranged from 0.9931 to 0.9986 and exceeded those at ±1 and ±15 minutes in every case. Median absolute differences were 0.78–3.29 basis points and 95th percentiles were 4.16–9.50. This supports the stated UTC minute-start convention in this sample. It cannot establish corporate-action handling, exchange coverage, corrections, historical symbol continuity or agreement in 2005.

## Reproduce

From the project root run `python -m scripts.learning_source` in the training environment with access to the existing local SIP files. The [script](../../../../scripts/learning_source.py) reads public HTTP ranges at [revision c3caa828](https://huggingface.co/datasets/Ashutosh53/OHLCV-1m/tree/c3caa828b462249015462ef9a13f20271fe1b873/data) and writes the two summary CSVs. The run read 11,704,512 bytes for January 2005 and 4,173,676 for January 2016. It saves no external prices and loads no API credentials.

If available through an existing institutional subscription, [WRDS NYSE TAQ](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/nyse-trade-and-quote-taq/) covers 2005. This would require trade filtering, corporate-action and identifier mapping, and overlap checks against the current bars. We have not verified access.
