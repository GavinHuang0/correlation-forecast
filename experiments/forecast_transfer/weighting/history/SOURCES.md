# Experiment 1C — historical price coverage

**Use the existing 2016–June 2026 archive for the local comparison.** I found no verified free source that would let us extend this project’s adjusted 15-minute trade bars across all five industries to 2005. No remote account was used, and no outside prices entered these fits.

## What the experiment can measure

The workspace contains 396 annual regular-session chunks for the original securities and 220 for the additions. Other local intraday archives under `data/experiment10` and `data/experiment12` cover 2024–2026. [Alpaca](https://docs.alpaca.markets/us/docs/about-market-data-api) lists US stock coverage from 2016. The [training protocol](../../../../config/quant_training_protocol_v2.json) requires a 500-session warm-up. Eligible labels start December 28, 2017, giving about 6½–8 calendar years before the four test halves, with some gaps.

To compare exactly 8, 12 or 20 years of labels from the first July 2024 forecast, we would need prices from roughly mid-2014, mid-2010 or mid-2002, respectively. A 2005 start could potentially capture 2008 but still falls short of a full 20-year test.

## Alternatives checked

| Source | Implication |
|---|---|
| [Public minute archive](https://huggingface.co/datasets/Ashutosh53/OHLCV-1m) | The [previous audit](../../learning/source/README.md) found 12 of 20 complete sessions for semiconductor fund IGW in January 2005. Its 2016 overlap supported alignment, but full trade coverage and adjustments remain unverified. The uploader credits Finnhub. We could not confirm authorization to redistribute this copy under [Finnhub’s terms](https://finnhub.io/terms-of-service). |
| [QuantConnect AlgoSeek](https://www.quantconnect.com/data/algoseek-us-equities) | The provider lists US consolidated-feed history from 1998. [The free tier](https://www.quantconnect.com/pricing) includes minute resolution. [Section 2.6](https://www.quantconnect.com/terms) restricts exporting platform data. A separate hosted replication may be possible, subject to access, coverage checks and compute limits. |
| [Massive](https://massive.com/knowledge-base/article/how-much-historical-stock-data-does-massive-have) and [Alpha Vantage](https://www.alphavantage.co/documentation/#intraday) | Massive lists bars from September 2003 but Basic covers two years. Alpha Vantage lists intraday months from 2000 on a premium endpoint. [FirstRate](https://firstratedata.com/free-intraday-data) and [Kibot](https://www.kibot.com/free-historical-intraday-data.html) offer short free samples. |
| [NYSE TAQ](https://www.nyse.com/market-data/academics) through [WRDS](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/nyse-trade-and-quote-taq/) | An existing institutional license could provide trades back to 1993. Access is unconfirmed. Building comparable bars would require trade-condition filters, corporate actions and checks against the Alpaca overlap. |

## Three-month timestamp audit

The [reader](../../../../scripts/weighting_history_sources.py) checked the 50 current stock symbols, five funds, SPY, MWD and IGW in the [pinned monthly files](https://huggingface.co/datasets/Ashutosh53/OHLCV-1m/tree/c3caa828b462249015462ef9a13f20271fe1b873/data). It requested only Parquet metadata, ticker and timestamp columns. [One complete pass](sources/bytes.csv) reads 116.16 MB, with total reads including preliminary metadata checks below 120 MB. No prices were read. Run `.venv-training\Scripts\python.exe -m scripts.weighting_history_sources` to reproduce the summaries.

Each cell gives **complete sessions / complete five-session windows** with all six original stock symbols and the fund present. A day needs a timestamp in each of 26 regular 15-minute intervals. Windows stay within each sampled month. The counts are upper bounds before checking actual trades, adjustments, identity and training eligibility.

| Month | Possible | Financials | Industrials | Energy | Health Care | Semiconductors |
|---|---:|---:|---:|---:|---:|---:|
| January 2005 | 20 / 16 | 20 / 16 | 20 / 16 | 0 / 0 | 0 / 0 | 0 / 0 |
| October 2008 | 23 / 19 | 23 / 19 | 23 / 19 | 0 / 0 | 0 / 0 | 0 / 0 |
| January 2015 | 20 / 16 | 20 / 16 | 20 / 16 | 20 / 16 | 20 / 16 | 16 / 6 |

The [sector table](sources/sectors.csv) also checks whether any six of ten candidates were present each day. Financials, Industrials, Health Care and Energy met that test every day. Semiconductors reached only 12 / 0, 19 / 13 and 16 / 6, respectively. This looser count allows different names each day. It cannot establish continuous membership over a five-day outcome. Company selection from current survivors limits the inference.

The [ticker table](sources/coverage.csv) counts the literal symbols. Sector checks use [MWD for Morgan Stanley](https://www.morganstanley.com/press-releases/morgan-stanley-to-start-trading-under-ms-ticker-symbol_3724) in January 2005 and IGW for the semiconductor fund before October 2010. [Schwab used SCH](https://www.sec.gov/Archives/edgar/data/316709/000118143105066971/rrd100067_10287.htm) in January 2005, which the scan did not test. Treat the missing SCHW and failed all-ten Financials check that month as unresolved. Do not infer the identity of the two MPC timestamps in 2005. No inference extends to unsampled months.

## If older prices become available

Use a dated security master and historical industry membership, retaining delisted firms. [AVGO](https://www.sec.gov/Archives/edgar/data/1441634/000119312509253349/d10k.htm), [MPC](https://ir.marathonpetroleum.com/investor/news-releases/news-details/2011/Marathon-Petroleum-Completes-Transformation-To-New-Independent-Public-Energy-Company/default.aspx), [PSX](https://investor.phillips66.com/financial-information/news-releases/news-release-details/2012/Phillips-66-Debuts-as-Advantaged-Downstream-Company/default.aspx) and [ABBV](https://news.abbvie.com/2013-01-04-AbbVie-Declares-Inaugural-Dividend) require later starts. The [IGW to SOXX transition](https://www.sec.gov/Archives/edgar/data/1100663/000119312510216355/d497.htm) also changed the benchmark. Never substitute a parent company’s returns.

Pilot Financials and Industrials first, where all six original names could potentially be represented in 2005 after identifier checks. Validate timestamps, early closes, gaps, return alignment and adjustments. For the other sectors test historical five-peer selection separately from lengthening history. Freeze all 30 evaluation stocks and targets. The [current target builder](../../../../scripts/correlation_training/build_targets.py) needs the stock, fund and all five peers on the same grid, so an absent peer affects both targets.
