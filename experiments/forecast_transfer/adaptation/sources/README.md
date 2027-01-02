# 1F — alternative intraday data sources

**I would spend nothing yet.** The 2013–2015 window is the most promising candidate for a short extension of the original universe. A complete three years would supply 756 extra US trading sessions before screening for missing intervals. With the existing 500-session feature warm-up, this could raise the training span at the first July 2024 evaluation from 6½ to about 9½ years. Longer coverage back to 2005 is useful for a two-industry stress study. It requires a different historical membership design elsewhere.

The [pilot](../pilot/README.md) uses public minute data for two industries. We also checked alternative providers without a paid account. No orders or subscriptions were placed. The checks below concern private analysis and add no training examples to the main models.

## What we could retrieve for free

* [Alpha Vantage's historical example](https://www.alphavantage.co/documentation/#intraday) returned **2,088 five-minute bars** for IBM in January 2009, including all 78 regular-session bars on each of 20 trading days. The same demo request for JPM and XLF returned a demo-key notice and zero bars. The [responses](alpha_demo.csv) show the difference between the published example and the requested instruments.
* [Dukascopy's historical instrument catalogue](https://github.com/azataiot/dukascopy-tools) had 33 of the 36 current symbols. Its listed minute series started in 2017 or 2018. The [newer JPM listing](https://www.dukascopy-node.app/instrument/jpmususd) reaches August 2015, but [XLI](https://www.dukascopy-node.app/instrument/xliususd) starts in 2017. Sample bid requests for JPM and XLF in November 2015 returned HTTP 429. Bid prices would also differ from this study's trade-based target. The [catalogue snapshot](dukascopy_catalogue.csv) is indicative, not definitive.
* The [HF Data Library](https://hfdatalibrary.com/) starts in 2022. [Kibot's samples](https://www.kibot.com/free-historical-intraday-data.html) cover short recent intervals for selected names. The free demonstrations do not establish that the vendors lack older data on paid plans.

## Check against a second provider in 2009

We compared the IBM example to the [pinned public archive](https://huggingface.co/datasets/Ashutosh53/OHLCV-1m/tree/c3caa828b462249015462ef9a13f20271fe1b873/data) used in the pilot. IBM is outside the study universe. We aggregated both series to 15 minutes from 09:30 through 16:00 Eastern, using the first open and subsequent previous closes as the reference prices for log returns. Only summary statistics were saved.

| Offset of Alpha Vantage within each day | Matched returns | Return correlation | Median absolute difference | 95th percentile |
|---|---:|---:|---:|---:|
| One interval earlier | 500 | −0.0005 | 35.11 bp | 101.98 bp |
| Same timestamp | 520 | **0.9988** | **0.009 bp** | **3.46 bp** |
| One interval later | 500 | −0.0020 | 35.02 bp | 101.99 bp |

The [largest aligned discrepancy](return_check.csv) was 28.0 bp. This supports the timestamp convention in one historical month. It cannot establish the quality of every instrument, opening print or corporate action. Different providers could share an upstream feed. The archive transfer for this check was 5.97 MB.

## A shorter free extension

We inspected the public archive's timestamp and ticker columns across all 30 original stocks, their five sector funds and SPY. Each full day requires a timestamp in every regular 15-minute bin for every relevant security. Each five-session window requires five consecutive complete sessions within the sampled month. The [per-symbol table](coverage_symbols.csv) also shows how often the final minute was observed. The [sector breakdown](coverage_sectors.csv) gives the incomplete dates. These counts are upper bounds before checking individual trades and feature warm-ups.

Across January and June 2013, February and October 2014 and August 2015, the four sectors outside Semiconductors supplied timestamps for almost every requested day. The [transfer](coverage_transfer.csv) consumed 168.10 MB. The next month, March 2015, reached the budget check before retrieving the timestamps, so we excluded it.

| Securities required | Full days out of 104 | Full five-session windows out of 84 |
|---|---:|---:|
| Financials | 103 | 82 |
| Industrials | 103 | 82 |
| Energy | 103 | 82 |
| Health Care | 102 | 79 |
| Semiconductors | 65 | 30 |
| All 36, including SPY | 64 | 27 |

January 2013 is an important boundary. ABBV had timestamps in all 546 bins, as did the other 29 stocks. SOXX missed 20 bins, so the semiconductor sector had only two complete five-session windows that month. The other four sectors had all 17. SOXX alone ruled out all five-session windows in June 2013 and February 2014. October 30, 2014 was incomplete in every sector and SPY had a missing bin that month. This deserves an independent check for a source outage. In August 2015, every symbol had complete intervals on all 21 dates.

I would test a contiguous backfill for the four better-covered industries with the same five-peer and fund requirements in each industry, and keep all original evaluation targets. Retain the existing semiconductor history pending an independent source check. A single completeness filter across all industries would discard 52–55 otherwise complete five-session windows in each of the four sectors. These five sampled months do not establish the completeness of the other 31 months.

## How much history could a purchase add?

We retrieved the [Stock Data Archive catalogue](https://stockdataarchive.com/stocks/) for the 30 evaluation stocks, five sector funds, SPY and two historical tickers. The [38 per-symbol records](vendor_coverage.csv) include annual days and trade counts reported by the vendor, not independently verified prices.

* **2013–2015** is the first continuous block in the catalogue where all 36 current symbols report 252 days in each year. [ABBV](https://stockdataarchive.com/stocks/abbv/) starts January 2, 2013. A date with trades can still have fewer than 26 valid intervals. Screen for complete sessions, early closes and delisted identities before including any day.
* **2005–2012** is viable in principle for Financials and Industrials. [Morgan Stanley](https://www.morganstanley.com/press-releases/morgan-stanley-to-start-trading-under-ms-ticker-symbol_3724) used MWD in 2005. The vendor shows 1,671,546 trades under MWD that year and 7,957 under MS. Matching today's symbol alone can join the wrong security. It also lists one 2005 trade under MPC despite a 2011 start date.
* [IGW](https://stockdataarchive.com/stocks/igw/) has 55,912 trades on 252 days in 2005, with no guarantee of full intraday coverage. The [prior timestamp audit](../../weighting/history/SOURCES.md) found zero complete semiconductor five-session windows in January 2005, even allowing the six participants to change. Paying for data cannot create trades before company listings.

## Paid options, in US dollars

| Product | Quoted cost | Fit for this project |
|---|---:|---|
| [Stock Data Archive full bars](https://stockdataarchive.com/pricing/) | $99 once | The vendor lists 1- and 5-minute unadjusted bars from 2003, separate split and dividend files and delisted names. It offers a [perpetual internal-use license](https://stockdataarchive.com/license/). The 5-minute component alone is listed at 44 GB. The $49 current-S&P bundle omits the required broader ETF and historical coverage. **Best potential durable purchase**, conditional on verifying the vendor, original feed, historical symbol mapping and sample quality. |
| [Alpha Vantage Premium](https://www.alphavantage.co/premium/) | About $49.99/month per [APIs.io](https://apis.io/providers/alpha-vantage/) | [Monthly historical requests](https://www.alphavantage.co/documentation/#intraday) offer adjusted or raw 15-minute bars since 2000 where available. For 36 symbols across 2013–2015 expect 1,296 symbol-month requests before retries. Confirm the current rate, actual historical ETF coverage, API entitlement and private retention rights before purchase. [Terms](https://www.alphavantage.co/terms_of_service/) default to personal noncommercial use. **Potential low-cost trial** for a small, targeted retrieval. |
| [Massive Stocks Advanced](https://massive.com/pricing?product=stocks) | $199/month | [History](https://massive.com/knowledge-base/article/how-much-historical-stock-data-does-massive-have) reaches September 2003, with [trade-based configurable bars](https://massive.com/docs/rest/stocks/aggregates/custom-bars) and a split-adjustment option. Under [section 8 of the personal data terms](https://massive.com/legal/market-data-terms-of-service), after downgrading, out-of-plan data must be removed promptly within 30 days. **Poor fit** for a reproducible archive from a short subscription. |

I would pay only after the free pilot shows improvements robust across time and industries, or if older data become independently valuable for stress testing. Before committing, request a 2008 stress-week sample and a January 2016 overlap for JPM, XLF, CAT and XLI. Check timestamps, treatment of corrections and auctions, extreme returns and realized correlation discrepancies against the local SIP archive where dates overlap.

## Reproduction

Run these commands in the project root with network access. The [source probe](../../../../scripts/adapt_sources.py) reads public catalogue pages and the documented demo key. The [external comparison](../../../../scripts/adapt_sources_overlap.py) uses a 16 MB ceiling on public archive column reads. The [timestamp audit](../../../../scripts/adapt_sources_coverage.py) checks complete months in a fixed sequence until its 190 MB limit would be reached. All retain summaries only. Catalogue values and access limits can change.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.adapt_sources
.\.venv-training\Scripts\python.exe -m scripts.adapt_sources_overlap
.\.venv-training\Scripts\python.exe -m scripts.adapt_sources_coverage
```
