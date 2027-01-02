# 3A — the original BLS releases

The [dated source ledger](releases.csv) contains 159 official publications, 53 each for consumer prices, producer prices and the employment situation. Their embargo dates run from January 7, 2022 through June 11, 2026. We verified the calendar date, 08:30 Eastern time, reporting period and individual publication identifier on each archived BLS page. The [monthly dataset](prints.csv) has 316 figures. The separate [annual price changes](annual.csv) provide 212 year-over-year readings.

## Definitions

| Indicator | Records | Measurement and example |
|---|---:|---|
| cpi and core_cpi | 52 each | Seasonally adjusted monthly percent change in CPI-U, all items and all items excluding food and energy, from [CPI table A](https://www.bls.gov/news.release/archives/cpi_01152025.htm). |
| ppi and core_ppi | 53 each | Seasonally adjusted monthly percent change in PPI final demand and final demand excluding foods and energy, from [PPI tables A and 1](https://www.bls.gov/news.release/archives/ppi_01142025.htm). Core is FD 49104, retaining trade services. The frequently quoted series excluding trade services as well is FD 49116. |
| nfp | 53 | Seasonally adjusted monthly change in nonfarm payrolls in thousands, including negative changes. See the [March 6, 2026 employment release](https://www.bls.gov/news.release/archives/empsit_03062026.htm). |
| unemployment | 53 | Seasonally adjusted national unemployment rate in percent, from the [household survey](https://www.bls.gov/news.release/archives/empsit_02072025.htm). |

A 0.3% rise is encoded as 0.3. A payroll gain of 172,000 is 172. In the source ledger headline and core represent payroll change and unemployment rate for the employment report. The separate price series ending in _yy use the unadjusted percentage change over 12 months. We never substitute a year-over-year change for a monthly one.

## Publication exceptions

* The lapse in federal appropriations postponed [September CPI](https://www.bls.gov/news.release/archives/cpi_10242025.htm), [September employment](https://www.bls.gov/news.release/archives/empsit_11202025.htm) and [September PPI](https://www.bls.gov/news.release/archives/ppi_11252025.htm) to October 24, November 20 and November 25, 2025. These dates enter the release ledger without moving them back to their originally expected dates.
* [November CPI](https://www.bls.gov/news.release/archives/cpi_12182025.htm) reported a two-month change on December 18, 2025. Table A has no monthly changes for October or November. We exclude that reading from both monthly CPI series and preserve the annual results.
* The [December 16 employment release](https://www.bls.gov/news.release/archives/empsit_12162025.htm) and [January 14 PPI release](https://www.bls.gov/news.release/archives/ppi_01142026.htm) enter for November 2025 only. We do not create a separate earlier October announcement from the later tables.
* We read the embargo times in the dated archives. These are scheduled times of public availability. Actual first receipt at a specific vendor is unknown. The original-release pages can contain later corrections. The visible notices concern [older residential gas prices](https://www.bls.gov/news.release/archives/ppi_02152022.htm), [CPI-W](https://www.bls.gov/news.release/archives/cpi_06122024.htm), [an inpatient services subindex](https://www.bls.gov/news.release/archives/cpi_07112024.htm) and [household survey figures that left the unemployment rate unaffected](https://www.bls.gov/news.release/archives/empsit_05022025.htm). None identifies a change to the six headline readings used here.

## Checks and reuse

The [second reading](validation.csv) agreed on all 316 figures. For 157 monthly CPI and headline PPI figures, we compared each table entry with the release summary. For 106 employment readings we compared the summary with household and payroll table rows. For the 53 core PPI figures we reread the same line in table 1. These are internal consistency checks, with a single source for core PPI. The annual price columns are supplementary and were not double-read.

The direct download client returned HTTP 403. We obtained the data from public BLS pages through web search and retained the structured figures, release IDs and direct source links. We did not cache full pages. The [offline builder](../../../../scripts/macro_bls.py) uses those saved figures and the previously archived calendar (`data/external/official-quant/macro_release_calendar.csv`). It enforces calendar alignment, monthly availability and agreement with the second reading. The [manifest](audit.json) hashes the inputs and generated data. The [tests](../../../../tests/test_macro_bls.py) cover timing, units, shutdown exceptions and altered observations.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.macro_bls
.\.venv-training\Scripts\python.exe -m unittest tests.test_macro_bls
~~~
