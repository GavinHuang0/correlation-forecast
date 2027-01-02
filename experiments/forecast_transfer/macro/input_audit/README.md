# Independent audit of the advance survey and daily surprise inputs

**All 302 retained survey values, all 159 event dates and all 168,728 daily feature entries passed independent checks.** The [audit program](../../../../scripts/macro_input_audit.py) reads the original local files without importing the survey parser or macro feature builder. It does not download data, alter source files, fit models or rescore them.

## Weekly reports

The main parser reads aligned text. The audit instead uses the physical bounding boxes of PDF words and finds the consensus column by its header. It checks report dates printed on the page, the Bloomberg attribution, release dates, reference months, units, an empty actual-value cell for each retained forecast, PDF creation and modification times and the source URL against the downloaded index. The [document ledger](reports.csv) contains the extracted rows and their disposition. The cache contains 115 dated reports. Of these, 112 supplied at least one usable forecast.

All 302 retained observations from January 2022 through June 2026 match exactly. Report dates precede releases by one to four calendar days. The 14 missing estimates among 316 BLS monthly figures break down as follows.

- Eight failed the metadata test. The latest PDF timestamp reached or passed the release date for the April 2022 and December 2022 payroll releases, May 2025 CPI and February 2026 payrolls.
- Four had a mismatched reference month, both November 2022 CPI rows and both January 14, 2026 PPI rows.
- Two core CPI lines said 7:30 PM, on March 14, 2023 and March 12, 2025.

Two more published CPI expectations from December 2025 have no corresponding one-month official actual. They do not enter the 316-row denominator. The audit found no fill from the First Trust house-view or previous-value columns. Printed dates and PDF metadata support availability at the forecast cutoff. They cannot independently establish the instant a document first became public or rule out earlier unarchived revisions.

## Agreement across sources

Both calendar archives matched all 316 BLS first prints. The [cross-check by indicator](consensus.csv) shows exact agreement of 258/302 estimates between the advance weekly tables and Investing.com, and 249/302 for Forex Factory. Across 50 surveyed payroll reports the mean absolute differences were 2,880 and 5,040 jobs respectively. During July 2024–June 2026, 129 of 136 BLS figures had weekly forecasts. Of these, 105 matched Investing.com and 106 matched Forex Factory. These figures measure agreement across sources, not forecast accuracy. Surveys can change between publication of a weekly outlook and the release.

## Standardization and forecast timing

The independent calculation appends each surprise to history only after computing its scale. It reproduces each individual series' root mean square from the previous 24 available errors, requires at least six prior values, and clips the scaled surprise at three units in either direction. Unemployment changes enter the employment aggregate with the opposite sign. Absolute surprises are averaged separately. The test also checks the three FOMC measures from 107 historical observations and measures policy survey misses in units of 25 basis points.

The [availability file](availability.csv) assigns the first exchange session with a 09:00 New York cutoff strictly after the release or policy measurement window plus 15 minutes. Of 129 BLS releases from November 2022, 127 were eligible on their release mornings. The two Good Friday payroll reports moved to April 10, 2023 and April 6, 2026. All 30 Fed observations first entered on a subsequent session. The June 12, 2024 Fed decision and June 13 PPI first entered together on June 13, explaining the 158 distinct report mornings. The weekly specification has usable surprises on 152 mornings.

The [daily comparison](daily_checks.csv) checks 23 inputs on each of 917 dates in eight variants, including the one-session delay and the stricter survey rule. Recomputing the reaction and interaction terms uses the saved pre-open SPY response as the price input. The largest absolute discrepancy was below 4.45 × 10⁻¹⁶. The [verification log](verification.json) contains file hashes and counts.

Run `.\.venv-training\Scripts\python.exe -m scripts.macro_input_audit` after preparing the macro inputs. This requires Poppler's pdfinfo and pdftotext commands and the local PDF archive.
