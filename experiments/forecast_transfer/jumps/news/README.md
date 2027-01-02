# Broad market news available before the forecast

The [builder](../../../../scripts/jump_news.py) creates a single set of signals for the whole market on 917 exchange dates from November 1, 2022 through June 30, 2026. It uses all available Massive titles and descriptions from the 30 stock, five sector fund and SPY queries in the local normalized archive (`data/features/news_deterministic/massive_v1/manifest.json`). No stock assignment, article selection budget, vendor sentiment score or realized price enters the text features.

## Timing, coverage and duplicates

The main window starts at 09:00 New York time on the preceding exchange session and ends strictly before 08:45 today. A secondary window ends strictly before 09:00 today. The 15-minute buffer drops late articles from the main window. An item published at exactly 09:00 moves into the next session's window. The after-close flag uses the previous official close, including early closes. Holidays and daylight saving changes follow the exchange calendar.

The [input audit](audit.json) identified 80,677 query copies of 57,181 provider article IDs in the full window. The main window discarded 1,067 late IDs and 108 further headline repeats to retain 56,006 items. The earliest published copy of a normalized title is kept per forecast date with provider ID as the tie breaker. Identical titles from different dates remain distinct. This collapses exact headline repeats but cannot identify every syndicated story. All 917 dates had at least five retained headlines.

The collection covers all 36 queries, but it omits untagged macro stories. First-seen times and historical text revisions are unavailable. Publication timestamps proxy availability and archived descriptions may have changed later. The [half-year coverage audit](coverage.csv) shows a large discontinuity. From 2024 H1 to H2 the number of retained stories fell from 11,762 to 4,476, SPY-query stories fell from 1,148 to 177, and median description length rose from 127 to 273.5 characters. Coverage controls are important when interpreting changes over time.

## Feature definitions

The local output is `outputs/forecast_transfer/jumps/news.parquet`. Every field below has a corresponding `_0900` variant. The [daily audit](daily.csv) gives unweighted topic counts under the main cutoff. Topic indicators can overlap.

| Fields | Meaning |
|---|---|
| `n_available`, `n_count` | At least one retained headline and number of retained headlines |
| `n_volume`, `n_spy`, `n_afterclose`, `n_length` | Log of one plus headline count, SPY-query count, after-close count or mean description length, respectively |
| `n_fed`, `n_economy`, `n_macro` | Central banks, rates and Treasury yields, macroeconomic indicators and recession language, or either group |
| `n_trade` | Tariffs, trade policy, export restrictions, sanctions and geopolitical conflict |
| `n_stress`, `n_riskoff` | Market, macro or trade context with stress terms, or broad market context with downside terms |
| `n_surprise` | Macro or trade mentions with explicit surprise or expectation comparison cues |
| `n_preview`, `n_routine` | Market, macro or trade context with forward-looking or recap and investing-advice phrases |
| `n_fresh` | Macro, trade, stress or risk-off stories since the previous close without preview or routine cues |
| `n_title` | Macro or trade cues in the title alone, or a market title with stress or downside terms |

Each topic uses the log of one plus the sum of individual article weights. Weights halve every 12 clock hours measured back from the 09:00 decision. These are lexical signals. For example, a stock-specific recap might mention a market decline in the description. A surprise cue does not establish the release value, direction or size of a macroeconomic surprise. The fresh label describes timing and language only.

## April 2025 example

| Forecast date | All headlines | Trade or geopolitical | Stress | Broad cues in headline |
|---|---:|---:|---:|---:|
| April 1 | 22 | 3 | 4 | 2 |
| April 2 | 20 | 1 | 1 | 2 |
| April 3 | 21 | 3 | 2 | 2 |
| April 4 | 30 | 12 | 5 | 9 |
| April 7 | 55 | 20 | 13 | 14 |

These counts show that coverage grew late in the [five overlapping high-error forecasts](../../residuals/common/README.md). A high score on April 7 cannot be treated as a warning available at the earliest five-session origin on April 1.

## Reproduction

```powershell
.\.venv-training\Scripts\python.exe -m scripts.jump_news
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_jump_news.py'
```
