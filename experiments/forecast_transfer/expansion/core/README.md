# Additional training labels and correlation features

The [builder](../../../../scripts/expansion_core.py) works from the same 2016–June 2026 US trading calendar, 15-minute SIP feed and adjustment setting as the existing 30-stock experiment. It reads [four additions for each industry](../../../../config/price_expansion.json) from the separate expansion price archive. The result (`outputs/forecast_transfer/expansion/core.parquet`) contains training candidates for these 20 stocks only.

## Peer assignments and timing

For each new name, drop the original stock at the specified zero-based position in the industry's ordered list of six. The four omissions are positions 0, 1, 3 and 4. This gives every additional stock exactly five fixed original peers. The ETF reference stays the same. The peer basket is independent of how many other additions enter a given model. The original stocks keep their existing baskets and dates.

The [target functions](../../../../scripts/correlation_training/build_targets.py) require an identical complete regular-session grid for the stock, its ETF and all five assigned peers. The first intraday return is open to first bar close, followed by consecutive 15-minute close-to-close returns. A missing interval breaks a window. The peer factor is an equal-weight average of simple returns converted back to log returns. We sum non-demeaned covariance and variance components over the current session or current plus four sessions before normalizing. The five-session end date is available for outcome purging. Fisher z clips the correlations to ±0.995 before transformation.

The [full-day pair inputs](../../../../scripts/build_bollerslev_core_features.py) include prior close-to-open returns, HAR windows and 500-session exponentially weighted components. The project requires at least 490 valid sessions and 99% retained exponential weight. The original sector's eight exponential correlation features are shared with the additions. We compute [regular-session history](../../../../scripts/transfer_history.py) on the full calendar before restricting each stock to original industry dates with a complete ETF core. Lagged regular-session windows of 1, 5 and 21 sessions supply the three extra inputs used here. The regular-session history ends before each forecast session. Missing response or persistence values remain visible for subsequent filtering by target. The summary counts in [availability.csv](availability.csv) precede fold-specific date restrictions and five-session purging.

## Coverage

The expanded core contains 39,000 candidate stock-dates, four additional stocks for each of 9,750 original sector-dates. We rebuilt Financials after refreshing the BK price chunk to include its new symbol, BNY, through June 2026. The model uses BK as the continuous identifier.

| Stage across the full modeling period | One session | Five sessions |
|---|---:|---:|
| Original sector-dates with valid response and persistence | 9,700 | 9,498 |
| Possible new rows on those dates | 38,800 | 37,992 |
| New rows passing their own response and persistence requirements | 38,798 | 37,994 |
| Excluded because the original six lacked matching eligible dates | 12 | 40 |
| Matched new rows before fold-specific outcome purging | 38,786 | 37,954 |
| Coverage on the original eligible dates | 99.96% | 99.90% |

ETF and leave-one-out forecasts have identical counts at each horizon. The [fit script](../../../../scripts/expansion_fit.py) applies the original eligibility filter in every split. The added rows contribute only to fitting and validation. Every fit and validation half-year has data from all 20 new stocks.

## Verification and reproduction

We reconstructed AMD, JPM, XOM, JNJ and CAT as controls from the original RTH archive. All 96 numeric columns per control matched the original panel exactly across [9,750 stock-dates](controls.csv), including the prior features, label components, Fisher z values and lag histories. Shared sector state is copied from the original panel in both cases. The [input audit](audit.json) records source and output hashes. Each sector is also checked at assembly against its own saved source hashes.

The [independent price check](../../../../tests/test_expansion_core.py) also recomputes correlations directly from open and close prices for every addition on 7 April 2025 and the shortened session of 3 July 2025. For both ETF and five-peer baskets, it tests the two target horizons and the three lagged regular-session predictors. All 400 comparisons agreed within 3 × 10⁻¹³.

Run from the project root after preparing the prices.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.expansion_core
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p "test_expansion_core.py"
```

Use `--controls` to check existing stocks alone. For incremental processing, use `--only SOXX XLF` and `--only XLE XLV XLI` to build individual sector groups, then `--assemble` to verify and combine them.
