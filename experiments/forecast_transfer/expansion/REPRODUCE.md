# Reproducing the ten-stock study

Run at the project root in the existing training environment. Keep the original v2 archives, [Experiment 1A](../learning/README.md), [industry comparison](../industry/README.md) and downstream calibration inputs available. The [training-only configuration](../../../config/price_expansion.json) is separate from the original price universe. All outputs are under `data/prices/expansion`, `outputs/forecast_transfer/expansion` or this experiment folder.

## Price preparation

The first command needs historical SIP access through the project's Alpaca credentials only when a chunk is missing or stale. It reads 2016 through June 2026, uses the original exchange calendar and splits the regular and extended sessions from one adjusted retrieval. Complete files are reused. The second command performs the offline coverage check. The third is optional and requests a fresh price sample to compare data vintages. Rerunning it at a later date may give different adjusted prices.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.expansion_prices
.\.venv-training\Scripts\python.exe -m scripts.expansion_audit
.\.venv-training\Scripts\python.exe -m scripts.expansion_audit --overlap
```

[Bank of New York Mellon](https://www.bny.com/corporate/global/en/about-us/newsroom/press-release/bny-announces-planned-change-of-stock-ticker-symbol-to-bny-130465.html) changed the ticker for its common stock on May 21, 2026. For the 2026 chunk the [price collector](../../../scripts/expansion_prices.py) uses the [Alpaca as-of parameter](https://docs.alpaca.markets/reference/stockbars) with May 20, 2026 to keep BK as the company key through the change to BNY. This recovered 27 sessions that the previous ticker alone missed. There is no manual price splice. Those sessions fall after the final training and validation cutoff.

## Build training rows and check inputs

```powershell
.\.venv-training\Scripts\python.exe -m scripts.expansion_core
.\.venv-training\Scripts\python.exe -m scripts.expansion_context --controls
.\.venv-training\Scripts\python.exe -m scripts.expansion_context --quality
.\.venv-training\Scripts\python.exe -m scripts.expansion_context --openings
.\.venv-training\Scripts\python.exe -m scripts.expansion_context
```

The [core builder](core/README.md) checks one company per industry against the original targets, including lagged measurements. The [context builder](../../../scripts/expansion_context.py) verifies the same five controls for the other 34 predictors. The [grid audit](prices/coverage.csv) lists missing quarter-hour observations by stock and [gap dates](prices/gaps.csv). The [overlap check](prices/overlap.csv) uses two consecutive sessions each June for AMD, JPM, XOM, JNJ and CAT. Returns start with the first open-to-close and continue from close to close, including the overnight transition to session two.

## Forecasts and scoring

```powershell
.\.venv-training\Scripts\python.exe -m scripts.expansion_fit --controls
.\.venv-training\Scripts\python.exe -m scripts.expansion_fit
.\.venv-training\Scripts\python.exe -m scripts.expansion_replay
.\.venv-training\Scripts\python.exe -m scripts.expansion_evidence
.\.venv-training\Scripts\python.exe -m scripts.expansion_sensitivity
.\.venv-training\Scripts\python.exe -m scripts.expansion_verify
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p "test_expansion*.py"
```

- [Base fitting](../../../scripts/expansion_fit.py) reproduces the expanding six-stock fits before estimating the new ones. The full-precision settings from the control run supply the ten-stock fixed-tuning comparison. Coefficients, tree structures and preprocessing are always refit. Dates and settings appear in the [control](control/) and [expansion](base/) logs.
- [Calibration](../../../scripts/expansion_replay.py) uses only earlier errors of the 30 scoring stocks and retains the earnings protection. [Evidence](evidence/README.md) covers paired intervals, attribution by industry and time, and comparison to the prior tuned reference.
- The [additional ridge diagnostic](../../../scripts/expansion_sensitivity.py) measures sensitivity to the mix of added stocks. Each of six possible pairs per sector appears ten times, paired across industries using seed 81041. It uses the 25 predictors and estimator from the 1A grid. For each target and scale, the six-stock losses must reproduce the stored 1A losses. This check is before calibration. A second run excludes training and validation labels whose horizon intersects January 24–31, 2023, covering the [NYSE opening auction disruption](https://www.sec.gov/files/litigation/admin/2026/34-104934.pdf#page=2) and the next five sessions. Longer lags can still contain that date.
- The [verification step](../../../scripts/expansion_verify.py) checks archive hashes, the original eligible sector dates, the last available training and validation outcomes, company counts, fixed settings and independent recomputation of the main scores.
