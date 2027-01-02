# Forecasting Stock–Sector Correlation

**How closely will a stock move with its sector, and can morning news improve the forecast?**

[Results](#results) · [Research design](#research-design) · [How it works](#how-it-works) · [Evaluation](#evaluation) · [Experiments](#experiments) · [Next improvements](#next-improvements) · [Get started](#get-started) · [License](#license)

At 09:00 New York time, we forecast how closely each of 30 U.S. stocks will
move with its sector exchange-traded fund (**ETF**) and with an equal-weight
basket of its five peers (**LOO**, for *leave one out*). We estimate both
correlations for the coming session (**T1**) and for the five sessions
starting that morning (**T2**).

## Results

**Against persistence, the four selected models reduced Fisher-z mean squared
error (MSE) by 44–45% at one session and 38–40% at five sessions.**
Persistence carries forward the last regular session’s correlation for T1
and the correlation over the previous five completed sessions for T2.

### Selected quantitative models

One-session forecasts (**T1**) combine a linear model, **Elastic Net**, with
**XGBoost** trees that capture interactions between inputs. Five-session
forecasts (**T2**) use **Lasso**, a linear model that can drop less useful
inputs by setting their coefficients to zero.

All four models blend estimates across all stocks (75%) and within each
sector (25%), then adjust for past errors and overnight price moves.
**ETF forecasts** average several variants. **Peer forecasts** choose a
low- or high-risk model for each stock each morning.

The root mean squared error (RMSE) columns read **persistence → frozen v1**.
The last two columns show the MSE reduction on the Fisher-z scale
(out-of-sample R²) and in raw correlation units.

| Forecast | Selected model | Key mechanism | Fisher-z RMSE | Raw correlation RMSE | OOS R² | Raw MSE reduction |
|---|---|---|---:|---:|---:|---:|
| **T1 ETF** | [Elastic Net + XGBoost ensemble](#t1-etf-ensemble) | Three-way blend of overnight, longer-history and risk forecasts | 0.4772 → **0.3549** | 0.2645 → **0.1983** | **44.68%** | 43.77% |
| **T1 LOO** | [Risk-adaptive Elastic Net + XGBoost](#t1-loo-risk-model) | Daily risk selection and bias correction | 0.4864 → **0.3630** | 0.2892 → **0.2185** | **44.31%** | 42.91% |
| **T2 ETF** | [Lasso ensemble](#t2-etf-ensemble) | Four-way blend across histories and calibration speeds | 0.2710 → **0.2128** | 0.1452 → **0.1133** | **38.37%** | 39.16% |
| **T2 LOO** | [Risk-adaptive Lasso](#t2-loo-risk-model) | Daily risk selection and bias correction | 0.2896 → **0.2252** | 0.1723 → **0.1334** | **39.52%** | 40.07% |

From **July 2024 through June 2026**, each T1 comparison covers 501 dates
(15,030 rows) and each T2 comparison covers 485 starts (14,550 rows).
All four models beat persistence on both scales in every half-year and
in every sector. We used these dates for model selection, so the results
are retrospective.

**The models still underestimate sharp increases in correlation.** Across
23 five-session windows spanning eight [market-wide jump episodes](experiments/forecast_transfer/selection/robustness/README.md),
the forecasts fell short by an average of 0.081 for ETF and 0.097 for LOO
in raw correlation units.

[Persistence errors](experiments/forecast_transfer/scorecard/metrics.csv) · [Model errors](experiments/forecast_transfer/selection/metrics.csv) · [Model selection](experiments/forecast_transfer/selection/README.md) · [Frozen specifications](experiments/forecast_transfer/selection/frozen/v1/manifest.json)

## Research design

### What we forecast

We follow [six stocks in each of five sectors](config/news_target_universe_30.json).
The ETF forecast measures how closely a stock moves with a fund that could
hedge sector exposure. The peer forecast excludes the stock from the basket
so its own returns cannot mechanically raise the measured correlation.

For example, the four forecasts for AMD use the following references and windows.

| AMD forecast | Reference returns | Current session | Current + next four sessions |
|---|---|---|---|
| Sector fund | SOXX | **T1 ETF** | **T2 ETF** |
| Peer basket | Equal weights in NVDA, INTC, MU, AVGO and QCOM | **T1 LOO** | **T2 LOO** |

We align 15-minute returns on the official trading calendar, including early
closes. For T2 we sum covariance and variance components over all five
sessions and normalize once. A volatile session can therefore have more
influence than it would in a simple average of daily correlations.

We fit and combine forecasts on the Fisher-z scale, which gives more weight
to errors near the limits of correlation. Clipping keeps the transform finite.
The inverse transform returns a forecast in raw correlation units.

```math
z_{i,t}=\mathrm{atanh}\!\left(\mathrm{clip}(\rho_{i,t},-0.995,0.995)\right),
\qquad
\widehat\rho_{i,t}=\tanh(\widehat z_{i,t}).
```

The **09:00 ET cutoff** applies to every forecast. The new overnight price
adjustments use observations through **08:45 ET**. Some inherited features
use bars ending at 09:00. The historical archive cannot establish when every
bar or article version actually arrived.

### What we tested

The [selection study](experiments/forecast_transfer/selection/README.md)
compared 42 specifications per target. These are the main mechanisms we
explored, including alternatives to the four selected models.

| Mechanism | How it works |
|---|---|
| [Correlation history](docs/methodology.md#model-ladder) | HAR combines daily, weekly and monthly history. SHAR adds downside co-movement. DCC-GARCH models changing volatility and correlation together. |
| [Estimation](experiments/forecast_transfer/components/README.md) | Compare direct correlation forecasts from linear models and boosted trees with forecasts built from separate covariance and variance estimates. |
| [Pooling](experiments/forecast_transfer/industry/README.md) | Combine predictions from a model trained on all stocks with predictions from one trained on a single sector. |
| [Risk and recency](experiments/forecast_transfer/adaptation/METHOD.md) | Give recent observations or similar market conditions more weight. Select a low- or high-risk fit or blend the two as risk changes. |
| [Calibration](experiments/forecast_transfer/calibration/README.md) | Use past forecast errors to correct recurring biases by stock, sector and proximity to earnings. Compare daily updates with half-yearly refits. |
| [Overnight adjustments](experiments/forecast_transfer/shocks/README.md) | Revise forecasts using premarket moves in SPY, the sector fund and the stock. Test whether [macroeconomic surprises](experiments/forecast_transfer/macro/README.md) add information beyond prices. |
| [Blending](experiments/forecast_transfer/selection/METHOD.md) | Average forecasts with different histories or calibration speeds. Compare fixed weights with weights learned from completed half-years. |

## How it works

The selected models forecast correlation directly. We freeze their predictions
before testing whether news can explain the remaining errors.

```mermaid
flowchart TB
    accTitle: Forecast construction and evaluation
    accDescr: Models blend pooled and sector estimates, calibrate on past errors and adjust for overnight moves. We compare the four forecasts with persistence and test news separately.
    H["Different lengths of price history"] --> B["Blend pooled and sector fits<br/>75% and 25%"]
    R["Low- and high-risk models"] --> B
    B --> C["Calibrate on past errors<br/>Protect earnings windows"]
    C --> O["Adjust for overnight moves"]
    O --> E["ETF forecasts<br/>Average 3 or 4 estimates"]
    O --> L["Peer forecasts<br/>Select by risk at each horizon"]
    E --> F["Four frozen v1 baselines"]
    L --> F
    D["Persistence<br/>Prior 1 or 5 sessions"] --> S["Score v1 against persistence"]
    F --> S
    F --> T["Test news corrections against v1"]
    N["Event labels and<br/>industry coverage"] --> T
    classDef quant fill:#eff6ff,stroke:#2563eb,color:#172554
    classDef news fill:#fff7ed,stroke:#c2410c,color:#431407
    classDef result fill:#f0fdfa,stroke:#0f766e,color:#134e4a
    class B,H,R,C,O,E,L quant
    class N,T news
    class F,D,S result
```

### 1. Fit the base models

We fit [pooled and sector models](experiments/forecast_transfer/industry/base/README.md)
at each horizon. The pooled forecast gets **75%** of the weight and the sector
forecast gets **25%**. Both use regular-session correlations from the last
[1, 5 and 21 sessions](experiments/forecast_transfer/transfer/README.md).

| Horizon | Base estimators | Main inputs |
|---|---|---|
| **T1** | Elastic Net and shallow XGBoost | 59 inputs covering correlation history, volatility, trading activity, extended hours and market conditions |
| **T2** | Lasso | 22 core correlation features plus the three regular-session measures |

The original price history starts in 2016. Some ETF components also use
[prices back to 2013](experiments/forecast_transfer/extension/README.md)
for 24 stocks. Gaps in SOXX history keep the six semiconductor stocks on
the original window.

### 2. Calibrate and adjust the forecasts

The risk models use lagged VIX, stock volatility and peer correlation to
[choose a lower- or higher-risk fit](experiments/forecast_transfer/adaptation/METHOD.md)
for each stock. They update the bias estimate daily using completed forecasts.
With a 252-session half-life, an error from 252 sessions ago receives half
the weight of a new one.

We estimate [overnight adjustments](experiments/forecast_transfer/selection/hybrid/README.md)
from earlier errors and premarket price moves. During
[protected earnings windows](experiments/forecast_transfer/protected/README.md),
we keep the forecast calibrated for earnings. All four models and the news
experiments preserve those 8,744 predictions.

### 3. Assemble the four baselines

#### T1 ETF ensemble

`mix_three` averages three forecasts in Fisher z. Each combines Elastic Net
and XGBoost. The first adjusts for overnight moves. The second gives 25% weight
to a model trained on longer history where available. The third selects a
fit by risk, updates its calibration daily with a 252-session half-life and
applies half the estimated overnight adjustment.

#### T1 LOO risk model

`hy_path252` chooses between two Elastic Net and XGBoost blends for the
coming session. The [risk score](experiments/forecast_transfer/adaptation/METHOD.md)
gives 50% weight to lagged VIX, 25% to stock volatility and 25% to peer
correlation. A score of 0.5 or above selects the higher-risk blend. Both
use daily calibration with a 252-session half-life and the full overnight
adjustment.

#### T2 ETF ensemble

`mix_four` gives four Lasso forecasts equal weight in Fisher z. Two combine
different lengths of price history. One varies the weight on longer history
with prior market risk, while the other fixes it at 25% where available.
The two risk models use calibration half-lives of 252 and 63 sessions and
apply half their estimated overnight adjustments.

#### T2 LOO risk model

`hy_path252` uses the same [risk score](#t1-loo-risk-model) to choose between
two Lasso models trained specifically on five-session outcomes. It updates
calibration daily with a 252-session half-life, using only forecast windows
that have ended, and applies the full overnight adjustment.

## Evaluation

**Out-of-sample R²** measures the reduction in Fisher-z MSE relative to
[persistence](scripts/correlation_training/training_common.py). We use the
same formula on raw correlations for the final column of the
[results table](#results).

```math
R^2_{\mathrm{OOS}}=1-
\frac{\mathrm{MSE}_{z,\mathrm{v1}}}{\mathrm{MSE}_{z,\mathrm{persistence}}}.
```

To reproduce the percentages, square the RMSEs reported for
`persistence` in the [scorecard](experiments/forecast_transfer/scorecard/metrics.csv)
and the selected v1 models in the [selection metrics](experiments/forecast_transfer/selection/metrics.csv).
The samples labeled `main` and `all`, respectively, cover the same rows.

1. **Move forward by half-year.** Train on earlier history, tune on the
   preceding six months and refit before forecasting the next six months.
   The matched comparison covers four half-years.
2. **Match the forecasts.** Keep all stocks on a date together and exclude
   five-session outcomes crossing a half-year boundary. Match each v1
   prediction to persistence by target, half-year, date, sector and stock.
   Each row has equal weight.
3. **Check stability.** The [selection rules](experiments/forecast_transfer/selection/PLAN.md)
   required gains across sectors and half-years and guarded against worse
   performance on jump dates. A jump means average correlation across all
   435 stock pairs rose by at least 0.15 from the preceding five sessions.
   We use realized jumps only for evaluation.

The selection and news studies estimate uncertainty by resampling whole dates
in 2,000 paired draws of 10-session blocks within each half-year. They repeat
the analysis with 20-session blocks to check sensitivity.

## Experiments

### Ongoing news experiments

**Better event classification brought no reliable forecast gain.** On 77
excerpts with [AI-generated labels](experiments/forecast_transfer/news/extractors/README.md),
event macro-F1 rose from 0.468 with the original FLAN extractor to 0.839
with a Qwen3 4B classifier. We tested
[31 ways to use news](experiments/forecast_transfer/news/forecast/README.md)
on all 59,160 forecast rows, including mornings without news.

The main model uses Qwen3 4B for event type and combines it with
Qwen3-Embedding-0.6B for scope, factual status and company relevance.
A [monthly ridge regression](experiments/forecast_transfer/news/forecast/METHOD.md)
learns from completed v1 errors. Applying half its predicted correction raised
Fisher-z MSE by 0.041% to 0.170% versus v1. All four 95% intervals included
zero. The classifiers use examples from 2026 to label the historical archive.

The [five-session news experiment](experiments/forecast_transfer/news/timing/README.md)
measures unusual industry coverage relative to the prior 63 sessions and
the other four sectors. It uses yesterday’s coverage every morning and adds
today’s only when prior market conditions signal a possible jump. In a
[July–December 2026 replay](docs/forecast_progress.md) across 124 starts,
the adjustment slightly reduced Fisher-z MSE but increased raw correlation MSE
at all four assumed delivery delays. **All four quantitative baselines remain
unchanged.**

### Downstream trading experiments

**Trading research is paused.** The [five-session strategy study](experiments/spread_return/v12/README.md)
tested whether correlation forecasts improved sector selection and stock
picking. Strategy A uses historical correlations. Strategy B adds the earlier
five-session ETF forecast. The hybrid uses A’s sectors and B’s stocks.

On 75 stocks over 103 previously studied sessions, the hybrid earned
**+1.76% after costs**. No portfolio passed all seven benchmark comparisons.
The separate [stock/ETF convergence study](experiments/stock_etf_spread/v2/README.md)
returned −2.73% annualized before costs and −9.78% at two basis points per
side.

### Earlier benchmarks

The [active registry](models/active/registry.json) preserves the original
Long-Q models from the [13-fold study](experiments/quant_training/v2/comparisons/README.md).
XGBoost led both T1 tasks, an Elastic Net/XGBoost blend led T2 ETF, and
Core-22 Lasso led T2 LOO. The [RRES-C6 news correction](experiments/quant_deterministic_news/v4/training/models/rres_coupling6_en/RESULTS.md)
reduced T2 ETF MSE by 1.38% against XGBoost on a separate sample.

The [selection study](experiments/forecast_transfer/selection/README.md)
records the intermediate models and why we froze v1. The final differences
among close contenders were small. All four simultaneous 95% intervals for
the improvement over the [preceding research models](experiments/forecast_transfer/scorecard/through_2c.md)
included zero.

## Next improvements

### Forecasting

**Catch sharp increases in correlation earlier.** The market warning missed
both jump episodes in the July–December replay. We plan to check how well its
probabilities predict jumps across independent episodes and investigate why
the news adjustment helps on one error scale while hurting on the other.

**Test news as it arrives.** Prospective collection began January 2, 2027.
We record the versions received before 09:00 ET and distinguish outages from
quiet mornings. After 65 consecutive usable mornings, the
[validation plan](docs/forecast_roadmap.md) calls for comparing the fixed
five-session rule with v1, yesterday’s coverage alone and deliberately
mismatched sectors. No prospective accuracy results are available yet.

### Trading

**Test whether better forecasts reduce hedging risk after costs.** First hold
stock pairs and volatility estimates fixed and compare forecast-based hedges
with historical hedges on residual variance, turnover and costs. T2 covers
regular hours, while a five-session trade spans four nights. We’ll start with
intraday risk or model overnight covariance separately before testing
[spread risk, trade selection and position sizing](docs/trading_checkpoint.md#after-revising-the-correlation-forecasts).

The [independent 2027 test](docs/trading_checkpoint.md#pending-independent-test)
keeps the original strategies fixed through June 30, with no interim scoring.
Revised strategies need a separate evaluation period.

## Get started

You can run the baseline tests on a CPU with Python 3.12 and the
[quantitative dependencies](requirements-quant.txt). They use synthetic
examples to check model combinations, time ordering, earnings protection and
forecast matching. No provider keys or downloaded data are required.

```shell
git clone https://github.com/GavinHuang0/correlation-forecast.git
cd correlation-forecast
```

<details open>
<summary><strong>Windows · PowerShell</strong></summary>

```powershell
py -3.12 -m venv .venv-training
.\.venv-training\Scripts\python.exe -m pip install --upgrade pip
.\.venv-training\Scripts\python.exe -m pip install -r requirements-quant.txt
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p "test_selection*.py" -v
```

</details>

<details>
<summary><strong>macOS / Linux · shell</strong></summary>

```bash
python3.12 -m venv .venv-training
.venv-training/bin/python -m pip install --upgrade pip
.venv-training/bin/python -m pip install -r requirements-quant.txt
.venv-training/bin/python -m unittest discover -s tests -p "test_selection*.py" -v
```

</details>

To reproduce the results, start with the [data and training guide](docs/reproducibility.md)
and [benchmark instructions](experiments/forecast_transfer/selection/METHOD.md).
The repository includes code, protocols, tests and summary results. Raw provider
data, generated predictions, third-party model weights and credentials stay
outside Git. Review [data licensing](#data-licensing) and copy
[`.env.example`](.env.example) to `.env` for the providers you use.

Once you have the four local forecast CSVs in
`outputs/forecast_transfer/selection/frozen/v1/`, run
`python -m scripts.selection_benchmark` in the training environment to
verify their hashes and row counts against the
[v1 manifest](experiments/forecast_transfer/selection/frozen/v1/manifest.json).
The [news reproduction guide](experiments/forecast_transfer/news/forecast/METHOD.md)
covers the separate model weights, GPU extraction and forecast comparisons.

## Explore the repository

| Start here | What you will find |
|---|---|
| [Research progress](docs/forecast_progress.md) · [Roadmap](docs/forecast_roadmap.md) | Current findings, limitations and planned tests |
| [Quantitative selection](experiments/forecast_transfer/selection/README.md) | Model recipes, matched comparisons and stress tests |
| [News experiments](experiments/forecast_transfer/news/README.md) | Article coverage, classification and forecast evidence |
| [Original methodology](docs/methodology.md) · [Detailed results](docs/results.md) | Target equations, Long-Q model comparisons and the earlier news correction |
| [Registered models](models/active/README.md) · [Registry](models/active/registry.json) | Original quantitative forecasts and the optional RRES-C6 correction |
| [Documentation](docs/README.md) · [Experiments](experiments/README.md) | Research records, reproducibility guides and economic tests |
| [`scripts/`](scripts/) · [`config/`](config/) | Data pipelines, models, protocols and schemas |
| [`tests/`](tests/) · [`annotations/`](annotations/README.md) | Timing and consistency checks, plus reference labels |

## License

The project’s original source code and accompanying documentation are
available under the [MIT License](LICENSE).

### Data licensing

Third-party market data, news articles and model weights remain subject to
their providers’ terms. The MIT License grants no rights to those materials.
To [reproduce the experiments](docs/reproducibility.md), obtain access from
the relevant providers and check their terms for storage, use and redistribution.

### Research disclaimer

This project is for research and educational purposes. Nothing here constitutes
investment advice or a recommendation to trade. Reported returns come from
historical simulations with assumptions about execution, transaction costs and
borrowing. Live results may differ. Past performance does not guarantee future
results.

### Citation

If you build on the code, methods or results, we welcome a citation.

> Huang, Gavin (2027). *Forecasting Stock–Sector Correlation*.
> GitHub. [GavinHuang0/correlation-forecast](https://github.com/GavinHuang0/correlation-forecast).

Include the commit hash or release tag you used so readers can find the
same version. For a specific result, link to the corresponding experiment
report. Citation is optional and separate from the MIT notice requirements.
