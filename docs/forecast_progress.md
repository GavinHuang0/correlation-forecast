# Correlation forecast research through 5H.5 and the timing audit

**The largest gains came at five sessions.** The frozen v1 forecasts cut mean squared error on Fisher-transformed correlations by 14–17% at five sessions and 4–5% at one session. They still underestimate sharp market-wide increases. Better article classification, unusual coverage and event breadth yielded no dependable forecasting gain in 5G–5H.3. Keep all four quantitative benchmarks.

## Four benchmarks for the next experiments

Each number is a percentage reduction in mean squared error against the original registered quantitative forecast, before any news adjustment. ETF measures a stock against its industry fund. Leave-one-out (LOO) measures it against an equal-weighted basket of its other five industry peers.

| Forecast | Frozen v1 model | Fisher z | Raw correlation |
|---|---|---:|---:|
| One session, ETF | Three equally weighted forecasts | 4.14% | 5.82% |
| One session, LOO | Risk-based selection with daily calibration and overnight adjustment | 5.14% | 6.32% |
| Five sessions, ETF | Four equally weighted forecasts | 14.47% | 17.40% |
| Five sessions, LOO | Risk-based selection fitted separately for five sessions | 17.16% | 16.56% |

The [matched comparisons](../experiments/forecast_transfer/selection/chosen.csv) cover 30 stocks, 501 one-session dates and 485 five-session starts from July 2024 through June 2026. We reused these dates for development. The [selection study](../experiments/forecast_transfer/selection/README.md) found that the last improvements over 2C were small enough that all four simultaneous 95% intervals included zero.

## What changed

- **Earnings and bias.** We recovered [advance dates and release sessions](../experiments/earnings_calendar/README.md) for 300 reports. Recent regular-session correlations and a post-earnings adjustment reduced [five-session LOO bias](../experiments/earnings_calendar/peer_bias/README.md). We [protected earnings windows](../experiments/forecast_transfer/protected/README.md) when updating calibration on ordinary days.
- **Industries and history.** The base forecasts blend [75% pooled and 25% industry estimates](../experiments/forecast_transfer/industry/README.md). Adding [20 training stocks](../experiments/forecast_transfer/weighting/README.md) gave inconsistent results. The [2013 price extension](../experiments/forecast_transfer/extension/README.md) supplied longer-history alternatives for four industries. Gaps in SOXX coverage kept semiconductors on the original history.
- **Market shocks.** [Overnight prices](../experiments/forecast_transfer/shocks/README.md) through 08:45 Eastern helped all four forecasts. [Macroeconomic surprises](../experiments/forecast_transfer/macro/README.md) added little beyond those prices. On [jump dates](../experiments/forecast_transfer/selection/robustness/README.md), five-session v1 forecasts still underestimated raw correlation by 0.081 for ETF and 0.097 for LOO. The 23 five-session starts cover only eight episodes.

## What the news can tell us

**5A.** The [coverage audit](../experiments/forecast_transfer/news/coverage/README.md) found selected stories on 98.6% of one-session stock-days, but only 36.2% had a visible company mention. On 1,601 stock-days the sole evidence came through shared stories. Routing also omitted 291 SPY-only articles. [Publication timestamps](../experiments/forecast_transfer/news/events/README.md) cannot establish when a provider first delivered a story or which version existed at 09:00.

**5B.** On [158 matched evaluation articles](../experiments/forecast_transfer/news/README.md), four-group macro-F1 rose from 0.388 for FLAN to 0.620 for Qwen3 4B and 0.631 for Qwen3-Embedding-0.6B. Both used classifiers trained on 50 examples. The 4B model had lower probability error and the small encoder was faster. The references came from full-text GPT labels across only two publishers. No model met all four broader extraction thresholds.

**5C.** The [new router](../experiments/forecast_transfer/news/routing/README.md) preserves explicit company involvement within shared stories. It recovered 1,601 one-session and 1,549 five-session stock-days for the company stream. A separate queue recovered all 291 SPY-only omissions. The extra headlines covered two additional one-session jumps and no five-session jumps.

**5D.** The [new reference](../experiments/forecast_transfer/news/reference/README.md) covers 320 excerpts from four publishers. On 241 exact input matches the revised route recovered 139 of 149 central company links, up from 76. Most of the market-wide candidates described market reactions. The labels are AI judgments, with 80 duplicate reviews. The primary 5E partition separates 160 development articles from 133 later examples after removing cross-period groups.

**5E.** On the [133 later articles](../experiments/forecast_transfer/news/extractors/README.md), averaging Qwen3 4B and Qwen3-Embedding-0.6B probabilities yielded 0.680 mean macro-F1 across event, scope and factual status. The 4B model alone scored 0.649 overall and led on event type. On the 77 identical inputs with archived FLAN scores, event macro-F1 rose from 0.468 to 0.839 with a classifier trained on the earlier Qwen3 4B representations. The blend missed all four previews. Distinguishing repeats from updates remains unreliable.

**5F.** [Additional sources](../experiments/forecast_transfer/news/providers/README.md) varied in depth and timeliness. With earnings excluded, 8-K filings added 300 one-session and 294 five-session stock-days to the two-year comparison. A narrower overnight screen added 104 at each horizon. In May–June 2026, Fiscal.ai via Alpaca increased one-session company-name coverage from 44.7% to 79.4%. Some reports recapped events weeks earlier. The account provided too little history for the full comparison. Alpha Vantage required paid access and a review of its limited cache did not warrant a purchase.

**5G.** The [matched forecast study](../experiments/forecast_transfer/news/forecast/README.md) compared 31 designs and three negative controls over all 59,160 rows. The main Qwen combination raised Fisher-z MSE by 0.041% for one-session ETF, 0.084% for one-session LOO, 0.138% for five-session ETF and 0.170% for five-session LOO. All four 95% intervals included zero. Industry-level differences accounted for about three quarters of the five-session deterioration. News helped on jump starts outside the spring 2025 shock, though a one-session delay beat current news at both five-session targets after spring was excluded from training and evaluation. Filings and the short Fiscal.ai transfer did not justify a change. These retrospective tests preserved all 8,744 earnings-protected rows.

**5H.1–5H.3.** The [coverage and timing study](../experiments/forecast_transfer/news/relative/README.md) measured unusual reporting relative to 63 earlier sessions, counted shared and isolated company coverage and tested whether today's reports added information to yesterday's. The current Qwen hybrid reduced one-session ETF Fisher-z MSE by 0.0014% and raised it by 0.0356%, 0.1940% and 0.2128% on one-session LOO, five-session ETF and five-session LOO respectively. The small gain disappeared in a refit excluding spring 2025. Adding today's full inputs to yesterday's raised error on all four targets with direct or hybrid weights. Lagged relative industry coverage merits independent observation, though rotating industry labels sometimes did better.

**Historical timing and 5H.4–5H.5.** The [free-source audit](../experiments/forecast_transfer/news/timing/README.md) found 239 earnings publication minutes, seven formal filing amendments and selected pre-cutoff web snapshots. It could not establish feed receipt or full article histories. In a limited 5H.4 test, adding an interaction between a same-date filing and the peer-relative overnight gap contributed less than 0.002% in either direction on all four targets. In 5H.5, using yesterday's unusual industry coverage normally and both mornings on a prior-market warning reduced five-session Fisher-z MSE by 0.053% for ETF and 0.043% for LOO at a simulated one-hour delay. Some incorrect industry assignments did better on raw error. Keep all four v1 forecasts. Validate receipt and version histories prospectively.

The [frozen research benchmarks](../experiments/forecast_transfer/selection/frozen/v1/manifest.json) remain separate from the [active registry](../models/active/registry.json). [Trading](trading_checkpoint.md) remains paused and the independent 2027 holdout remains sealed. See the [research roadmap](forecast_roadmap.md) for the next tests.
