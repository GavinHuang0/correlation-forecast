# Macroeconomic surprises and stock correlations, experiments 3A–3D

**Keep the four [2C validation choices](../scorecard/through_2c.md).** We could reconstruct expectations for every comparable monthly release for free. Once the 08:45 price response was available, broad macroeconomic surprises added little to the one-session forecasts and raised five-session errors. The largest weakness remains the failure to anticipate abrupt increases in market-wide correlation. Only one of the 23 five-session jump starts coincided with a newly available report.

[Matched first releases and dated expectations](enhanced/matched.csv) · [Fed observations](inputs/fed.csv) · [Test plan](PLAN.md) · [Methods and reproduction](METHOD.md) · [Verification](verification.json)

## What changed across the four forecasts

We scored the original 30 stocks in four successive half-years from July 2024 through June 2026. ETF means correlation with the sector ETF. LOO means correlation with the other stocks in the industry basket, excluding the stock itself. The 2C references use the overnight correction at one session and add a blend driven by lagged conditions at five. All results below are validation results on dates already used in earlier research.

Each number is a **percentage reduction in mean squared error on Fisher-transformed correlation** relative to the corresponding 2C reference. Positive is better. A gain of 0.03% saves about three parts in ten thousand of total squared error. The columns are alternatives and should never be added.

| Forecast | 3B, weekly survey [95% interval] | 3B, gaps filled | 3C, gaps filled and SPY interactions | 3D, gaps filled and excess jump size transferred |
|---|---:|---:|---:|---:|
| One-session ETF | +0.028% [−0.039, +0.102] | +0.032% | +0.027% | +0.0017% |
| One-session LOO | −0.001% [−0.070, +0.071] | +0.005% | −0.0004% | +0.0012% |
| Five-session ETF | −0.026% [−0.097, +0.048] | −0.016% | −0.022% | +0.0013% |
| Five-session LOO | −0.042% [−0.111, +0.045] | −0.037% | −0.041% | +0.0011% |

The main experiment uses a consistent weekly source. We then filled the missing forecasts with dated publications, rebuilt the surprise scales, refit all three main comparisons and rechecked the competing fixed 25% history blend. All four 3B intervals also span zero after filling gaps. On the fixed blend the supplemented 3B changes were +0.032%, +0.004%, −0.010% and −0.029%, respectively. Scoring raw correlation gave the same practical decision.

[Main scores with 10- and 20-session blocks](stock/scores.csv) · [Full coverage and competing blend](enhanced/scores.csv) · [Absolute errors](stock/metrics.csv) · [By sector and event](stock/segments.csv) · [Omitting individual dates](stock/omissions.csv)

## 3A. What is available for free

* **Official outcomes.** The [BLS archive](bls/README.md) covers 159 reports from January 2022 through June 2026. It contains 316 comparable readings for headline and core CPI, headline and core PPI, payroll growth and the unemployment rate. The [December 18, 2025 CPI release](https://www.bls.gov/news.release/archives/cpi_12182025.htm) lacked a monthly comparison because the October observation was missing. We left both monthly readings absent. We also checked the upper end of the target range in 36 scheduled FOMC statements.
* **Advance expectations.** From 115 [First Trust weekly reports](https://www.ftportfolios.com/Retail/Commentary/CommentaryArchiveList.aspx?CommentaryCategoryCode=ECONOMIC_RESEARCH&CommentaryTypeCode=MMO), we extracted 302 Bloomberg consensus estimates published one to four calendar days in advance. A separate [layout and timing audit](input_audit/README.md) reproduced all 302. [Supplemental reports](supplement/README.md) supplied 14 more, including seven during evaluation. All 136 comparable evaluation readings have a dated forecast. These estimates can differ from the final median just before publication. Three historical articles were checked via indexed copies.
* **Independent checks.** The [two economic calendar files](calendar/README.md) agree with the official outcomes on all 352 observations and with each other on 319 expectations. Their files lack evidence of when each forecast was first visible. We used them for sensitivity tests. The reaction to an announced policy target alone has little variation, with just two misses in 36 meetings and one in evaluation.
* **Policy.** We used [San Francisco Fed futures repricing](fed/README.md) during the policy statement and press conference to measure changes in the expected rate path. We included it on the next trading morning. It is a market-based proxy. The public workbook was compiled later, so real-time delivery remains unverified.

## 3B. Which announcements contributed

The broad model uses signed and absolute surprise sizes after controlling for release type and pre-open market movements. The primary weekly model had usable values on 81 of 85 report dates. Dated supplements increased coverage to 84. One-session ETF improved in every half, though the pooled gain was small and the interval was wide. Both five-session estimates lost in three of four halves using the primary source.

| Subset of forecast dates, weekly model | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| All 85 report dates | +0.182% | −0.008% | −0.145% | −0.235% |
| CPI, 23 dates | −0.466% | −0.543% | −0.453% | −0.518% |
| PPI, 23 dates | +0.812% | +0.464% | +0.747% | +0.606% |
| Jobs, 23 dates | +0.342% | +0.283% | −0.250% | −0.350% |
| Fed, 16 dates | −0.069% | −0.414% | −0.526% | −0.695% |
| All dates except April 4, 2025 | +0.028% | −0.003% | −0.021% | −0.043% |

These are subsets of one common model. Each row has its own error denominator. The table describes historical performance without establishing that a particular release caused a market move.

**PPI warrants a narrowly defined follow-up.** After seeing the pattern, we fit a model that adds only PPI surprises to the shared calendar and price controls, applying the change only on PPI mornings. With all 23 dates it saved 0.038%, 0.023%, 0.031% and 0.026% across all dates. The one-session ETF pointwise interval excluded zero, but the simultaneous interval included zero. Training exclusively on PPI dates with both surprise features reduced the five-session LOO gain to −0.004% on the original 22 eligible dates. The signed-only version was positive across the four forecasts. This result was selected after examining multiple reports and needs fresh dates. [PPI follow-ups and stale-value checks](followup/scores.csv)

The two retrospective calendar sources raised the one-session ETF gain to 0.059% and 0.055%. Both left the five-session estimates negative. The forecast source matters at this scale, and no conclusion requires purchasing a consensus feed.

## 3C. Does price confirmation help?

Adding interactions with SPY's 08:30–08:45 reaction reduced the weekly survey model's gain by 0.003, 0.005, 0.002 and 0.003 percentage points in table order. Stock and sector interactions gave mixed results. Carrying surprises forward for three or five sessions raised error on all four targets.

The **calendar and price controls alone** were more interesting at five sessions. Applied as a direct correction on eligible days, they saved 0.059% for ETF and 0.108% for LOO, winning three halves each. With the full archive the gains were 0.051% and 0.113%. Both intervals span zero. Excluding March 24–April 11, 2025 left 0.005% and 0.076% in the primary experiment. The one-session versions lost ground. This is a contender for a five-session comparison in experiment 4.

## 3D. Can surprises warn us of a jump?

A jump means the realized mean correlation across the 435 stock pairs rises by at least 0.15 relative to the previous five sessions. We tested the future mean, probability of a jump and expected size above the threshold. The comparison here uses lagged data, overnight prices and announcement indicators as the market reference.

| Market error reduction | One session, weekly | One session, filled | Five sessions, weekly | Five sessions, filled |
|---|---:|---:|---:|---:|
| Mean correlation MSE | −0.778% | −0.872% | −0.424% | −0.392% |
| Jump probability Brier score | +0.096% | −0.161% | −0.084% | −0.076% |
| Expected excess MSE | +0.520% | +0.338% | −0.009% | −0.008% |

Only seven of 40 one-session jumps and **one of 23 five-session starts** coincided with a first eligible release date. On April 4, 2025, the lone five-session case, the primary surprise model moved the predicted probability from 3.22% to 3.42%. Average correlation rose from 0.360 to 0.796. Removing that date left the broad stock result essentially unchanged and no overlapping five-session jump starts for measuring detection on report mornings. A future release inside the next five sessions is unknown at forecast time.

The earlier 2B model still ranked jump risk better at both horizons. Transferring changes in expected excess to the four stock forecasts saved less than 0.003% each when controlling for the SPY reaction. Using expected excess to change the blend weight was also unconvincing. Keep 2B for monitoring and the existing 2C stock forecasts for model selection.

[Jump estimates, uncertainty and warnings](jump/README.md) · [Full-coverage market checks](enhanced/market.csv)

## Decision

Move to experiment 4 with the [existing shortlist](../scorecard/through_2c.md). Keep the five-session calendar and price correction as a challenger. Freeze the PPI rule for independent evaluation, with no further selection on these same 23 dates. The 2027 holdout, registered models and trading pause are unchanged.
