# How long does the earnings effect last?

The [five-session peer follow-up](../peer_bias/README.md) tests the calibration
issue below. With regular-session history and recalibration, the first
forecast after earnings benefited even after controlling for peer reports.

**Most of the forecast error associated with earnings disappears after two trading sessions.**
For a one-session forecast, test the same correction on days +1 and +2. For a
five-session forecast against a sector ETF, test only the forecast starting
on +1. For five-session forecasts against sector peers, test average bias
separately before adding a post-earnings feature. These are candidates for
validation on new dates. The active models and trading experiments are unchanged.

Day 0 is the first affected session, usually the release day for a premarket
announcement or the next trading day for an after-close release. The window
selects **forecast start dates**. A five-session forecast starting on +1 covers
+1 through +5. A two-session window also adjusts the forecast covering +2
through +6. Forecasts that contain day 0 already have an earnings indicator.

## How the effect fades

Across 300 reports for 30 companies on 172 reaction dates from January 2024
through June 2026, realized one-session correlations were about 0.12 below
same-day sector controls on +1 and 0.07 below on +2. A smaller gap remained
on +3. By then the forecasts already reflected much of it.

The table shows the **extra forecast error** of the reporting stock relative
to eligible stocks in its sector that day. Positive numbers mean greater
overprediction, measured as predicted minus realized Fisher z. ETF targets
measure correlation with a sector fund. Peer targets measure correlation
with the other five stocks in the sector. The same-day comparison is a
separate diagnostic for each target.

| Forecast | +1 | +2 | +3 | Mean, +3 to +20 | 95% interval for that mean |
|---|---:|---:|---:|---:|---:|
| One session, ETF | 0.1105 | 0.0706 | 0.0197 | −0.0010 | [−0.0062, 0.0040] |
| One session, peers | 0.1079 | 0.0747 | 0.0168 | 0.0022 | [−0.0025, 0.0077] |
| Five sessions, ETF | 0.0595 | 0.0109 | −0.0100 | 0.0007 | [−0.0049, 0.0058] |
| Five sessions, peers | 0.0846 | 0.0277 | −0.0014 | 0.0010 | [−0.0037, 0.0056] |

In [the daily profile](profile_ex_post_only.csv), the simultaneous 95% bands
across days +1 through +30 exclude zero for positive extra error only on +1
and +2 for both one-session targets and five-session peers, and only on +1
for five-session ETFs. This describes where the evidence is strongest. It
cannot rule out small effects later. The raw correlation gaps on +3 were
−0.0346 and −0.0298 for one-session ETF and peer targets.

We used realized reaction dates only to measure the profile. Controls exclude
the focal stock and any stock with a known reaction from two sessions ago
through four sessions ahead. We omit unmatched comparisons and exclude
origins with a new reaction in the next four sessions. The one-session profile
has 254 matched observations on +1 and 272 on +2. Five-session counts are 251
and 270. The profile includes partial event histories at sample boundaries.
Earnings clustering and sector spillovers limit causal interpretation.

## Forecast experiments

The baseline (`fixed`) adds the [completed calendar](../sessions/README.md)
and stock intercepts centered within each sector to the archived quantitative
forecasts. We refit those controls with each added feature. The table uses
only advance notices to start the post-earnings window, leaving the
contemporaneous calendar unchanged. Each number is the percentage reduction
in pooled Fisher-z mean squared error versus the same baseline with no
post-earnings correction. Positive values mean lower error.

| Sessions after day 0 | One, ETF | One, peers | Five, ETF | Five, peers |
|---:|---:|---:|---:|---:|
| 1 | 0.1430 | 0.1541 | **0.0687** | 0.0000 |
| 2 | **0.2129** | **0.1807** | 0.0518 | −0.0190 |
| 3 | 0.1552 | 0.0916 | −0.0114 | −0.0129 |
| 4 | 0.1107 | 0.0599 | −0.0477 | −0.0061 |
| 5 | 0.0738 | 0.0274 | −0.0787 | 0.0127 |
| 7 | 0.0430 | −0.0365 | −0.1467 | 0.0375 |
| 10 | 0.0379 | −0.0822 | −0.2370 | 0.2344 |
| 15 | −0.0115 | −0.1442 | −0.4010 | 0.4640 |
| 20 | −0.0633 | −0.1854 | −0.4503 | 0.5204 |
| 25 | −0.0633 | −0.1936 | −0.3031 | 0.5305 |
| 30 | −0.0012 | −0.1729 | −0.1808 | 0.6620 |

Each of the three highlighted windows won four of five half-years. Their
[simultaneous 95% intervals](windows.csv) across the 11 widths were
[0.047%, 0.379%], [0.017%, 0.344%] and [0.021%, 0.117%], respectively,
in order of forecast columns. All three stayed positive when any one sector
was left out of scoring. The [conditional results](conditional.csv) show
why the full-sample gains are small. On just the 600 affected one-session
stock-days, error fell 6.59% for ETFs and 5.31% for peers. On the 297
affected five-session ETF forecasts, it fell 4.48%.

**Does day +2 help beyond +1?** On the one-session ETF target it reduced
error another 0.070% in a direct comparison, winning all five halves
(pointwise 95% interval 0.007% to 0.146%). For peers the estimate was
0.027% [−0.042%, 0.103%], with three wins. A common two-session rule is
reasonable to test, though the peer result is consistent with either one
or two sessions. For the five-session ETF target the second day cost
0.017% [−0.040%, 0.002%].

### Why the long window is misleading for five-session peers

Even on days +31 to +45, the baseline underpredicted peer correlation by
0.034 Fisher z on average. On +2 the model still underpredicted by 0.025
in absolute terms despite overpredicting *relative* to other stocks.
A broad window can absorb part of the common bias.

- The 30-session notice window gained 0.662% with a pointwise 95% interval
  of −0.315% to 1.922%. After adding a common intercept to both models,
  the incremental gain became −0.342% [−0.701%, 0.110%].
- Using the earlier notice-or-filing trigger, the stock's own 30-session
  window gained 0.632%. Rotating the window to another stock in the same
  sector gained 0.686%. The direct difference was inconclusive. Adding a
  common intercept changed the own-stock result to −0.363%. Including
  weekday effects as well gave −0.360%.
- The intercept alone gained 1.071% [−0.294%, 2.528%]. After this adjustment,
  the +1 notice window added 0.060% [0.024%, 0.111%], with four half-year
  wins. Its simultaneous lower bound across widths was only 0.0008%.
  The joint change versus the original baseline gained 1.130%
  [−0.227%, 2.595%]. Validate calibration and the one-day adjustment
  separately before adopting either.

### Robustness and selection

The [previous experiment](../sessions/README.md) started a post window after
either a scheduled reaction or an eligible overnight filing. That gave 322
one-session +1 signals versus 300 from notices alone. We kept all filing
signals in that version, including extras. With this trigger the two-day
window gained 0.187% and 0.154% on the one-session targets. The one-day
window gained 0.054% for five-session ETFs and lost 0.012% for five-session
peers. Filing-only checks agreed on the short duration. Separating the
coefficients for +1 and +2 changed the one-session gains by less than 0.01
percentage point. Exponential half-lives of 0.5, 1, 2, 3 and 5 sessions
gave no consistent advantage. The +31 to +32 placebo lost accuracy on
both one-session targets and five-session ETFs.

We also [selected widths](selection.csv) using only the accumulated earlier
evaluation halves, with no correction available as an option. The four later
halves produced these results for notices and the original baseline.

| Forecast | Widths chosen in order | Gain vs no window | Pointwise 95% interval |
|---|---|---:|---:|
| One session, ETF | None, 2, 2, 2 | 0.221% | [0.113%, 0.384%] |
| One session, peers | 30, 30, 2, 2 | −0.118% | [−0.487%, 0.263%] |
| Five sessions, ETF | 2, 1, 1, 1 | 0.078% | [0.047%, 0.132%] |
| Five sessions, peers | 3, 15, 30, 15 | 0.377% | [−0.450%, 1.365%] |

The unstable peer choices argue against automatically picking the best
historical width. This study reuses dates that motivated the next-day
hypothesis. The notice-only sweep and calibration checks were follow-ups.
Even with chronological fitting, this is exploratory evidence.

## Reproduction

From the repository root with the archived forecasts and the release-session
study outputs available, run

```powershell
.\.venv-training\Scripts\python.exe -m scripts.earnings_persistence
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_earnings*.py'
```

- The [runner](../../../scripts/earnings_persistence.py) uses the full trading
  calendar to count sessions since the latest strictly earlier one-day signal.
  It never starts a post window from a five-session look-ahead flag. Notices
  must be available before 09:00 New York time. Eligible overnight Item 2.02
  filings have a 30-minute availability delay. The contemporaneous calendar
  also retains the 13- and 52-week fallback projections.
- Each of five half-year fits uses only earlier, fully observed labels.
  [Training dates](training.csv) begin in November 2022, with less complete
  early notice coverage. The 73,800 test rows comprise 18,750 per one-session
  target and 18,150 per five-session target. The last four start dates in
  each half are absent for five-session targets. The runner checks
  [input fingerprints](inputs.json) for the calendar and reproduces the
  earlier predictions with and without the one-day feature.
- The [analysis](../../../scripts/earnings_persistence_analysis.py) draws
  2,000 paired moving-block samples within halves, keeping all stocks
  together and using ten forecast dates per block to capture overlapping
  targets. [Windows](windows.csv) also reports 20-date sensitivity intervals.
  Simultaneous intervals use the maximum absolute standardized, centered
  bootstrap deviation within one target, reference and signal across 11
  widths, or within one daily profile across 30 days. Other intervals are
  pointwise. These checks do not cover all exploratory analyses or uncertainty
  in historical source recovery.
- [Scores](scores.csv) includes direct comparisons, fold results, Fisher-z
  and correlation RMSE. `base` is the active forecast, `plain` omits stock
  effects, `level` adds a common intercept to `fixed`, and `adjusted` adds
  weekday effects to `level`. A suffix such as `_w02` uses the combined
  trigger and `_notices2` uses only notices for the post window.
  [Sector results](sectors.csv) exclude one sector at scoring time.
  Local predictions are in `outputs/earnings_calendar/persistence/predictions.parquet`.
