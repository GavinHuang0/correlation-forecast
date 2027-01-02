# 1F — Adding an earlier year and a financial crisis sample

**Free data supported an actual test for Financials and Industrials.** Adding 2015 helped the five-session peer forecast on ordinary market dates. It worsened every forecast on correlation jumps. Adding late 2008 alone increased aggregate error on all four forecasts. The evidence favors another small free replication before buying a long archive.

The [pilot](METHOD.md) uses the original 12 stocks across the two industries and their sector funds. Each forecast keeps the same five peers or fund. We fit ridge on lagged 1-, 5- and 21-session realized correlations, blending 75% pooled and 25% industry estimates. This reduced model accommodates short historical blocks. The full models require a 500-session warm-up and use additional inputs and calibration, so any benefit for them remains untested.

## Results

Positive entries are percentage reductions in Fisher-z mean squared error against the same lag model trained on local 2016-onward data. All four variants use the same local test observations. The primary period spans July 2024 through June 2026. Brackets give paired 95% pointwise intervals.

| Forecast | Add 2015 | Halves won | Add Aug–Dec 2008 | Add both |
|---|---:|---:|---:|---:|
| One ETF | +0.063% [−0.018, +0.172] | 4/4 | −0.025% | +0.035% |
| One LOO | +0.031% [−0.049, +0.133] | 2/4 | −0.052% | −0.022% |
| Five ETF | +0.336% [−0.111, +0.837] | 2/4 | −0.012% | +0.300% |
| Five LOO | +0.195% [−0.018, +0.458] | 3/4 | −0.134% | +0.055% |

No positive primary gain has a Fisher-z interval excluding zero. The five ETF result fell to −0.028% after removing 2025 H1 and was −0.063% on raw correlation MSE. The five LOO improvement from adding 2015 remained +0.075% outside 2025 H1 and was +0.142% [0.051%, 0.260%] on raw correlations across the four test halves.

Over **all 13 halves from January 2020 through June 2026**, five LOO improved by **0.246%** [0.086%, 0.410%] with 2015, winning nine halves. It improved in both Financials (+0.096%) and Industrials (+0.419%). On raw correlations it gained 0.354% [0.242%, 0.506%] in aggregate and won 12 halves. The 2008 sample alone increased five LOO error by 0.134% and won just one half. These overlapping historical comparisons are exploratory. The full period includes the primary period.

### Market-wide jumps

The original 30-stock jump definition identifies 40 one-session dates and 23 five-session origins in the primary period. Overlapping windows can belong to one episode. This split uses realized outcomes only for evaluation.

| Forecast | 2015, jumps | 2015, other | 2008, jumps | 2008, other |
|---|---:|---:|---:|---:|
| One ETF | −0.179% | +0.095% | +0.051% | −0.036% |
| One LOO | −0.466% | +0.097% | −0.091% | −0.046% |
| Five ETF | −0.412% | +0.440% | +0.174% | −0.038% |
| Five LOO | −0.366% | +0.278% | +0.068% | −0.165% |

Adding the crisis block offered small jump improvements for three targets while hurting all four outside jumps. Adding both blocks worsened all four on jumps. The calendar year and the crisis sample differ in size, vintage and market state. This comparison cannot isolate the effect of training on crises.

## Data checks

The [public minute archive](https://huggingface.co/datasets/Ashutosh53/OHLCV-1m) provided every requested regular-session quarter-hour for all 14 symbols after accounting for early closes. The [transfer](transfer.csv) used 1.126 GB across 18 months. The local extraction, logs and predictions occupy about 7.7 MB. Historical bars are retained only in the ignored local output directory.

| Block | Sessions | Nonempty quarter-hours / expected | Last minute present | Usable one / five-session dates per stock |
|---|---:|---:|---:|---:|
| 2015 | 252 | 91,392 / 91,392 | 90,657 | 231 / 227 |
| Aug–Dec 2008 | 106 | 38,248 / 38,248 | 38,207 | 85 / 81 |
| Jan 2016 | 19 | 6,916 / 6,916 | 6,908 | Overlap check only |

January 2016 quarter-hour return correlations with local Alpaca ranged from 0.987 to 0.999. The largest individual discrepancy was 115 basis points for UNP. Mean absolute correlation-label differences by sector and benchmark ranged from 0.007 to 0.018 at one session and from 0.004 to 0.007 at five. The separate [IBM check](../sources/README.md) offers evidence about an additional month and company. Agreement in sampled months cannot establish consistency through the financial crisis. Prices, historic identifiers and corrections are not fully verified. No public prices entered the test targets.

This pilot adds two self-contained blocks. It leaves 2009–2014 uncovered and cannot support a claim of continuous history back to 2008. It uses two industries selected for apparent historical availability and current survivors. I would retain the primary archive and check five LOO next with a contiguous free backfill for these sectors, then evaluate additional sectors where the original six names actually traded. The result does not justify a paid acquisition by itself.

[Methods and commands](METHOD.md) · [Interval coverage](coverage.csv) · [Training support](support.csv) · [Bar overlap](overlap_bars.csv) · [Label overlap](overlap_labels.csv) · [Fits](fits.csv) · [Summary](summary.csv) · [All scores](scores.csv) · [Jump results](jumps.csv) · [Verification](verification.json)
