# Training weights, similar stocks and longer histories

**Keep the original 30 stocks and the current 75% pooled / 25% industry forecasts for all four targets.** The extra 20 stocks produced small one-session gains that varied by test period. Neither five-session forecast improved at any fixed positive weight with the usual tuning. The strongest case for adding stocks was five-session LOO with only two years of training data. We already have enough history to beat that model using the original 30.

We completed 1B.2, 1B.3 and the part of 1C supported by the existing archive. The extension back to 2005 remains open. The [plan](PLAN.md), [methods and reproduction commands](METHOD.md) and [historical data audit](history/SOURCES.md) describe the scope.

## What stayed fixed

The four evaluation halves span July 2024 through June 2026. Each compares the same 30 stocks across five industries. ETF targets use the sector fund. LOO targets use the other five original stocks at equal weight. Extra companies contributed only to fitting and validation. Their histories did not enter the original peer baskets or market features. No new earnings calendar was built for them. There are 15,030 observations per one-session target and 14,550 per five-session target. All 8,744 protected earnings forecasts match the earlier predictions exactly.

The primary score is the percentage reduction in **Fisher-z mean squared error** after calibration. Positive numbers mean lower error. Unless indicated, the reference is the six-stock-per-industry blend fitted with the same settings search and all eligible history. Its errors in the order below are 0.126514, 0.132698, 0.045737 and 0.051227. Percentages are relative changes in error, not changes in correlation.

## 1B.2 and 1B.3 — how much weight to give additional companies

Each original training observation retains weight one. The first four rows assign the indicated weight to each of the 20 additions. For example, 50% gives each added company half as much influence in the objective as an original company, about a quarter of total weight on complete dates. The last two rules assign the same total weight per industry as 50% but favor similar companies.

| Training rule | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| 25% | +0.084% | +0.109% | −0.057% | −0.022% |
| 50% | +0.176% | +0.036% | −0.170% | −0.046% |
| 75% | +0.187% | +0.084% | −0.156% | −0.015% |
| 100% | +0.160% | +0.123% | −0.203% | −0.053% |
| Chosen on earlier validation | −0.070% | −0.061% | −0.017% | +0.094% |
| Closest two per industry | +0.139% | +0.199% | −0.001% | −0.058% |
| Gradual similarity weights | +0.067% | +0.135% | −0.134% | −0.025% |

### Fixed weights

One ETF peaked at 75% with a pointwise 95% interval of [−0.139%, +0.488%]. One LOO peaked at full weight [−0.128%, +0.428%]. Each won two of four half-years. Excluding the first half of 2025, the gains changed to −0.141% and −0.069%. Against the [earlier six-stock models with more extensive tree tuning](../industry/README.md), the gains were +0.100% and +0.083%. Both intervals include zero.

Five ETF deteriorated by 0.203% at full weight [−0.401%, −0.017% in gain units]. Its simultaneous interval across the weight comparisons includes zero. Holding the original hyperparameters fixed during refits gave five LOO small gains of 0.039% to 0.060%. Five ETF still lost at every positive weight. Adding companies only to the pooled or only to the industry component produced no clear gain against the original blend.

The fully independent five-session LOO models benefited more. At 75% they improved over their own six-stock control by 0.808% [0.145%, 1.661%], winning all four halves. Their MSE of 0.051524 still exceeded the original blend's 0.051227 by 0.58%. Extra observations helped this weaker model without closing the gap.

[Uniform scores](uniform/evidence/scores.csv) · [Absolute metrics](uniform/evidence/metrics.csv) · [Period and sector checks](uniform/evidence/segments.csv) · [Component checks](branch/scores.csv)

### Selecting weights from earlier validation

The [selection rule](uniform/choices/) scored the five candidate weights using only the original 30 stocks in the preceding validation period. Five LOO chose 100%, 0%, 0% and 0% in chronological order. Its gain of **0.094%** [0.020%, 0.242%] came from the last three halves, when it had already returned to the six-stock base model. The gain on raw correlation MSE was 0.045% [−0.043%, 0.187%].

To isolate calibration, we kept the same choices and switched between models that each used their own previous errors. The gain fell to 0.001% [−0.106%, 0.112%]. Recalibrating the selected sequence gained 0.094% against that switch. Earlier choices changed the error history used for subsequent forecasts. A direct test of how long calibration retains past errors is more promising than adopting this weight selector.

[Calibration comparisons](uniform/evidence/calibration_paths.csv) · [Half-year results](uniform/evidence/calibration_folds.csv)

### Selecting similar companies

The different outcomes across forecasts and model types justified 1B.3. For every industry, target and training cutoff, we ranked the four additions by how closely their historical correlation labels tracked the original six in movement, level and dispersion. We used only completed dates before validation. The [two rules](similarity/METHOD.md) give weights of 1, 1, 0, 0 or 0.875, 0.625, 0.375, 0.125 in descending similarity order.

One LOO had the best result. Selecting the closest two improved 20 of 30 stocks, four of five industries and three of four halves. Its gain of **0.199%** [−0.108%, 0.563%] fell to 0.039% excluding 2025 H1 and 0.013% on raw correlation MSE. It beat uniform half weighting by 0.163%, the average loss from two predefined eight-stock groups by 0.097%, and the earlier tuned model by 0.159%. Each interval includes zero.

On the 40 one-session jump dates the closest two improved LOO by 1.913% and worsened ETF by 1.317%. The LOO gain on other dates was only 0.024%. These groups use realized outcomes and cannot guide a forecast in advance.

[Rankings](similarity/choices/) · [Similarity scores](similarity/evidence/scores.csv) · [Subgroups](similarity/evidence/segments.csv)

## 1C — how training history changes the value of additional stocks

The current models used two years, five years or all eligible history at six, eight and ten stocks per industry. Each eight-stock result averages losses from two complementary pairs of additions. All eligible stocks received unit weight. This keeps the comparison independent of which weight happened to win in 1B.2. The first three columns compare **ten against six at the same history length**. The last column measures the benefit of extending history at ten stocks.

| Forecast | 2 years | 5 years | All history | All vs 2 years at ten |
|---|---:|---:|---:|---:|
| One ETF | −0.132% | −0.153% | +0.160% | +1.016% |
| One LOO | +0.006% | −0.224% | +0.123% | +1.434% |
| Five ETF | −0.049% | −0.454% | −0.203% | +2.329% |
| Five LOO | +0.954% | −0.132% | −0.053% | +3.944% |

With two years of training, eight and ten stocks improved five LOO by 0.663% and 0.954% [0.160%, 1.613% for ten]. For ten, the benefit was 1.007 percentage points larger than with all history [0.200, 1.609]. The gain shrank to 0.195% outside 2025 H1 and to 0.103% on raw correlation MSE. The two-year ten-stock model still had **4.161% higher error** than six stocks with all history.

At six stocks, five years of training edged out all history by 0.045%, 0.040%, 0.143% and 0.295% in table order. Each won two halves and all intervals include zero. Both five-session gains reversed when excluding 2025 H1. This leaves the expanding history as the default.

The [controlled ridge grid](history/grid/README.md) adds one- and three-year windows. At ten stocks, all history beat one year by 2.121%, 1.840%, 8.528% and 7.014% respectively. The extra stocks did not reliably compensate for lost training years. Neither study establishes the benefit of data older than the current archive.

[Current model scores](history/evidence/scores.csv) · [Absolute metrics](history/evidence/metrics.csv) · [Subgroups](history/evidence/segments.csv) · [Differences across histories](history/evidence/interactions.csv)

### Limits on longer histories

Prices start in January 2016. After 500 warm-up sessions, usable labels start December 28, 2017, providing roughly 6½ to 8 years before the evaluation halves. We could not verify a free, reusable archive with adequate older coverage. A [timestamp audit](history/SOURCES.md) checked three months in 2005, 2008 and 2015. In January 2005, even allowing any six available stocks per industry, the semiconductor fund and stocks supplied zero complete five-session windows. No external prices were included. We did not estimate 12- or 20-year models, invent returns before listing, or expand beyond ten stocks per industry.

If usable earlier prices become available, start with Financials and Industrials after mapping historical identifiers. For the other industries, evaluate changing historical peer membership separately from training length. Keep the original evaluation baskets fixed.

## Verification and decision

[Verification](verification.json) checked 97 hashes, 2,496 fit records and 2,672 score comparisons. The zero and full weight forecasts reproduced 1B.1 to within 10⁻¹⁰ before and after adjustment. The ridge study has its own checks. Pointwise intervals use 2,000 paired ten-date block resamples within half-years. The score files also include twenty-date blocks and simultaneous intervals within comparison families. The same retrospective sample and surviving companies have supported many experiments, so small differences need fresh confirmation.

Keep all four current research forecasts unchanged. Retain the extra panel for testing short-history forecasts and revisit the calibration history separately. Trading remains paused. Registered models and the reserved 2027 period were untouched.
