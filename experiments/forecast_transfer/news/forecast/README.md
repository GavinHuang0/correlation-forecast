# 5G. Do better news labels improve correlation forecasts?

**Keep the four frozen v1 forecasts.** None of the 31 news feature sets reliably reduced error relative to v1. The main Qwen model raised mean squared error slightly for each forecast. Its intervals include zero on both evaluation scales. The strongest reason to reconsider the design is that shifting the same news back one session worked at least as well on average.

[Study plan](PLAN.md) · [Feature definitions](FEATURES.md) · [Methods and reproduction](METHOD.md) · [All comparisons](eval_scores.csv) · [Jump episodes](episode_summary.csv) · [Verification](verification.json)

## Main result

The study covers July 2024 through June 2026 for the same 30 stocks. Each stock is compared to its industry ETF and to the other five members of its industry (LOO). The two horizons have 501 dates and 485 starts. All 59,160 rows are retained, including warm-up and no-news days. All 8,744 protected earnings rows keep their exact v1 predictions.

The main model uses Qwen3 4B event probabilities and the average of 4B and 0.6B probabilities for direct company involvement, scope and factual status. We trained a separate monthly ridge correction for each target on completed v1 errors, applied at half strength. The scores below are **percentage reductions in MSE versus v1**. A negative score means the forecast got worse. Intervals use 2,000 paired 10-session block resamples. The last column counts half-years with lower Fisher-z error.

| Forecast | Fisher z | Pointwise 95% interval | Raw correlation | Winning halves |
|---|---:|---:|---:|---:|
| One session ETF | −0.041% | [−0.154%, +0.064%] | −0.029% | 1/4 |
| One session LOO | −0.084% | [−0.207%, +0.011%] | −0.066% | 1/4 |
| Five sessions ETF | −0.138% | [−0.344%, +0.048%] | −0.109% | 2/4 |
| Five sessions LOO | −0.170% | [−0.406%, +0.059%] | −0.063% | 1/4 |

The 20-session intervals and the simultaneous intervals within each forecast also span zero. Doubling the correction increased the point-estimate losses to 0.153%, 0.243%, 0.413% and 0.489%. The main correction also lost against the previous 2C forecasts when trained on their own errors. [Effect sizes](eval_shifts.csv) · [Absolute errors](eval_metrics.csv)

## Basic feature engineering

Each row below uses the same forecast dates. Values are Fisher-z MSE gains in percent. The archive already consolidates repeated API results with the same ID. Exact deduplication removes 24 additional repeated stock assignments. Counts keep only one copy of each visible role per article and use log(1 + count).

| Information supplied to the adjustment | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Raw assignment count | −0.0133 | −0.0151 | −0.0337 | −0.0454 |
| Exact deduplicated count | −0.0132 | −0.0151 | −0.0338 | −0.0455 |
| Company name present | −0.0012 | −0.0039 | −0.0054 | −0.0071 |
| Direct company count | −0.0020 | −0.0037 | −0.0247 | −0.0273 |
| Other named industry members | −0.0067 | −0.0095 | −0.0191 | −0.0295 |
| Broad market candidates | −0.0295 | −0.0425 | −0.0221 | −0.0390 |
| Original issuer and peer roles plus selected market | −0.0208 | −0.0420 | −0.0696 | −0.1035 |
| Preserve names in shared stories | −0.0318 | −0.0486 | −0.0892 | −0.1167 |
| Also restore SPY-only market stories | −0.0349 | −0.0529 | −0.0669 | −0.0952 |
| Split the three roles at the prior close | −0.0407 | −0.0636 | −0.0687 | −0.1233 |
| Timing plus company relevance probabilities | −0.0433 | −0.0668 | −0.0815 | −0.1378 |
| Timing plus 4B event probabilities | −0.0498 | −0.0868 | −0.1331 | −0.1805 |

The [supplementary screens](filters/README.md) removed 72 near-identical stories over a rolling 72 hours, or independently dropped 160 and 1,017 articles for 08:45 and 08:00 cutoffs. Near-duplicate removal reduced losses for the main model across all targets. Even then, the four scores were −0.036%, −0.078%, −0.127% and −0.156%. Neither earlier cutoff reversed the signs. An earlier publication filter cannot recover first receipt or the specific article version available at forecast time.

## How much does the extractor matter?

We processed 17,934 distinct article inputs and 13,053 visible company links. We withheld 332 inputs matching development articles or their context from the primary comparisons. The event comparison uses the same 17,321 selected excerpts and six timing columns for every method. The extended comparison uses 17,602 excerpts including the additional market queue, and 23 columns for every method. [Columns](feature_sets.csv) · [Coverage](features.json) · [Runtime](runtime.csv)

| Model and input design | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Archived W17 daily features, original unfiltered archive | −0.0235 | −0.0445 | +0.0338 | +0.0017 |
| Matched timing alone | −0.0404 | −0.0654 | −0.0993 | −0.1477 |
| Matched timing and FLAN events | −0.0536 | −0.0940 | −0.1508 | −0.2044 |
| Matched timing and TF-IDF events | −0.0498 | −0.0855 | −0.1487 | −0.2176 |
| Matched timing and Qwen 0.6B events | −0.0655 | −0.0984 | −0.1558 | −0.1838 |
| Matched timing and Qwen 4B events | −0.0425 | −0.0774 | −0.2110 | −0.2791 |
| Extended TF-IDF | −0.0505 | −0.0879 | −0.1226 | −0.1923 |
| Extended Qwen 0.6B | −0.0428 | −0.0836 | −0.0749 | −0.0700 |
| Extended Qwen 4B | −0.0446 | −0.0883 | −0.1451 | −0.1836 |
| Extended Qwen combination | −0.0407 | −0.0836 | −0.1380 | −0.1700 |

The 4B event classifier improved on FLAN by 0.011% and 0.017% at one session and lost 0.060% and 0.075% at five sessions on matched inputs. All four paired intervals include zero. The original W17 daily features had small positive five-session point estimates on the z scale, with both raw-correlation estimates negative. Better agreement with the AI reference in [5E](../extractors/README.md) did not establish incremental forecasting value.

The main model beat a randomized earlier morning in only 14, 8, 15 and 12 of 50 trials respectively. It beat 5, 4, 4 and 0 of the five possible within-industry stock rotations. The eight raw and transformed full-period comparisons of the main model with a one-day delay provide no reliable advantage. [Control summary](placebo_summary.csv) · [Every draw](placebos.csv)

## Where the errors came from

We separated each forecast change into a daily mean, the industry's deviation from that mean and the stock's deviation within its industry. For the five-session ETF forecast, these components contributed −0.028, −0.101 and −0.009 percentage points to the overall −0.138% result. For LOO the corresponding contributions were −0.035, −0.128 and −0.008 points. **About three quarters of the five-session deterioration came from differences between industry adjustments.** This decomposition describes the fitted corrections. It cannot tell us which news source caused the loss. [Component results](attribution.csv)

| Main model, Fisher-z gain in percent | One ETF | One LOO | Five ETF | Five LOO |
|---|---:|---:|---:|---:|
| Ordinary, outside earnings and jumps | −0.035 | −0.091 | −0.191 | −0.219 |
| Protected earnings | 0 | 0 | 0 | 0 |
| All jump starts | −0.134 | −0.113 | −0.057 | −0.163 |
| Jump starts outside spring 2025 | +0.269 | +0.259 | +1.300 | +0.801 |
| Same jump subset with spring also excluded from training | +0.207 | +0.239 | +0.892 | +0.479 |
| All dates with spring excluded from training and scoring | −0.017 | −0.056 | −0.033 | −0.082 |
| April–June 2026 | −0.172 | −0.179 | −0.448 | −0.236 |

There were 40 one-session jump dates and 23 five-session starts. The five-session starts cover only eight episodes. Seven starts belong to the spring episode ending April 11, 2025. This episode contributed −0.430 and −0.422 percentage points to the two five-session jump scores. The combination helped in four of the eight episodes for each five-session target and left one unchanged during warm-up. On the seven episodes outside spring, removing one additional episode at a time left a positive score for both targets with the original fits.

The apparent gain outside spring has an important weakness. When we also excluded spring from training, **one-day-old news gained 1.001% for five-session ETF and 0.760% for LOO**, beating current news on both. Rotating stocks within industries gained 0.772% and 0.565%. Gains on realized jump days are especially hard to use because the jump label becomes available only after the forecast. [Segments](eval_segments.csv) · [Episode contributions](episodes.csv) · [Omission tests](episode_summary.csv)

## Additional sources and decision

Broad non-earnings 8-K flags and narrower overnight disclosures moved the standalone z scores by less than 0.004% in either direction. Adding filings to the combined Qwen model left losses on all four targets. The [separate Fiscal.ai pilot](fiscal/README.md) applied the Massive company-mention effect to new names over 41 one-session mornings and 37 five-session starts. All four incremental z scores were slightly negative. The sample cannot settle whether provider-specific features would work.

The text classifiers used January–March 2026 examples labeled later. Full-history estimates are retrospective. April–June 2026 covers only 62 one-session dates and 58 five-session starts, with no five-session jump. Forecast adjustments used completed outcomes only. Trading, the active registry and the independent 2027 evaluation were untouched.

**For [5H](../../../../docs/forecast_roadmap.md), first test unusual reporting activity and event breadth with separate daily, industry and issuer estimates.** Compare current and delayed evidence with the same overnight price controls. Defer new extractors and paid history until these tests show a stable gain.
