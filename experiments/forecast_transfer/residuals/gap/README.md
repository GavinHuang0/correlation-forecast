# Large stock-specific premarket moves

**A stock-level signal looks less convincing after controlling for sector and date.** This exploratory experiment follows the [premarket breadth split](../breadth/README.md). The threshold and fixed shift reflect information learned on the same evaluation period.

On the 402 affected one-session peer forecasts, lowering predicted Fisher z by 0.05 cut mean squared error by 2.62% [0.17%, 5.41%]. Its full-sample benefit was small. Assigning the same number of reductions to random eligible names in each sector and date would have given almost the same gain in expectation.

| Fisher-z MSE reduction, 2024 H2–2026 H1 | One ETF | One peers | Five ETF | Five peers |
|---|---:|---:|---:|---:|
| Fixed −0.05 | −0.004% | +0.090% | +0.017% | +0.078% |
| Estimated from earlier large gaps | −0.006% | +0.086% | +0.017% | +0.059% |
| Fixed −0.05 on another stock's signal | +0.028% | +0.104% | −0.121% | −0.148% |
| Matched count, random names, expected loss | +0.019% | +0.083% | −0.073% | −0.051% |

The [matched check](checks.csv) gives a one-session peer advantage of just 0.008% [−0.038%, 0.052%] for correct names over random names. Both five-session targets favored correct allocation over the matched comparison, but their gains against the unchanged forecasts remained uncertain. The intervals are paired pointwise 95% intervals with 2,000 ten-date block draws within each half. They do not correct for choosing this test after observing the errors.

## Rules

The [runner](../../../../scripts/residual_gap.py) reconstructs the [same verified 08:45 signals](../breadth/audit.json). The stock and its peers use their own prior 21-session volatility scales. A signal requires an absolute gap of at least one unit between the scaled stock move and the average scaled peer move. At least two other sector stocks must have usable prices. All extended earnings windows and the first half of 2024 retain their baseline values.

- `gap_fixed` subtracts 0.05 Fisher z on qualifying starts. This magnitude was motivated by observed bias and is a retrospective comparison.
- `gap_past` adds the sum of realized minus forecast Fisher z for eligible large moves in earlier halves divided by their count plus 60. This shrinks the estimate toward zero. The [training audit](training.csv) verifies maturity of every training label and records the fitted corrections.
- `gap_wrong` borrows the signal of the stock three ranks away in the six-name alphabetical sector list. It applies protection to the recipient. This means the number of changed rows can differ from the stock-specific test.
- The extra scoring-only comparison allocates the exact count of eligible large moves uniformly over the unprotected names in each sector on each date. If the count is k among n eligible names, each name's expected squared loss is k/n times its loss with the −0.05 shift plus (1 − k/n) times its original loss. Summing these expectations gives the exact average over all valid allocations.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.residual_gap
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_residual_gap.py'
```
