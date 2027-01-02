# Does past reporting season anticipate the next one?

**A simple 13-week projection adds little.** Using prior earnings language
to approximate the next earnings window generally worsened five-session
forecasts. Adding a 52-week projection did not help. Correcting persistent
company-level forecast bias improved the five-session peer-basket forecast
overall, but the gain depended on Energy stocks.

## Forecast comparisons

The table shows the percentage reduction in Fisher-z MSE over identical
test rows. All columns compare an added feature group to the named reference
using the same training window. The [full paired results](scores.csv) also
report fold gains, correlation RMSE and 95% intervals.

| Active target | Quarter alone vs quant | Add quarter to current text | Add quarter to stock effects and text | Quarter + year added to text, later four folds |
|---|---:|---:|---:|---:|
| T1 ETF | +0.007% | −0.019% | −0.015% | −0.031% |
| T1 LOO | +0.012% | +0.002% | +0.005% | −0.017% |
| T2 ETF | −0.083% | −0.099% | −0.070% | −0.219% |
| T2 LOO | −0.106% | −0.064% | −0.015% | −0.082% |

All intervals in the table include zero. With current text included, the
quarterly projection also failed to separate from a four-week time shift
or a within-sector wrong-stock donor on any target. The projection is
too crude to stand in for a reliable as-of earnings calendar.

## Why control for stock identity?

The following are **follow-up contrasts** on the same five test folds, with
the same historical warm-up as the 13-week models. The T2 LOO baseline is
the active core-22 LASSO. The stock correction estimates each stock's average
past error relative to its sector, with no news input. The joint model fits
these stock effects and the three current [lexical features](../news/README.md)
at once.

| T2 LOO comparison | MSE reduction | Paired 95% interval | Folds won |
|---|---:|---:|---:|
| Stock effects vs baseline | +2.682% | [1.691%, 3.456%] | 5/5 |
| Stock effects + text vs baseline | +2.889% | [1.846%, 3.777%] | 5/5 |
| Stock effects + text vs stock effects | +0.213% | [0.057%, 0.435%] | 4/5 |
| Stock effects + text vs stock effects + stale text | +0.222% | [0.049%, 0.435%] | 5/5 |
| Stock effects + text vs stock effects + wrong stock's text | +0.220% | [0.067%, 0.443%] | 5/5 |

Restrict scoring to 2024 H2 onward, after the observed change in archive
coverage, and the joint model still improves on the LASSO by 2.335%
[1.312%, 3.143%], winning all four folds. Its increment over stock effects
alone falls to 0.089% [−0.042%, 0.249%]. Its advantages over the two text
controls are also inconclusive on the later dates. For T2 ETF, the full
five-fold stock + text improvement versus the ensemble is already uncertain
at +0.679% [−0.509%, 1.942%].

### How much depends on Energy?

We held every fitted forecast fixed and removed the six Energy stocks only
at scoring time. This follow-up covers the other 24 stocks on all 605
quarter-model dates, or 14,520 predictions per model.

| T2 LOO excluding Energy | MSE reduction | Paired 95% interval | Folds won |
|---|---:|---:|---:|
| Stock effects vs baseline | −0.150% | [−0.707%, 0.431%] | 3/5 |
| Stock effects + text vs baseline | +0.063% | [−0.551%, 0.775%] | 3/5 |
| Stock effects + text vs stock effects | +0.213% | [0.054%, 0.441%] | 4/5 |

The large aggregate gain disappears outside Energy. Text still improves
on the stock-only correction in this subset, but the joint forecast
has no clear advantage over the active LASSO. Test whether the Energy
bias persists on fresh dates and keep text as a separate challenger.

## Protocol

- Use the same selected archive and active OOS forecast files as the
  [news audit](../news/audit.json). Sum recency weights of visible direct
  earnings articles separately for previews and all other earnings mentions.
  A mention may concern another company or refer to old results.
- At date t, use the single forecast day or the interval from t through
  four subsequent weekdays. Expand both ends by three calendar days and
  look back 13 weeks. The longer experiment also looks back 52 weeks.
  This weekday approximation avoids using realized target end dates as
  predictors and does not adjust the projected window for market holidays.
  Every historical window must end strictly before t. No future article or
  realized announcement date enters the signal.
- Within each historical window apply log(1 + sum of weights) per group
  and center across the six stocks on the forecast date. Refit timing
  placebos at 17 and 56 weeks and donor controls with the alphabetically
  next stock in the same sector. In these tests the current lexical inputs
  stay fixed. The separate stock + text falsifications replace only current
  lexical inputs with a 20-session lag or same-sector donor.
- Fit unpenalized OLS on prior OOS errors, with no global intercept or
  tuning. Stock effects use five independent contrasts per sector that sum
  to zero over its six companies. All versions use the same temporal join,
  horizon purge and fold-contained paired bootstrap as the news audit.
  Each 95% interval is pointwise across 2,000 ten-session block draws.
  The inspected archive and multiple comparisons make this exploratory.
- The quarter models start after 17 weeks plus three days of historical
  coverage. Folds 09–13 cover 2024 H1 through 2026 H1. The quarter + year
  models require 56 weeks plus three days of history and use folds 10–13.
  The later sensitivity rows simply rescore quarter predictions on folds
  10–13. Different warm-up lengths explain small differences from the
  standalone news experiment. Within each comparison the rows match.

Run from the project root. The [runner](../../../scripts/forecast_calendar_audit.py)
writes row-level predictions to the ignored outputs/forecast_review/calendar
directory.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.forecast_calendar_audit
.\.venv-training\Scripts\python.exe -m unittest tests.test_forecast_news_audit -v
~~~
