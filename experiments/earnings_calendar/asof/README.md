# What the forecast could use at 09:00 Eastern

The [runner](../../../scripts/earnings_asof.py) starts from the same saved
predictions, rolling half-year calibration, labels and resampling as the
[historical projection study](../forecasts/README.md). We verified that
the active forecasts and the three shared comparison models matched on
all 73,800 test rows. [Input hashes](inputs.json) identify the source
snapshots. The runner writes predictions to the ignored local directory
outputs/earnings_calendar/asof.

## Timing rules

1. **Projected dates** come from historical reports plus 13 or 52 weeks.
   Each projection covers its first possible exchange session and the next.
   The source must already be at least 60 days old. Revisions to vendor
   history remain possible.
2. **Issuer notices** from company pages become available at midnight
   New York time after the notice date. Wire notices use their publication
   clock. Use the latest vintage strictly before 09:00 ET for each stock
   and release calendar quarter. Revisions take effect only once known.
   For example, [Citi's original schedule](https://www.citigroup.com/global/news/press-release/2024/citi-2025-earnings-calls)
   and [revised dates](https://www.citigroup.com/global/news/press-release/2025/print/citi-third-fourth-quarter-2025-and-2026-earnings-calls)
   supply different January 2026 forecasts. No matching to actual reports
   is used in constructing these flags. For this notice sample, quarters
   identify the releases uniquely. A fiscal-period identifier would be
   needed to handle two reports in one calendar quarter or a revision
   crossing quarter-end.
3. **Reaction window** starts on the session on or after a premarket
   announcement or strictly after an after-close announcement. Unknown
   timing allows both. A forecast is flagged when its one or five trading
   sessions include a candidate reaction date.
4. **Overnight filings** include all original 8-Ks carrying item 2.02 for
   these 30 firms, including preliminary or unrelated results disclosures.
   A flag requires acceptance at or after the previous regular close
   (including early closes), plus a 30-minute buffer strictly before 09:00.
   It is active on that forecast date only. A daytime or too-late filing
   does not carry to the following morning. This rule uses the acceptance
   timestamps and source time convention, without the 8-K cover date,
   subsequent amendments or retrospective matches to earnings. Acceptance
   plus a buffer approximates availability. Actual feed latency is unknown.
5. **Updated calendar** counts a filing or a scheduled window once, even
   if both occur. Use each of the two projected flags as a fallback where
   no scheduled reaction is within 20 sessions of the forecast window
   and no overnight filing flag occurred today or in the previous 20
   sessions. The 20-session span is a working assumption of roughly one
   month. It can suppress good projections after a preliminary filing.
   The updated model fits three coefficients on earlier forecast errors.

These are research corrections to the existing forecasts. This study did
not refit the underlying quantitative models. The update rule was explored
after looking at the simpler calendar results. The extended notice set
was collected after the initial analysis. The test period is development
evidence and cannot serve as a fresh confirmation.

## Reading the score table

The [paired tests](scores.csv) give the gain of model relative to reference.
The [sector file](sectors.csv) also shows the gain after omitting each sector.

| Name | Features or change |
|---|---|
| base | Active forecast |
| date_only | Two lagged date projections |
| filings, schedule, known | Filing only, notice only, or both with separate coefficients |
| stale, shifted | Filing flag one session late, notice scheduled four weeks late |
| delay0, delay60, after_close | Filing-only variants with zero or 60 minutes of delay, or just the previous session's evening |
| calendar | Add the filing and notice indicators to both projections |
| with_filings, with_schedule | Add one of the two indicators to the projections |
| retire_only | Cancel guesses around observed filings without using notices |
| updated | Use the replacement and retirement rule above |
| initial | Same updated rule using only the initial IR and local news collection |
| without_timing | Use both possible reaction sessions for every notice |
| slow_update, after_close_update | Change filing availability in the updated rule |
| with_delayed_notices | Wait seven extra days before acting on each notice |
| updated_stock, updated_joint | Updated calendar plus within-sector stock effects, then add direct mentions, earnings and preview text |
| stock_calendar, combined | Same additions to the separate-indicator calendar |
| stock_lexical, joint_date | Stock effects and text alone, then add date projections |
| no_notices, no_filings, control | Remove one source from combined or replace both with stale and shifted flags |
| slow_combined | Use a 60-minute filing buffer in combined |

## Publication-time sensitivity

The [replay](../../../scripts/earnings_publication_replay.py) is separate from
the primary analysis. It takes the already fitted filing coefficient for
each fold and applies it once if an overnight publication was recorded by
the cutoff and the filing flag was absent. The input is a retrospective
selection of actual earnings publications. A live news stream would include
false positives, missed releases and revised text.

With zero extra publication delay, 11 more stock-days qualified on each
route. All 11 already had a notice flag, so taking the union added no
new event flags to the updated calendar. With a 30-minute delay there
were ten. Compared to filings alone, the immediate replay improved
five-session ETF MSE by 0.085% and LOO by 0.058%. The [diagnostic scores](publication_replay_ex_post_only.csv)
are based on few changed dates and are unsuitable for selecting a model.

The [alignment](alignment_ex_post_only.csv) and [notice accuracy](notice_coverage_ex_post_only.csv)
tables are produced only after the forecasts have been saved. The former
counts affected stock-days, while the latter counts released quarters.
A five-session horizon can include the same earnings report on up to
five forecast dates.
