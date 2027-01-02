# Protecting earnings forecasts during adaptive calibration

Compare against the fixed direct forecasts with joint, equally weighted calibration from [the previous study](../README.md). Keep the same historical inputs, 09:00 New York cutoff, calendar, five evaluation halves (2024 H1–2026 H1), and 30 stocks. No registered changes, trading tests or reserved dates. This is an exploratory test of a concern identified on these same data.

## Planned comparisons

1. Replay unrestricted adaptive calibration. Use 126-session exponential decay for both one-session targets and 126-session decay times volatility similarity for both five-session targets as the main comparisons. Include 252-session decay as a slower check. Compare the same rules across targets without selecting on the current fold.
2. Freeze the long-history coefficients for the current calendar, post window and peer count. Only refit stock and sector levels with new weights. This tests whether preserving the effects alone prevents deterioration.
3. **Primary protection.** Return the entire uniformly calibrated direct prediction whenever a company's forecast covers a flagged reaction, or starts in its post window. Otherwise retain exactly the adaptive prediction. The event flag includes notices, overnight filings and the existing projections. The post flag uses starts +1/+2 for one session and +1 for five sessions after a prior one-day notice. Also test estimating ordinary-day corrections on ordinary rows alone.
4. The five-session calendar study documented 12 unflagged true reaction windows. Test an extra safeguard when no nearby notice is available. Expand the projected date range from 13- and 52-week-old reports by two trading weeks either way, requiring at least 60 days of lag. Also test protecting the session immediately before a known reaction window and through the second session after, and extending protection to sector peers. Measure how much ordinary-day opportunity is surrendered.
5. An initial check of the archived 126-session forecasts showed positive post-window gains. As a follow-up, try protecting the release alone and allowing adaptation on post starts. Treat this comparison as exploratory.

## Success and uncertainty

Compare percentage reductions in Fisher-z squared loss versus uniform calibration, and compare directly to unrestricted adaptation. Check raw correlation loss, bias, half-years, sectors and five staggered schedules of non-overlapping five-session forecasts. Use the full trading-date grid for 2,000 paired 10-session block draws within each half-year with all stocks together, and 20-session sensitivity. Keep subset masks attached to each drawn date. Include simultaneous intervals for the primary four-target comparison where possible.

Separate the forecast-time calendar from a scoring-only audit of actual first affected sessions. Score ordinary, release and post periods separately, and show peer spillovers. Distinguish preserving a forecast exactly by construction from merely failing to detect a loss. Prefer a simple rule that preserves earnings predictions on both scales while retaining credible ordinary-day gains. Treat any estimate on missed releases as descriptive given their scarcity. Report the cost of conservative protection on a fixed set of ordinary rows. No automatic choice from a large candidate list.
