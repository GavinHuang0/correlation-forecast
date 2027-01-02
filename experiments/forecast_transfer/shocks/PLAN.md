# Overnight shocks and jump warnings, experiments 2A–2C

Freeze the existing four research forecasts and July 2024–June 2026 evaluation grid from 1F.2. Leave every protected earnings prediction, all trading decisions, registry and reserved 2027 data alone. These are retrospective tests. No signals from realized jumps, responses to those jumps or later dates may choose a forecast. Test one- and five-session ETF and peer (LOO) forecasts.

## 2A

Use the most recent prior session and available pre-open activity by 08:45 Eastern for new predictors. The existing five-session models already use a market adjustment through 08:30. Check its replication. Estimate incremental corrections using earlier completed, unprotected errors of the reference forecasts. Test market, sector-relative and stock-relative information separately and together. Center sector shifts within date and stock shifts within date and sector to isolate additional variation. Use ridge shrinkage, a half-sized combined correction as primary, the unshrunk combination as a sensitivity, a delayed signal as placebo and an earlier SPY-only comparison. No tuning on test halves.

## 2B

A market jump means that equal-weighted mean correlation over the 435 pairs of the original stocks rises by at least 0.15 over the previous five completed sessions. Use the established target and end-date convention. Compare lag-only predictors at different history lengths, overnight predictors and prior warning rules. Primary score averages longer lag-only and recent overnight predictions, combining a regularized binary model and the tail of a continuous forecast in each. Compare probability losses, discrimination, precision, recall, distinct episodes and advance timing. The alert threshold uses the preceding 63 predictions. The first five-day forecast covering an event is more useful than repeated alerts. Report the dependence on spring 2025.

## 2C

Combine completed forecasts in Fisher-z space. The alternative is the 59-input model from the 2013 price extension. The weight is zero up to the 70th percentile of the preceding 63 risk predictions and increases linearly to 50% at the top. This is the primary rule. Also test fixed weights, a top-decile switch, lag-only and overnight rankings, the shorter 59-input model, and a simple price signal. Test both horizons, emphasizing five sessions. At one session the reference already has 59 inputs. Keep semiconductor outputs at the current forecast and report the changed 24 names separately from all 30. Test whether adding 2A to the blend helps on the same dates. Compare dynamic timing with a constant allocation of similar size. Use actual jumps for reporting only.

## Evidence

Use paired percentage reductions in Fisher-z MSE with a raw-correlation cross-check. Use 2,000 paired moving-block resamples of dates within each test half, stocks kept together, 10-session blocks plus a 20-session sensitivity. Report non-jump observations, excluding 2025 H1, sector, five-session starting offsets, half-years and episode omissions. For model selection require improvements over the current forecasts and relevant simple controls without relying on one market shock. Treat rankings from this reused period as research results.
