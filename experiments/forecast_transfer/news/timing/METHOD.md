# Timing study design and reproduction

[Report](README.md) · [Timing plan](PLAN.md) · [Interaction plan](PRICE_PLAN.md) · [Regime plan](REGIME_PLAN.md) · [5H estimator](../relative/METHOD.md)

## Source checks

All archive checks use the existing July 2024 through June 2026 forecast dates. See the [disclosure ledger](disclosures/README.md), [snapshot study](snapshots/README.md) and [independent feed checks](vendors/README.md) for their sources, methods and limitations. The 48 independent URLs were drawn from 5G before 5H's 72-hour filter. The 64 direct publisher checks used the 17,530 distinct excerpts after that filter. Do not pool the two samples.

For the direct check, sort by the SHA-256 digest of the fixed string 5I followed by a vertical bar and the provider ID. Select the first two in each publisher, half-year and lead-time group. Accept unambiguous structured article dates with an explicit offset. For unsuccessful HTTP lookups, a separate public web review recorded publisher timestamps explicitly labeled ET in [displayed.csv](displayed.csv). Convert Eastern wall time with New York daylight-saving rules. The [structured results](pages.csv) and [combined review](clocks.csv) stay separate. The displayed review is manually sourced and cannot be regenerated from a later lookup. Current publisher metadata never enters model training.

Use the Internet Archive availability API for the three post-cutoff update cases. For the story with a verifiable pre-cutoff capture, request the nearest snapshot to January 21, 2026 at 14:00 UTC. Check the exact returned URL and Memento-Datetime. Compare case-sensitive, whitespace-normalized text in paragraph elements inside the article-body container. The count includes image credits. The current publisher page has additional material and layout changes. The before-and-after claim refers only to the two historical snapshots.

## Evaluation

* **References.** Keep frozen v1 and the [5H fits](../relative/METHOD.md) protocol. The same 30 stocks enter 501 one-session mornings and 485 five-session starts. All dates first enter feature construction on the 501-morning calendar. Refit monthly with at least 63 completed unprotected origins after the initial 64 sessions for feature history and one lag. One-session changes start January 2, 2025 and five-session changes start February 3. Earlier and earnings-protected forecasts remain v1. Fit half-strength centered ridge residual corrections on Fisher z with a 0.10 absolute cap. Use strictly completed outcomes. The 5E classifiers and archive exclusions are retrospective.
* **Timing.** Use the fixed 5H selection and 72-hour duplicate order. Constant delays preserve order. Assign each surviving report to the first strictly later cutoff in New York. A late item reaching exactly 09:00 goes to the next exchange session. The first date cannot receive items outside the archive and is in warm-up. Keep a separate count for items beyond the final cutoff. The zero-delay direct and hybrid designs for full coverage and industry alone reproduce the 12 corresponding current, lag and joint 5H prediction columns per target to absolute tolerance 1e-12. Issuer segments keep original membership.
* **Disclosures.** Exclude amendments, estimated dissemination dates, results filings and mornings with advance scheduled results. The corrected Citi filing is excluded from non-results. Compare the broad indicator, selected overnight items and the same-date subset where the reported event date matches local acceptance date. Delay acceptance by 30 or 60 minutes. The [counts](filing_counts.csv) give original filings before screen-specific exclusions and stock-days after each screen. The 763 originals include results filings before those screens. Linkage to the underlying first public disclosure remains incomplete.
* **Controls.** Shift on the full exchange calendar. Fit each timing design with both current and prior inputs, one at a time and jointly. Rotate stock labels within each industry for company evidence and whole industry labels for industry-only signals. Preserve information on the correct morning. In the joint timing controls, rotate only today's signal. The [additional rotation checks](industry_rotations.csv) for the secondary rule also rotate both days together. Each control is refitted on the reassigned features.
* **5H.5.** The exploratory decision followed the jump sensitivity results. Independently reproduce the horizon-specific 2B lag-only warning from each probability and the previous 63 predictions. Use the 90th percentile with strict exceedance. Apply the already fitted industry correction on alert dates. The secondary rule uses the lag-only fit on other dates and the current-plus-lag fit on alert dates. For the spring exclusion the news fit omits every window touching March 24–April 11, 2025 from training and evaluation. The pre-existing warning series, input histories and frozen v1 stay fixed. Neither observed jump labels nor future outcomes enter activation.
* **5H.4.** This test followed the additional issuer comparisons. The [2A premarket features](../../shocks/features/README.md) use bars ending by 08:45. Use the absolute stock gap relative to available peers, peer dispersion and absolute SPY gap. A missing stock or dispersion measure gets zero and its own indicator. Compare the additive and interaction models with identical main effects. The delayed control multiplies yesterday's filing by today's relative gap. For each rotation change only the indicator in the interaction. Preserve both main effects. Check that the separate filings-only model reproduces the earlier timing study.
* **Inference.** Gain is 100 × (1 − candidate squared error sum / reference squared error sum). Raw forecasts apply tanh to the full predicted z. Simultaneous intervals account for comparisons within family, sample, target and scale. Use 2,000 paired 10-date blocks within half-years, with 20-date sensitivity, preserving all stocks together. Intervals condition on fitted predictions and cannot account for selection across research stages. We chose narrow tests after seeing the timing results. This is development evidence.

## Reproduce

Run from the repository root with the existing 5G, 5H, 2A, 2B and 5F caches. Commands default to offline replay. For missing public responses see the linked source reports. Use the optional --fetch for news5i_pages and --online for news5i_archive and news5i_versions to attempt public lookups. Historical availability can change. Source text, downloaded databases and forecast-level outputs remain local.

~~~powershell
$cpu = ".\.venv-training\Scripts\python.exe"
& $cpu -m scripts.news5i_disclosures
& $cpu -m scripts.news5i_vendors
foreach ($stage in "indexes","replay","random","gdelt") {
    & $cpu -m scripts.news5i_snapshots --stage $stage
}
& $cpu -m scripts.news5i_pages
& $cpu -m scripts.news5i_archive
& $cpu -m scripts.news5i_versions
& $cpu -m scripts.news5i_eval
& $cpu -m scripts.news5i_regimes
& $cpu -m scripts.news5i_check
& $cpu -m scripts.news5i_prices
& $cpu -m unittest discover -s tests -p "test_news5*.py"
& $cpu -m scripts.news5i_verify
~~~

[Timing inputs](evaluation.json) · [Warning inputs](regime.json) · [Overnight inputs](price.json) · [Archive lookup hashes](pages.json) · [Verification](verification.json)
