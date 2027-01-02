# Quarterly release notices in the local news archive

The cached Massive ordinary-news archive supplies **23 explicit advance
release dates** for three of the 30 companies. Only four cover reports in
2024–June 2026, all in 2024 H1. This source can corroborate individual
calendar entries but cannot supply a complete historical schedule.

| Company | Advance dates | Information available at notice | Actual result wires |
|---|---:|---|---:|
| AMD | 9 | After the close, 17:00 ET is the call | 11 |
| Micron | 8 | Date only, 14:30 Mountain is the call | 12 |
| UPS | 6 | Approximately 06:00 ET | 6 |
| NVIDIA | 0 | Call-only notices excluded | 12 |

The 23 notices arrived 13–34 calendar days ahead of the stated date,
with a median lead of 14 days. A separate results wire exists for 21.
All five checkable UPS wires appeared at the approximate minute stated.
The [audit](audit.json) checks the extracted records against reported dates
and sessions in the 30 cached Alpha Vantage files. All 23 advance dates,
all 15 specified sessions and all 41 result dates and sessions matched.
That check cannot establish exact release times from Alpha Vantage.
The [coverage table](coverage.csv) gives reference counts by start date.

## Evidence and limits

The [runner](../../../scripts/earnings_notice_audit.py) verifies each cached
page checksum from the stock and benchmark manifests, deduplicates provider
IDs, and scans 89,519 articles through June 30, 2026. Of 3,303 GlobeNewswire
records, it keeps single-ticker items matching the wire domain, issuer
byline and explicit quarterly notice or final-results language. The
issuer-specific patterns cover the qualifying templates identified during
review. They exclude ticker collisions such as CEMATRIX articles tagged
CVX, foreign reprints, preliminary results, call-only headlines, commentary
and multi-ticker stories. Recall is limited to the available article fields
and reviewed templates.

Two local CSVs in the ignored data/external/earnings_calendar/notices
directory include the source URL and article ID for every retained item.

- **advance_notices.csv** records the issuer, announcement timestamp in
  UTC, stated release date, explicit release session, approximate release
  clock where available and a separate call clock. Only use a notice after
  its timestamp. A blank release clock or unknown session stays missing.
  No actual report date or session enters extraction.
- **releases.csv** records the UTC publication timestamp of the issuer's
  results wire, with its New York date and session. It is observable at
  publication and supplies no advance knowledge. The timestamp identifies
  the recorded wire release and may differ from initial posting on an
  investor-relations site.

This is retrospective publication evidence. The archive has no version or
first-seen history to prove exactly which text a real-time feed exposed.
Absence of a notice means the schedule is unknown from this source.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.earnings_notice_audit
.\.venv-training\Scripts\python.exe -m unittest tests.test_earnings_notice_audit -v
~~~
