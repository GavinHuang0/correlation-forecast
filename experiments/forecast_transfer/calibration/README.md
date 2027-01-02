# Replaying the earnings benchmarks

The [calibration script](../../../scripts/transfer_calibration.py) reproduced
all 73,800 earlier forecasts for January 2024 through June 2026 to within
4.45 × 10⁻¹⁶ in Fisher z. The [fold audit](replay.csv) records train and
test counts, the last mature label and maximum absolute replay error.

| Target | Rows | Event flags | Day +1 flags | Prior benchmark |
|---|---:|---:|---:|---|
| One session, ETF | 18,750 | 360 | 300 | Active model + calendar + stock effects + two post sessions |
| One session, peers | 18,750 | 360 | 300 | Active model + calendar + stock effects + two post sessions |
| Five sessions, ETF | 18,150 | 1,659 | 297 | Active model + calendar + stock effects + one post start |
| Five sessions, peers | 18,150 | 1,659 | 297 | Fisher refit + joint controls + one post start |

Each candidate supplies earlier out-of-sample forecasts on the same keys
from November 30, 2022 onward. For each half-year we independently fit
ordinary least squares to its previous realized minus forecast z values.
Every training outcome ends strictly before the first test forecast.
The initial fit has 8,160 one-session or 7,800 five-session observations.
Each five-session test excludes starts where the target would cross the
half-year boundary.

The variants repeat the [previous calendar rules](../../earnings_calendar/persistence/README.md)
and [five-session peer controls](../../earnings_calendar/peer_bias/README.md).
The calendar uses announcements available before 09:00 New York time,
eligible overnight filings with a 30-minute buffer and fallback projections.
A post flag starts only after a prior one-session notice flag.

| Suffix | Controls fitted alongside each forecast |
|---|---|
| `_calendar` | Current earnings calendar and stock offsets centered in each sector |
| `_post` | Calendar and stock offsets plus the target's post flag |
| `_level` | Previous row plus one common intercept |
| `_sector` | Previous row plus sector offsets |
| `_joint` | Previous row plus the number of other sector stocks with a notice or eligible filing |
| `_joint0` | All joint controls except the post flag |

The returned `active` column uses the [registry](../../../models/active/registry.json).
The `prior` column uses the archived benchmark after the independent replay check.
The `event` and `day1` flags identify the forecast window and first subsequent start,
respectively. All counts in the table are forecast rows.

Run the replay and [unit tests](../../../tests/test_transfer_calibration.py)
from the repository root.

```powershell
.\.venv-training\Scripts\python.exe -m scripts.transfer_calibration
.\.venv-training\Scripts\python.exe -m unittest discover -s tests -p 'test_transfer_calibration.py'
```
