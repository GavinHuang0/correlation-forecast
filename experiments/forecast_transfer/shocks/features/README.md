# Overnight market, industry and stock measures

The [input builder](../../../../scripts/shock_features.py) uses the existing adjusted SIP archive. It covers **917 exchange dates** from November 1, 2022 through June 30, 2026 and the original 30 companies, five industry funds and SPY. The [study plan](../PLAN.md) describes the forecasting tests.

## Cutoff and availability

At the 09:00 New York forecast, the new measures allow a 15-minute reporting margin. The last eligible 15-minute bar starts at 08:30 and ends at 08:45. We align UTC timestamps in New York time and check manifest status, adjustment mode, source, symbol set for each premarket request, date, bar start and file hashes. Both regular and premarket files use the same corporate-action adjustment mode. The data are retrospective. Actual publication delays and historical revisions cannot be established from these files.

The regular-session anchor is the closing price from the previous exchange session, accounting for nine early closes. Each instrument uses its own volatility scale, the square root of its mean realized variance over the **preceding** 21 regular sessions. Daily realized variance sums squared 15-minute log returns. The first return begins at the session open.

For premarket gaps we use the last observed close since 04:00, with age measured from that bar's end to 08:45. A missing premarket price stays missing. We also supply a separate version requiring the final premarket bar. It recomputes all peer, industry and market summaries using just those final marks. The observation count for an individual stock remains the actual number of premarket bars observed.

| Availability across the archive | Latest available by 08:45 | Require bar ending at 08:45 |
|---|---:|---:|
| SPY gaps | 917 | 917 |
| Stock gaps out of 27,510 | 25,145 | 18,885 |
| Industry fund gaps out of 4,585 | 4,495 | 3,615 |
| Stock-days with at least two available peers | 27,452 | 25,244 |
| Stocks per market aggregate, minimum / median / maximum | 19 / 28 / 30 | 11 / 20 / 30 |
| Funds per market aggregate, minimum / median / maximum | 3 / 5 / 5 | 1 / 4 / 5 |

Of the 6,260 stock observations using an earlier mark, 963 used a bar ending over an hour earlier. The exact 08:30–08:45 response requires both bar endpoints and is available on 14,947 stock-days. Cross-sectional summaries can change because the observed names vary. In particular the strict fund dispersion has only one observed fund on some dates.

[By stock](by_stock.csv) · [Daily coverage](calendar.csv) · [Annual feature statistics](coverage.csv) · [Strict daily coverage](freshcalendar.csv) · [Strict feature statistics](freshcoverage.csv)

## Definitions

The market files have one row per forecast_date. The stock files contain one row per forecast_date and stock with the corresponding sector. Returns below are log returns divided by the volatility scale. We cap normalized stock and industry fund gaps at ±5 before aggregation. This affected 53 stock observations. SPY stays uncapped.

| Fields | Construction |
|---|---|
| m_gap, s_gap, x_gap | SPY, industry ETF and stock moves from the prior regular close to the premarket mark. x_raw retains the uncapped stock value. |
| m_abs, s_abs, x_abs and m_down, s_down, x_down | Absolute move and magnitude of any negative move |
| m_early, m_resp, m_reversal | SPY gap at 08:30, the following 15-minute change and the negative sign of the first move times the second. Positive values of the last measure indicate a reversal. |
| m_resp_abs, s_resp_abs, x_resp_abs | Magnitude of the exact 08:30–08:45 return |
| m_path, x_path | Square root of summed squared premarket log returns divided by the scale. Start at the first observed bar open, then take successive observed closes. Gaps in trading produce longer intervals. |
| m_common, m_disp, m_tail | Absolute median stock gap, population standard deviation and share exceeding one unit in absolute value |
| m_breadth, m_align | Absolute mean of stock gap signs and fraction sharing SPY's direction. A zero sign does not count as agreement. |
| m_fund, m_fund_disp | Median absolute ETF gap and population standard deviation of signed ETF gaps |
| s_relative, x_relative, x_align | Absolute difference of ETF and SPY moves, absolute difference of stock and ETF moves, and product of stock and ETF signs |
| s_breadth, s_common, s_disp, x_peer | Absolute mean sign, absolute mean gap and population standard deviation of available industry peers, and absolute difference of stock and peer mean gaps. Exclude the company itself and require two peers. |
| m_n, m_fund_n, m_fresh, x_count, x_age, s_age | Numbers of stocks and ETFs in aggregates, stocks with an exact final mark, observed stock premarket bars, and stock and ETF mark ages in minutes |

## Reconciliation and reproduction

The [independent check](../../../../scripts/shock_features_verify.py) uses daily grouping to recompute the regular-session anchors and volatility. It also reproduces the original model's stock and fund overnight returns through 09:00 exactly across all 27,510 rows, including missing entries. That later cutoff serves only for reconciliation. The frozen original models retain their original timing convention. The builder matches the [previous SPY signals](../../jumps/response/README.md) at 08:30 and over the following 15 minutes. Independent normalized gap checks agree within 1.6 × 10⁻¹³.

[Checks](verification.csv) · [File hashes](audit.json) · [Strict file hashes](freshaudit.json) · [Tests](../../../../tests/test_shock_features.py)

Run from the project root with the archived data and previous jump study in place. The output files are market.parquet, stocks.parquet, freshmarket.parquet and freshstocks.parquet in outputs/forecast_transfer/shocks/features.

~~~powershell
.\.venv-training\Scripts\python.exe -m scripts.shock_features
.\.venv-training\Scripts\python.exe -m scripts.shock_features --fresh
.\.venv-training\Scripts\python.exe -m scripts.shock_features_verify
.\.venv-training\Scripts\python.exe -m unittest tests.test_shock_features
~~~
