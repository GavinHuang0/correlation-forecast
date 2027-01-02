"""Bounded 1F shorter-backfill check. Only public ticker and timestamp columns."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from scripts.adapt_pilot_fetch import ET, REV, PublicMonth
from scripts.adapt_sources import GROUPS, OUT, UNIVERSE, save


LIMIT = 190_000_000
NAMES = [ticker for sector, ticker in UNIVERSE if sector != "Historical alias"]
# Entire regular days, excluding New Year's Day, MLK Day or Presidents' Day as relevant.
MONTHS = {"2013-01": [1, 21], "2014-10": [], "2015-08": [], "2014-02": [17],
          "2013-06": [], "2015-03": [], "2013-10": [], "2014-08": [],
          "2015-10": [], "2013-08": [], "2014-06": [], "2015-06": []}


def read_month(pool, month, remaining):
    source = PublicMonth(month, remaining)

    def census(i):
        col = source.read(i, ["ticker"])["ticker"]
        ix = np.flatnonzero(pc.is_in(col, value_set=pa.array(NAMES)).to_numpy())
        return i, ix, col.take(ix).to_numpy()

    hits = {i: (ix, codes) for i, ix, codes in pool.map(census, range(source.meta.num_row_groups))
            if len(ix)}
    jobs = [(i, ix, ["timestamp"]) for i, (ix, codes) in hits.items()]
    cost = sum(source.span(i, cols)[1] for i, ix, cols in jobs)
    if source.received + cost > remaining:
        return None, source.received
    raw = pd.concat([df.assign(ticker=hits[i][1]) for i, df in pool.map(source.extract, jobs)])
    return raw, source.received


def coverage(raw, month):
    dates = pd.bdate_range(month + "-01", pd.Timestamp(month + "-01") + pd.offsets.MonthEnd())
    dates = dates[~dates.day.isin(MONTHS[month])]
    d = raw.set_index("timestamp").tz_convert(ET).tz_localize(None)
    d = d.between_time("09:30", "16:00", inclusive="left")
    if sorted(d.index.normalize().unique()) != list(dates):
        raise ValueError("Unexpected session calendar")
    if d.reset_index().duplicated(["timestamp", "ticker"]).any():
        raise ValueError("Duplicate timestamps")
    if not d.index.equals(d.index.floor("min")):
        raise ValueError("Non-minute timestamp")
    bins = d.assign(bin=d.index.floor("15min"), date=d.index.normalize())
    observed = bins.groupby(["date", "ticker"]).bin.nunique().unstack()
    observed = observed.reindex(index=dates, columns=NAMES).fillna(0).astype(int)
    if observed.max().max() > 26:
        raise ValueError("Too many bins")
    end = bins[bins.index.minute % 15 == 14].groupby("ticker").size()
    members = [dict(month=month, ticker=t, complete_days=int(observed[t].eq(26).sum()),
                    days=len(dates), bins=int(observed[t].sum()), expected=26 * len(dates),
                    observed_last_minute=int(end.get(t, 0))) for t in NAMES]
    sets = {g["name"]: [g["benchmark"], *g["stocks"]] for g in GROUPS}
    sets["All 36 including SPY"] = NAMES
    groups = []
    for name, tickers in sets.items():
        good = observed[tickers].eq(26).all(axis=1)
        missing = observed.index[~good].strftime("%Y-%m-%d")
        windows = np.lib.stride_tricks.sliding_window_view(good.to_numpy(), 5)
        groups.append(dict(month=month, sector=name, days=len(dates), complete=int(good.sum()),
                           windows=len(windows), complete_windows=int(windows.all(axis=1).sum()),
                           incomplete_dates=" ".join(missing)))
    return members, groups


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total, transfers, members, groups = 0, [], [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for month in MONTHS:
            if LIMIT - total < 14_000_000:
                break
            data, charged = read_month(pool, month, LIMIT - total)
            total += charged
            transfers.append(dict(month=month, bytes=charged, complete=data is not None, revision=REV))
            save("coverage_transfer.csv", transfers)
            if data is None:
                break
            rows, sectors = coverage(data, month)
            members.extend(rows)
            groups.extend(sectors)
            save("coverage_symbols.csv", members)
            save("coverage_sectors.csv", groups)
            print(month, total, sectors[-1]["complete"], sectors[-1]["complete_windows"], flush=True)
    if not members or total > LIMIT:
        raise ValueError("Invalid coverage sample")
    print("Charged public archive bytes", total)


if __name__ == "__main__":
    main()
