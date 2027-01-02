"""Cross-check the pilot provider against an unsponsored January 2009 public demo."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from scripts.adapt_pilot_fetch import PublicMonth, ET, REV
from scripts.adapt_sources import OUT, DEMO, get


def pilot_month():
    source = PublicMonth("2009-01", 16_000_000)

    def ibm(i):
        tickers = source.read(i, ["ticker"])["ticker"]
        positions = np.flatnonzero(pc.is_in(tickers, value_set=pa.array(["IBM"])).to_numpy())
        return i, positions

    with ThreadPoolExecutor(max_workers=4) as pool:
        hits = [(i, ix) for i, ix in pool.map(ibm, range(source.meta.num_row_groups)) if len(ix)]
        frames = []
        for i, ix in hits:
            fields = [["timestamp", "open"], ["close"]]
            parts = [frame for _, frame in pool.map(source.extract, [(i, ix, f) for f in fields])]
            frames.append(pd.concat(parts, axis=1))
    raw = pd.concat(frames).set_index("timestamp").tz_convert(ET).tz_localize(None)
    return raw, source.received


def demo_month():
    payload = json.loads(get(DEMO.format("IBM")))
    meta = payload["Meta Data"]
    if meta["6. Time Zone"] != "US/Eastern" or meta["2. Symbol"] != "IBM":
        raise ValueError("Unexpected symbol or timezone")
    data = pd.DataFrame.from_dict(payload["Time Series (5min)"], orient="index")
    data.index = pd.to_datetime(data.index)
    return data[["1. open", "4. close"]].astype(float).set_axis(["open", "close"], axis=1)


def returns(data):
    regular = data.between_time("09:30", "16:00", inclusive="left").sort_index()
    if regular.index.has_duplicates or not (np.isfinite(regular) & (regular > 0)).all().all():
        raise ValueError("Bad source data")
    bars = regular.groupby(regular.index.floor("15min")).agg({"open": "first", "close": "last"})
    start = bars.close.shift()
    first = bars.index.time == pd.Timestamp("09:30").time()
    start.loc[first] = bars.open.loc[first]
    consecutive = bars.index.to_series().diff() == pd.Timedelta(minutes=15)
    return np.log(bars.close / start.where(first | consecutive))


def main():
    archive, size = pilot_month()
    demo = demo_month()
    paired = pd.DataFrame({"pilot": returns(archive), "demo": returns(demo)})
    if not (paired.index.strftime("%Y-%m") == "2009-01").all() or paired.demo.count() != 520:
        raise ValueError("Unexpected demo coverage")
    rows = []
    for lag in (-1, 0, 1):
        comparison = paired.assign(demo=paired.demo.groupby(paired.index.normalize()).shift(lag)).dropna()
        gap = (comparison.pilot - comparison.demo).abs() * 1e4
        rows.append(dict(ticker="IBM", month="2009-01", demo_shift_bins=lag, matched=len(comparison),
                         correlation=comparison.pilot.corr(comparison.demo), median_bp=gap.median(),
                         p95_bp=gap.quantile(.95), max_bp=gap.max(), archive_bytes=size, revision=REV))
    result = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "return_check.csv", index=False, float_format="%.8f")
    print(result.drop(columns="revision").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
