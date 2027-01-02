"""Audit small, public HF Parquet ranges against project bars. Save summaries only.

Run from the project root with python -m scripts.learning_source. No credentials.
This is a data feasibility test, separate from the modelling pipeline.
"""

import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


REV = "c3caa828b462249015462ef9a13f20271fe1b873"
BASE = f"https://huggingface.co/datasets/Ashutosh53/OHLCV-1m/resolve/{REV}/data"
OUT = Path("experiments/forecast_transfer/learning/source")
SIP = Path("data/prices/alpaca/15min/sip/all")
ET = "America/New_York"


class Ranges(io.RawIOBase):
    """Seekable HTTP range reader with a hard limit on bytes per file."""

    def __init__(self, month, size, budget):
        self.url = f"{BASE}/ohlcv_{month}.parquet"
        self.size, self.budget = size, budget
        self.pos = self.received = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if not 0 <= self.pos <= self.size:
            raise ValueError("Invalid file offset")
        return self.pos

    def read(self, n=-1):
        n = min(n, self.size - self.pos) if n >= 0 else self.size - self.pos
        if not n:
            return b""
        if self.received + n > self.budget:
            raise ValueError("Sample size limit exceeded")
        span = f"{self.pos}-{self.pos+n-1}"
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={span}"})
        with urllib.request.urlopen(req, timeout=30) as response:
            if response.status != 206 or response.getheader("Content-Range") != f"bytes {span}/{self.size}":
                raise IOError("Invalid range response")
            data = response.read(n)
        if len(data) != n:
            raise IOError("Incomplete range")
        self.received += n
        self.pos += n
        return data


def census(parquet, symbols):
    """Count all hours, retaining row-group membership so split symbols are handled."""
    groups = []
    for i in range(parquet.num_row_groups):
        col = parquet.read_row_group(i, columns=["ticker"], use_threads=False)["ticker"]
        counts = pc.value_counts(col).to_pylist()
        groups.append({x["values"]: x["counts"] for x in counts if x["values"] in symbols})
    return pd.DataFrame(groups, columns=symbols).fillna(0).astype(int)


def sample(parquet, group, names, price=False):
    columns = ["ticker", "timestamp"] + (["close"] if price else [])
    data = parquet.read_row_group(group, columns=columns, use_threads=False)
    data = data.filter(pc.is_in(data["ticker"], value_set=pa.array(names))).to_pandas()
    return data.set_index("timestamp").tz_convert(ET).sort_index()


def coverage(symbols, benchmarks):
    source = Ranges("2005-01", 233281262, 18_000_000)
    parquet = pq.ParquetFile(source)
    groups = census(parquet, symbols + ["MWD", "IGW"])
    result = groups.sum().rename("rows_all_hours").to_frame()
    names = [*benchmarks, "IGW", "MWD"]
    times = pd.concat([sample(parquet, i, names) for i in groups.index if groups.loc[i, names].sum()])
    regular = times.between_time("09:30", "16:00", inclusive="left")
    for ticker in names:
        ts = regular.index[regular.ticker == ticker]
        bins = ts.floor("15min").unique()
        result.loc[ticker, "regular_minutes"] = ts.nunique()
        result.loc[ticker, "duplicate_minutes"] = ts.duplicated().sum()
        result.loc[ticker, "nonempty_15min"] = len(bins)
        result.loc[ticker, "complete_26_bin_days"] = bins.normalize().value_counts().eq(26).sum()
        result.loc[ticker, "bins_with_final_minute"] = ts[ts.minute % 15 == 14].nunique()
    print("2005-01 bytes read", source.received, flush=True)
    return result.rename_axis("ticker")


def returns(close):
    return np.log(close).groupby(close.index.normalize()).diff()


def overlap(symbols, benchmarks):
    source = Ranges("2016-01", 272553206, 6_000_000)
    parquet = pq.ParquetFile(source)
    groups = census(parquet, symbols)
    # One row group containing a benchmark and as many unsplit project names as possible.
    full = groups.gt(0) & groups.eq(groups.sum())
    ix = full.loc[full[benchmarks].any(axis=1)].sum(axis=1).idxmax()
    names = full.columns[full.loc[ix]].tolist()
    bars = sample(parquet, ix, names, price=True)
    results = []
    for ticker in names:
        local = pd.read_csv(SIP / ticker / "2016.csv.gz", usecols=["timestamp_utc", "close"])
        local.index = pd.to_datetime(local.timestamp_utc, utc=True).dt.tz_convert(ET)
        ref = returns(local.loc["2016-01", "close"])
        minutes = bars.loc[bars.ticker == ticker, "close"]
        if not minutes.index.is_unique:
            raise ValueError(f"Multiple closes for the same minute in {ticker}")
        for shift in (-15, -1, 0, 1, 15):
            # Compare close-to-close returns to cancel constant adjustment factors.
            shifted = minutes.shift(-shift, freq="min")
            closes = shifted.resample("15min").last().reindex(ref.index)
            pair = pd.DataFrame({"source": returns(closes), "sip": ref}).dropna()
            delta = 10000 * (pair.source - pair.sip).abs()
            results.append(dict(ticker=ticker, row_group=ix, minute_offset=shift,
                                expected=ref.count(), matched=len(pair),
                                return_corr=pair.source.corr(pair.sip),
                                median_abs_bp=delta.median(), p95_abs_bp=delta.quantile(.95)))
    print("2016-01 bytes read", source.received)
    return pd.DataFrame(results)


if __name__ == "__main__":
    config = json.loads(Path("config/price_universe.json").read_text())
    funds = config["controls"] + [s["benchmark"] for s in config["sectors"]]
    universe = funds + [t for s in config["sectors"] for t in s["stocks"]]
    OUT.mkdir(parents=True, exist_ok=True)
    coverage(universe, funds).to_csv(OUT / "coverage_2005_01.csv", float_format="%.0f")
    overlap(universe, funds).to_csv(OUT / "overlap_2016_01.csv", index=False, float_format="%.6f")
