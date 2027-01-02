"""Retrospective publication replay using fixed slopes from the overnight filing model.

This is a sensitivity check. The selection of publications is retrospective.
The incomplete coverage makes it unsuitable as a simulated historical feed.
"""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import earnings_asof as ea
from scripts.earnings_asof import cal, ex


def published_by_cutoff(events, closes, lag):
    rows = events.dropna(subset=["publication_time_et"]).copy()
    published = pd.to_datetime(rows.reported_date + " " + rows.publication_time_et).dt.tz_localize(cal.ET)
    return ea.filing_flags(pd.DataFrame({"ticker": rows.stock, "accepted_et": published}), closes, lag)


def replay(pred, events, closes):
    # Keep filing-model coefficients fixed. Each fold has a single binary regressor.
    columns = ["fold", "forecast_date", "sector", "stock", "target", "actual_fisher_z", "actual_correlation",
               "base", "filings", "filing", "scheduled"]
    frame = pred[columns].copy()
    beta = (frame.filings - frame.base).where(frame.filing.eq(1))
    slopes = beta.groupby(frame.fold).transform("mean")
    if slopes.isna().any() or not np.allclose(slopes * frame.filing, frame.filings - frame.base):
        raise ValueError("Expected one fitted filing slope per fold")
    keys = pd.MultiIndex.from_frame(frame[["forecast_date", "stock"]])
    results = []
    for delay in (0, 30):
        published = keys.isin(published_by_cutoff(events, closes, delay))
        added = published & frame.filing.eq(0)
        name = f"augmented_{delay}"
        frame[name] = frame.filings + added.astype(float) * slopes
        row = ex.scores(frame, [(name, "filings")], "publication_replay_only")[0]
        row.update(publications=published.sum(), newly_flagged=added.sum(),
                   already_scheduled=(added & frame.scheduled.eq(1)).sum())
        results.append(row)
    return results


def main():
    data = pd.read_parquet(ea.OUTPUT / "predictions.parquet")
    events = pd.read_csv(ex.EVENTS, usecols=["stock", "reported_date", "publication_time_et"])
    closes = pd.DatetimeIndex([s["date"] + " " + s["close"] for s in
                               json.loads(cal.CAL.read_bytes())["sessions"]], tz=cal.ET)
    results = [row for _, frame in data.groupby("target") for row in replay(frame, events, closes)]
    ea.write("publication_replay_ex_post_only.csv", results)
    print(pd.DataFrame(results)[["target", "model", "mse_gain_pct", "newly_flagged", "already_scheduled"]])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
