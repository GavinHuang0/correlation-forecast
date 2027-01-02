"""Ex-post scoring masks for already-frozen correlation forecasts. Never use in fitting."""

from functools import lru_cache

import numpy as np
import pandas as pd

from scripts import regime_adaptive as adaptive
from scripts import transfer_calibration as cal
from scripts.forecast_transfer import INDEX, ROOT, common, csv

RESULTS = ROOT / "protected/actual"
FIRST = pd.Timestamp("2024-01-01")
LABELS = ["actual_event", "actual_day1", "actual_day2", "actual_post", "actual_peer"]
ORACLE = cal.ex.OUTPUT / "oracle_ex_post_only.parquet"


def _validate_events(events, sessions):
    """Check the session assignment against each report date, including weekends and holidays."""
    if not sessions.is_monotonic_increasing or sessions.has_duplicates:
        raise ValueError("Unordered exchange calendar")
    if (events[["stock", "reported_date", "reaction_date"]].isna().any().any()
            or not events.session.isin(["pre-market", "post-market"]).all()
            or events.duplicated(["stock", "reaction_date"]).any()):
        raise ValueError("Missing, unknown or duplicate earnings event")
    expected = np.where(events.session.eq("post-market"),
                        sessions.searchsorted(events.reported_date, side="right"),
                        sessions.searchsorted(events.reported_date))
    actual = sessions.get_indexer(events.reaction_date)
    if (actual < 0).any() or not np.array_equal(actual, expected):
        raise ValueError("Reaction date disagrees with release session")


@lru_cache(maxsize=1)
def _archive():
    signatures = common.load_json(cal.prior.ROOT / "inputs.json")
    for path in (cal.cal.CAL, cal.ex.EVENTS):
        if common.sha256_file(path) != signatures[path.as_posix()]:
            raise ValueError(f"Calendar changed since the earnings study: {path}")
    sessions = cal.cal.sessions()
    events = pd.read_csv(cal.ex.EVENTS, parse_dates=["reported_date", "reaction_date"])
    _validate_events(events, sessions)
    # Include the preceding quarter for post-release days at the left edge.
    relevant = events[events.reported_date.ge("2023-10-01")]
    quarters = pd.period_range("2023Q4", "2026Q2", freq="Q")
    counts = pd.crosstab(relevant.stock, relevant.reported_date.dt.to_period("Q"))
    if (not counts.columns.equals(quarters) or len(counts) != 30 or not counts.eq(1).all().all()
            or sessions[-1] != cal.ex.LIMIT):
        raise ValueError("Incomplete issuer-quarter or session coverage")
    return events, sessions


def _masks(p, events, sessions, horizon):
    """Map full-calendar outcomes by position, even when forecast origins were purged."""
    start = sessions.get_indexer(p.forecast_date)
    end = sessions.get_indexer(p.end_date)
    if (start < 2).any() or (end < 0).any() or not np.all(end == start + horizon - 1):
        raise ValueError("Missing exchange dates, insufficient history or wrong horizon")
    sectors = p[["stock", "sector"]].drop_duplicates()
    if (sectors.isna().any().any() or sectors.stock.duplicated().any()
            or not sectors.groupby("sector").size().eq(6).all()):
        raise ValueError("Need complete, stable six-company sectors")
    names = pd.Index(sectors.stock)
    chosen = events[events.stock.isin(names)]
    if not names.isin(chosen.stock).all():
        raise ValueError("Missing issuer history")
    daily = np.zeros((len(sessions), len(names)), dtype=bool)
    dates = sessions.get_indexer(chosen.reaction_date)
    if (dates < 0).any():
        raise ValueError("Unknown reaction dates")
    daily[dates, names.get_indexer(chosen.stock)] = True
    # Use the complete calendar for each of the other five stocks as well.
    future = np.logical_or.reduce([daily[start + k] for k in range(horizon)])
    idx = names.get_indexer(p.stock)
    event = future[np.arange(len(idx)), idx]
    day1, day2 = daily[start - 1, idx], daily[start - 2, idx]
    same_sector = p.sector.to_numpy()[:, None] == sectors.sector.to_numpy()[None, :]
    peer = (future & same_sector).sum(axis=1) > event.astype(int)
    return pd.DataFrame(dict(actual_event=event, actual_day1=day1, actual_day2=day2,
                             actual_post=day1 | day2 if horizon == 1 else day1, actual_peer=peer),
                        index=p.index)


def add_actual(p):
    """Append realized masks to one target's predictions for scoring only."""
    if (p.empty or p.target.isna().any() or p.target.nunique() != 1
            or p.target.iloc[0] not in cal.HORIZONS or set(LABELS).intersection(p)
            or p.duplicated(["forecast_date", "stock"]).any()
            or p.forecast_date.min() < FIRST or p.end_date.max() > cal.ex.LIMIT):
        raise ValueError("Expected a unique single-target evaluation panel in 2024 H1–2026 H1")
    masks = _masks(p, *_archive(), cal.HORIZONS[p.target.iloc[0]])
    return pd.concat([p, masks], axis=1)


def alignment(p, x):
    post = x.notices2 if p.target.iloc[0].startswith("t1") else x.notices1
    for group, known, actual in [
        ("event", p.event, p.actual_event),
        ("post", post.astype(bool), p.actual_post),
        ("peer", x.peer_count.gt(0), p.actual_peer),
        ("own_union", p.event | post.astype(bool), p.actual_event | p.actual_post),
    ]:
        hits = (known & actual).sum()
        yield dict(target=p.target.iloc[0], group=group, rows=len(p), actual=actual.sum(),
                   flags=known.sum(), hits=hits, missed=(~known & actual).sum(),
                   extra=(known & ~actual).sum(), recall=hits / actual.sum(),
                   precision=hits / known.sum())


def main():
    events, sessions = _archive()
    oracle = pd.read_parquet(ORACLE, columns=[*INDEX, "target", "observed_timed"])
    files = [cal.cal.CAL, cal.ex.EVENTS, ORACLE, cal.prior.ROOT / "inputs.json"]
    rows, misses, coverage = [], [], []
    for target, horizon in cal.HORIZONS.items():
        path = adaptive.OUTPUT / f"{target}.parquet"
        files.append(path)
        p = add_actual(pd.read_parquet(path))
        # Earlier saved event labels provide an independent check on the daily masks.
        truth = p[INDEX].merge(oracle.loc[oracle.target.eq(target)], how="left", on=INDEX,
                               validate="1:1").observed_timed
        if truth.isna().any() or not truth.eq(p.actual_event).all():
            raise ValueError("Realized event masks disagree with the previous timing study")
        df, x = cal.features(target)
        keep = df.fold.isin(cal.TEST)
        if not p[INDEX].equals(df.loc[keep, INDEX].reset_index(drop=True)):
            raise ValueError("Misaligned ex-ante controls")
        x = x.loc[keep].reset_index(drop=True)
        if not x.event.equals(p.event) or not x.day1.equals(p.day1):
            raise ValueError("Changed ex-ante flags")
        rows.extend(alignment(p, x))
        for i in p.index[p.actual_event & ~p.event]:
            misses.append(dict(target=target, **p.loc[i, [*INDEX, "end_date"]].to_dict(),
                               peer_count=x.peer_count[i], notice_nearby=x.notice_nearby[i]))
        # Enumerate all theoretically possible origins for each report, independently of masks.
        available = p.set_index(["stock", "forecast_date"])
        for e in events[events.reaction_date.ge(FIRST)].itertuples():
            pos = sessions.get_loc(e.reaction_date)
            origins = sessions[pos - horizon + 1:pos + 1]
            release = available.loc[e.stock].reindex(origins)
            # The older forecasts drop starts whose outcome crosses a half-year.
            half_end = pd.Timestamp(e.reaction_date.year, 6, 30) if e.reaction_date.month <= 6 else (
                pd.Timestamp(e.reaction_date.year, 12, 31))
            boundary = sessions.searchsorted(half_end, side="right")
            expected = sessions.get_indexer(origins) + horizon <= boundary
            if not np.array_equal(expected, release.actual_event.eq(True).to_numpy()):
                raise ValueError("Unexpected missing or additional reaction window")
            n = int(expected.sum())
            coverage.append(dict(target=target, stock=e.stock, reported_date=e.reported_date,
                                 session=e.session, reaction_date=e.reaction_date,
                                 has_clock=pd.notna(e.publication_time_et), origins=n,
                                 purged=horizon - n, flagged=int(release.event.eq(True).sum())))
        if sum(r["origins"] for r in coverage if r["target"] == target) != p.actual_event.sum():
            raise ValueError("Report ledger differs from the number of event windows")
    csv(RESULTS / "alignment.csv", rows)
    csv(RESULTS / "coverage.csv", coverage)
    csv(RESULTS / "missed.csv", misses)
    common.atomic_json(RESULTS / "inputs.json", {f.as_posix(): common.sha256_file(f) for f in files})
    print(pd.DataFrame(rows).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
