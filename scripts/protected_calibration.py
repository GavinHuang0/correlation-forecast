"""Apply forecast-time earnings protection to the archived direct forecasts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import regime_adaptive as adaptive, transfer_calibration as cal
from scripts.forecast_transfer import INDEX, LABELS, ROOT, OUT, common, csv

RESULTS = ROOT / "protected"
OUTPUT = OUT / "protected"
TARGETS = ("t1_etf", "t1_loo", "t2_etf", "t2_loo")
RULES = ("recent126", "recent252", "both_recent")
BASE = "anchor_joint"
ARMS = ("full", "freeze", "guard", "quiet_fit", "buffer", "extended", "sector", "release", "week")
META = [*INDEX, "target", "end_date", *LABELS, "event", "day1", "stress", BASE]


def primary(target):
    return "recent126" if cal.HORIZONS[target] == 1 else "both_recent"


def projections(keys, sessions, reports, horizon, radius):
    """Conservative two-session release timing around old quarterly/annual dates.

    Calendar projection followed by expansion on the official trading grid.
    Use only stock and previously reported date. No actual reaction labels.
    """
    if radius not in (5, 10) or horizon not in (1, 5):
        raise ValueError("Unsupported projection")
    source = pd.DatetimeIndex(reports.reported_date)
    predicted = np.zeros(len(keys), dtype=bool)
    for weeks in (13, 52):
        projected_date = source + pd.Timedelta(weeks=weeks)
        pos = sessions.searchsorted(projected_date)
        # searchsorted maps every date beyond the archive to the same position.
        # Use weekdays only for distances outside the available exchange grid.
        # This extension affects the fallback, never the scored target dates.
        past_end = projected_date > sessions[-1]
        if past_end.any():
            pos[past_end] += np.busday_count(
                np.datetime64(sessions[-1].date()) + np.timedelta64(1, "D"),
                projected_date[past_end].to_numpy(dtype="datetime64[D]"))
        start = pos[:, None] + np.arange(1-horizon-radius, 2+radius)
        rows, cols = np.where((start >= 0) & (start+horizon <= len(sessions)))
        dates = sessions[start[rows, cols]]
        # No future report or recent assessment of its release session can enter.
        valid = dates - source[rows] >= pd.Timedelta(days=60)
        projected = pd.MultiIndex.from_arrays([dates[valid], reports.stock.to_numpy()[rows[valid]]])
        predicted |= keys.isin(projected)
    return predicted


def make_flags(features, horizon):
    _, sessions, reports, _, _ = cal._sources()
    flags = features[["forecast_date", "sector", "stock", "event", "peer_count"]].copy()
    keys = pd.MultiIndex.from_frame(flags[["forecast_date", "stock"]])
    flags["post"] = features["notices2" if horizon == 1 else "notices1"].astype(bool)
    flags["own"] = flags.event | flags.post
    no_schedule = ~features.notice_nearby.astype(bool)
    for name, radius in [("uncertain", 10), ("week_uncertain", 5)]:
        flags[name] = no_schedule & projections(keys, sessions, reports, horizon, radius)
    flags["buffered"] = flags.own | flags.uncertain
    schedule = cal.earlier.dates.read_schedule(cal.earlier.NEW)
    near = cal.ea.schedule_flags(schedule, sessions, horizon, radius=1)
    flags["extended"] = flags.buffered | features.notices2.astype(bool) | keys.isin(near)
    flags["sector_guard"] = flags.groupby(["forecast_date", "sector"]).buffered.transform("any")
    if not (flags.own <= flags.buffered).all() or (flags.week_uncertain & ~flags.uncertain).any():
        raise ValueError("Protection windows are inconsistent")
    return flags


def quiet_fit(df, features, anchor, protect, states, horizon):
    """Estimate stock/sector levels and peer counts from unflagged training rows only."""
    cols = cal._design(horizon)[1]["joint"]
    cols = [c for c in cols if c not in [*cal.ea.UPDATED, "notices1", "notices2"]]
    x = features[cols].to_numpy(dtype=float)
    if not df.forecast_date.is_monotonic_increasing or not df.groupby("forecast_date").size().eq(30).all():
        raise ValueError("Expected complete 30-stock dates")
    # Zeroing design rows removes their contributions to X'X and X'y.
    usable = x * (~protect).to_numpy()[:, None]
    predictions, audit = [], []
    for fold in cal.TEST:
        train, test, xx, xy = adaptive.grouped_design(df, usable, anchor, fold)
        past = states.loc[df.loc[train, "forecast_date"].unique()]
        now = states.loc[df.loc[test, "forecast_date"].unique()]
        w = adaptive.date_weights(past, now)
        part = df.loc[test, INDEX].copy()
        for rule in RULES:
            beta = adaptive.weighted_coefficients(xx, xy, w[rule])
            fit = np.einsum("ijk,ik->ij", x[test].reshape(len(now), 30, -1), beta)
            part[rule] = anchor[test] + fit.ravel()
        audit.append(dict(target=df.target.iloc[0], fold=fold, train=train.sum(),
                          ordinary_train=(train & ~protect).sum(), test=test.sum(),
                          last_label=df.loc[train, "end_date"].max(), first_test=now.index.min()))
        predictions.append(part)
    return pd.concat(predictions, ignore_index=True), audit


def protect_predictions(p, full, frozen, quiet):
    """All masks at the forecast cutoff. Never use realized reaction dates here."""
    guarded = {"guard": p.own, "quiet_fit": p.own, "buffer": p.buffered,
               "extended": p.extended, "sector": p.sector_guard,
               "release": p.event | p.uncertain, "week": p.own | p.week_uncertain}
    out = {"full": full, "freeze": frozen}
    for arm, mask in guarded.items():
        candidate = quiet if arm == "quiet_fit" else full
        if mask.isna().any() or mask.dtype != bool:
            raise ValueError("Malformed mask")
        out[arm] = np.where(mask, p[BASE], candidate)
        np.testing.assert_array_equal(out[arm][mask], p.loc[mask, BASE])
        np.testing.assert_array_equal(out[arm][~mask], np.asarray(candidate)[~mask])
    return out


def replay(target, states):
    path = adaptive.OUTPUT / f"{target}.parquet"
    saved = pd.read_parquet(path)
    fresh, _, _ = adaptive.forecasts(target, states)
    keys = [*INDEX, "target", "end_date", "event", "day1", "stress"]
    if not fresh[keys].equals(saved[keys]):
        raise ValueError("Changed adaptive calendar or order")
    cols = [*LABELS, BASE, *RULES]
    np.testing.assert_allclose(fresh[cols], saved[cols], rtol=0, atol=1e-10)
    return saved, float((fresh[cols]-saved[cols]).abs().to_numpy().max())


def run_target(target, states):
    saved, delta = replay(target, states)
    frozen = pd.read_parquet(OUTPUT / "coefficients" / f"{target}.parquet")
    df, x = cal.features(target)
    raw = cal._align(df, adaptive.stage2.benchmark(target), ["anchor"]).anchor
    horizon = cal.HORIZONS[target]
    flags = make_flags(x, horizon)
    quiet, audit = quiet_fit(df, x, raw, flags.own, states, horizon)
    test = df.fold.isin(cal.TEST)
    for panel in [frozen, quiet, df[test].reset_index(drop=True)]:
        if not panel[INDEX].equals(saved[INDEX]):
            raise ValueError(f"Different test rows in {target}")
    flags = flags[test].reset_index(drop=True)
    if not flags.event.equals(saved.event):
        raise ValueError("Archived flags changed")
    p = pd.concat([saved[META], flags.drop(columns=[*cal.news.KEYS, "event"])], axis=1)
    if p.duplicated(INDEX).any() or p.forecast_date.max() > cal.ex.LIMIT:
        raise ValueError("Invalid evaluation sample")
    predictions = {}
    for rule in RULES:
        arms = protect_predictions(p, saved[rule], frozen["freeze_"+rule], quiet[rule])
        predictions.update({arm+"_"+rule: arms[arm] for arm in ARMS})
    p = pd.concat([p, pd.DataFrame(predictions)], axis=1)
    if not np.isfinite(p[[BASE, *predictions]].to_numpy()).all():
        raise ValueError("Prediction gap")
    return p, audit, delta


def main():
    hashes = common.load_json(ROOT / "prediction_hashes.json")
    inputs = common.load_json(adaptive.RESULTS / "audit.json")["input_sha256"]
    check = {**inputs, **{k: v for k, v in hashes.items() if Path(k).parent == adaptive.OUTPUT}}
    for k, v in check.items():
        if common.sha256_file(Path(k)) != v:
            raise ValueError(f"Archived input changed: {k}")
    states = adaptive.market()
    records, replay_errors, outputs = [], {}, {}
    for target in TARGETS:
        p, audit, replay_errors[target] = run_target(target, states)
        path = OUTPUT / f"{target}.parquet"
        common.atomic_parquet(path, p)
        outputs[path.as_posix()] = common.sha256_file(path)
        records.extend(audit)
        print(target, len(p), p[["event","post","own","buffered","extended","sector_guard"]].sum().to_dict(),
              flush=True)
    csv(RESULTS / "training.csv", records)
    for path in [cal.earlier.NEW, cal.cal.FILINGS, cal.ex.EVENTS, RESULTS / "PLAN.md",
                 *[OUTPUT / "coefficients" / f"{t}.parquet" for t in TARGETS]]:
        check[path.as_posix()] = common.sha256_file(path)
    common.atomic_json(RESULTS / "audit.json", dict(input_sha256=check, output_sha256=outputs,
                                                  max_replay_error=replay_errors))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
