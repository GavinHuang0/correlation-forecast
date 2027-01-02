"""Compare lagged earnings projections. Keep realized-date oracles strictly separate."""

from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_news_audit as news
from scripts import forecast_reports_audit as legacy
from scripts.forecast_calendar_audit import stock_effects
from scripts.quant_deterministic_news_training_v4 import common, contract, run_final_comparison

EVENTS = Path("data/external/earnings_calendar/events.csv")
RESULTS = Path("experiments/earnings_calendar/forecasts")
OUTPUT = Path("outputs/earnings_calendar/forecasts")
LIMIT = pd.Timestamp("2026-06-30")
EVENT_FIELDS = ["stock", "reported_date", "session"]
DATE = ["date13", "date52"]
TIMED = ["timed13", "timed52"]
PLACEBO = ["timed17", "timed56"]
EARLY_FOLDS = tuple(f"fold_{i:02}" for i in range(3, 9))
EARLY_PAIRS = [
    ("legacy", "base"), ("date_only", "base"), ("date_only", "legacy"),
    ("timed", "base"), ("timed", "date_only"), ("timed", "placebo"),
    ("date_only", "date_placebo"), ("timed", "legacy"),
]
MAIN_PAIRS = EARLY_PAIRS + [
    ("stock_timed", "base"), ("stock_timed", "stock_only"),
    ("joint", "base"), ("joint", "stock_lexical"), ("joint", "stock_timed"),
    ("joint", "joint_date"), ("joint", "joint_placebo"),
]
FULL_PAIRS = MAIN_PAIRS + [
    ("updated20", "legacy"), ("date_only", "updated20"),
    ("timed", "wrong_stock"), ("timed13_only", "base"), ("timed52_only", "base"),
    ("lexical", "base"), ("stock_only", "base"), ("stock_lexical", "base"),
    ("joint_date", "base"), ("joint", "joint_legacy"), ("joint", "timed"),
]
ORACLE_PAIRS = [
    ("oracle_date", "base"), ("oracle_timed", "base"), ("oracle_timed", "oracle_date"),
    ("oracle_date", "date_only"), ("oracle_timed", "timed"),
]


def projection_windows(events, sessions, horizon, lag):
    """Only past dates and their historical timing. Never read actual reaction dates."""
    if lag not in (13, 17, 52, 56) or horizon not in (1, 5):
        raise ValueError("Expected a lagged projection and a one- or five-session horizon")
    if sessions.has_duplicates or not sessions.is_monotonic_increasing:
        raise ValueError("Invalid exchange calendar")
    if not events.session.isin(["pre-market", "post-market", "unknown"]).all():
        raise ValueError("Unrecognized historical report timing")
    origin = pd.DatetimeIndex(events.reported_date)
    projected = origin + pd.Timedelta(weeks=lag)
    # Assume the old timing recurs. A post-close report first affects the strictly
    # following session. An unknown time retains the original two-session window.
    first = sessions.searchsorted(projected)
    after = sessions.searchsorted(projected, side="right")
    event = np.where(events.session.eq("post-market"), after, first)
    end = event + events.session.eq("unknown").to_numpy(dtype=int)
    starts = event[:, None] + np.arange(1 - horizon, 2)
    source, offset = np.where(
        (event[:, None] < len(sessions)) & (starts >= 0) &
        (starts + horizon <= len(sessions)) & (starts <= end[:, None])
    )
    dates = sessions[starts[source, offset]]
    if ((dates - origin[source]) < pd.Timedelta(days=60)).any():
        raise ValueError("Forecast would use a source less than 60 days old")
    return pd.MultiIndex.from_arrays([dates, events.stock.to_numpy()[source]]).unique()


def projected_features(daily, events, old, sessions, horizon):
    """Return only features available to the projection experiment."""
    frame = daily[list(contract.PANEL_KEYS)].copy()
    keys = pd.MultiIndex.from_frame(frame[["forecast_date", "stock"]])
    if not frame.forecast_date.isin(sessions).all() or keys.has_duplicates:
        raise ValueError("Invalid stock-day panel")
    history = events[EVENT_FIELDS]
    for lag in (13, 52, 17, 56):
        simple = legacy.report_windows(history, sessions, horizon, weeks=lag)
        timed = projection_windows(history, sessions, horizon, lag)
        frame[f"date{lag}"] = keys.isin(simple).astype(float)
        frame[f"timed{lag}"] = keys.isin(timed).astype(float)
        if lag in (13, 52):
            previous = legacy.report_windows(old, sessions, horizon, weeks=lag)
            frame[f"legacy{lag}"] = keys.isin(previous).astype(float)
            frame[f"updated{lag}"] = frame[f"date{lag}"] * frame.stock.isin(old.stock)
    return frame


def oracle_features(daily, events, sessions, horizon):
    """Impossible foreknowledge experiment. Never join these features to a live fit."""
    frame = daily[list(contract.PANEL_KEYS)].copy()
    keys = pd.MultiIndex.from_frame(frame[["forecast_date", "stock"]])
    known = events.loc[events.session.ne("unknown")].copy()
    if known.reaction_date.isna().any():
        raise ValueError("Missing observed reaction day")
    dates = legacy.report_windows(events, sessions, horizon, weeks=None)
    unknown = legacy.report_windows(events.loc[events.session.eq("unknown")], sessions,
                                    horizon, weeks=None)
    index = sessions.get_indexer(known.reaction_date)
    actual = pd.DatetimeIndex(known.reported_date)
    expected = np.where(known.session.eq("post-market"),
                        sessions.searchsorted(actual, side="right"), sessions.searchsorted(actual))
    if (index < 0).any() or not np.array_equal(index, expected):
        raise ValueError("Observed reaction day disagrees with the exchange calendar")
    starts = index[:, None] + np.arange(1 - horizon, 1)
    source, offset = np.where((starts >= 0) & (starts + horizon <= len(sessions)))
    timed = pd.MultiIndex.from_arrays([sessions[starts[source, offset]], known.stock.to_numpy()[source]])
    frame["observed_date"] = keys.isin(dates).astype(float)
    frame["observed_timed"] = (keys.isin(timed) | keys.isin(unknown)).astype(float)
    return frame


def projection_models(fixed=None):
    arms = {
        "legacy": ["legacy13", "legacy52"], "updated20": ["updated13", "updated52"],
        "date_only": DATE, "timed": TIMED, "placebo": PLACEBO,
        "date_placebo": ["date17", "date56"],
    }
    if fixed is not None:
        joint = fixed + news.LEXICAL
        arms.update({
            "timed13_only": ["timed13"], "timed52_only": ["timed52"],
            "wrong_stock": ["donor13", "donor52"],
            "lexical": news.LEXICAL, "stock_only": fixed, "stock_lexical": joint,
            "stock_timed": fixed + TIMED, "joint": joint + TIMED,
            "joint_date": joint + DATE, "joint_placebo": joint + PLACEBO,
            "joint_legacy": joint + arms["legacy"],
        })
    return arms


def add_donors(frame):
    """Use the next stock alphabetically in each 6-stock sector-day."""
    if not (frame.groupby(news.DAY).stock.nunique().eq(6).all()
            and pd.MultiIndex.from_frame(frame[news.KEYS]).is_monotonic_increasing):
        raise ValueError("Expected all six stocks in sorted order")
    values = frame[TIMED].to_numpy().reshape(-1, 6, 2)
    frame[["donor13", "donor52"]] = np.roll(values, -1, axis=1).reshape(-1, 2)


def fit(history_frame, features, folds, arms):
    """Use all preceding OOS rows and no validation tuning, including unbalanced early tests."""
    if not history_frame[news.KEYS].equals(features[news.KEYS]):
        raise ValueError("Unmatched forecast rows")
    outputs = []
    for fold in folds:
        train = history_frame.loc[history_frame.fold.lt(fold)]
        test = history_frame.loc[history_frame.fold.eq(fold)]
        if (train.empty or test.empty or train.end_date.isna().any()
                or train.end_date.max() >= test.forecast_date.min()):
            raise ValueError("Missing history or immature training labels")
        result = test[[*contract.PREDICTION_KEYS, "actual_fisher_z", "actual_correlation"]].copy()
        result["base"] = test.predicted_fisher_z
        residual = train.actual_fisher_z - train.predicted_fisher_z
        estimates = {}
        for name, columns in arms.items():
            beta, _, rank, _ = np.linalg.lstsq(features.loc[train.index, columns], residual, rcond=None)
            if rank != len(columns):
                raise ValueError(f"Rank deficient {name} in {fold}")
            estimates[name] = result.base + features.loc[test.index, columns].to_numpy() @ beta
        outputs.append(pd.concat([result, pd.DataFrame(estimates, index=result.index)], axis=1))
    return pd.concat(outputs)


@lru_cache(maxsize=8)
def bootstrap_weights(fold_sizes):
    """Reuse the exact v4 paired date-block draws for all comparisons with the same folds."""
    rng = np.random.default_rng(1729)
    weights = np.zeros((2000, sum(fold_sizes)), dtype=float)
    for row in weights:
        offset = 0
        for n in fold_sizes:
            ids = run_final_comparison.moving_block_positions(n, block_sessions=10, rng=rng)
            row[offset:offset+n] = np.bincount(ids, minlength=n)
            offset += n
    return weights


def scores(pred, pairs, sample):
    """Pool stock-level squared losses, preserving whole dates within half-year blocks."""
    names = sorted({model for pair in pairs for model in pair})
    if pred.duplicated(news.KEYS).any() or pred.target.nunique() != 1:
        raise ValueError("Ambiguous forecast panel")
    loss = pred[names].sub(pred.actual_fisher_z, axis=0).pow(2)
    if not np.isfinite(loss.to_numpy()).all():
        raise ValueError("Incomplete predictions")
    daily = loss.groupby([pred.fold, pred.forecast_date]).sum()
    folds = daily.groupby("fold").sum()
    weights = bootstrap_weights(tuple(daily.groupby("fold").size()))
    boot = pd.DataFrame(weights @ daily.to_numpy(), columns=names)
    records = []
    for name, ref in pairs:
        gains = 100 * (1 - folds[name] / folds[ref])
        lo, hi = np.percentile(100 * (1 - boot[name] / boot[ref]), [2.5, 97.5])
        records.append({
            "sample": sample, "target": pred.target.iloc[0], "model": name, "reference": ref,
            "rows": len(pred), "dates": len(daily),
            "z_rmse": np.sqrt(loss[name].mean()),
            "rho_rmse": np.sqrt((np.tanh(pred[name]) - pred.actual_correlation).pow(2).mean()),
            "mse_gain_pct": 100 * (1 - loss[name].sum() / loss[ref].sum()),
            "lo_pct": lo, "hi_pct": hi, "folds_won": gains.gt(0).sum(),
            **gains.to_dict(),
        })
    return records


def sector_results(pred, pairs, sample):
    records = []
    for model, ref in pairs:
        losses = (pred[ref] - pred.actual_fisher_z).pow(2)
        saved = losses - (pred[model] - pred.actual_fisher_z).pow(2)
        for sector, group in pred.groupby("sector"):
            delta = saved.loc[group.index].sum()
            sse = losses.loc[group.index].sum()
            records.append({
                "target": pred.target.iloc[0], "sample": sample,
                "model": model, "reference": ref, "sector": sector, "rows": len(group),
                "mse_gain_pct": 100 * delta / sse, "contribution_pp": 100 * delta / losses.sum(),
                "excluding_sector_pct": 100 * (saved.sum() - delta) / (losses.sum() - sse),
            })
    return records


def route_frame(route, sessions, daily=None):
    target = route["target"]
    horizon = 1 if target.startswith("t1") else 5
    frame = pd.read_parquet(route["prediction_artifact"], filters=[
        ("model", "=", route["model"]), ("target", "=", target),
    ]).sort_values(news.KEYS)
    index = sessions.get_indexer(frame.forecast_date)
    if (index < 0).any() or frame.forecast_date.max() > LIMIT or frame.duplicated(news.KEYS).any():
        raise ValueError("Invalid quant archive")
    frame["end_date"] = sessions[index + horizon - 1]
    if daily is None:
        return frame.loc[frame.forecast_date < "2024-01-01"].reset_index(drop=True)
    # Exactly the 20-session warm-up used by the old 20-stock study.
    frame = frame.loc[frame.forecast_date >= daily.forecast_date.unique()[20]]
    if not frame.groupby("forecast_date").size().eq(30).all():
        raise ValueError("Unbalanced modern forecasts")
    return frame.merge(daily[[*news.KEYS, *news.LEXICAL]], how="left",
                       on=news.KEYS, validate="one_to_one")


def run_projection(routes, events, old, sessions, daily):
    records, sectors, outputs = [], [], []
    for route in routes:
        target = route["target"]
        horizon = 1 if target.startswith("t1") else 5
        frame = route_frame(route, sessions)
        x = projected_features(frame, events, old, sessions, horizon)
        early = fit(frame, x, EARLY_FOLDS, projection_models())
        records.extend(scores(early, EARLY_PAIRS, "early"))
        sectors.extend(sector_results(early, [("timed", "base"), ("date_only", "base")], "early"))
        frame = route_frame(route, sessions, daily)
        x = projected_features(frame, events, old, sessions, horizon)
        x[news.LEXICAL] = frame[news.LEXICAL]
        add_donors(x)
        arms = projection_models(stock_effects(x))
        pred = fit(frame, x, contract.LONG_TEST_FOLDS, arms)
        pred[DATE + TIMED] = x.loc[pred.index, DATE + TIMED]
        outputs.append(pred)
        for sample, cut, pairs in [
            ("full", pred, FULL_PAIRS),
            ("later", pred.loc[pred.forecast_date >= "2024-07-01"], MAIN_PAIRS),
            ("legacy_names", pred.loc[pred.stock.isin(old.stock)], MAIN_PAIRS),
            ("added_names", pred.loc[~pred.stock.isin(old.stock)], MAIN_PAIRS),
            ("ex_energy", pred.loc[pred.sector.ne("Energy")], MAIN_PAIRS),
            ("ex_financials", pred.loc[pred.sector.ne("Financials")], MAIN_PAIRS),
        ]:
            records.extend(scores(cut, pairs, sample))
        sectors.extend(sector_results(pred, [
            ("date_only", "base"), ("timed", "base"), ("timed", "date_only"),
            ("joint", "base"), ("joint", "stock_lexical"),
        ], "full"))
    return pd.concat(outputs, ignore_index=True), records, sectors


def run_oracle(routes, events, sessions, daily, forecasts):
    """Ex post only. Calibrate the mapping on historical errors, feeding perfect calendar input."""
    records, outputs, alignment = [], [], []
    for route in routes:
        target = route["target"]
        horizon = 1 if target.startswith("t1") else 5
        frame = route_frame(route, sessions, daily)
        x = oracle_features(frame, events, sessions, horizon)
        pred = fit(frame, x, contract.LONG_TEST_FOLDS, {
            "oracle_date": ["observed_date"], "oracle_timed": ["observed_timed"],
        })
        pred[["observed_date", "observed_timed"]] = x.loc[pred.index, ["observed_date", "observed_timed"]]
        keys = [*contract.PREDICTION_KEYS, "actual_fisher_z", "base"]
        live = forecasts.loc[forecasts.target.eq(target)]
        pred = pred.merge(live[keys + ["date_only", "timed", *DATE, *TIMED]], on=keys,
                          how="left", validate="one_to_one")
        records.extend(scores(pred, ORACLE_PAIRS, "ex_post_only"))
        outputs.append(pred)
        observed = pred.observed_timed.eq(1)
        for label, cols in [("date_only", DATE), ("timed", TIMED), ("timed13", TIMED[:1]),
                            ("timed52", TIMED[1:])]:
            flagged = pred[cols].any(axis=1)
            hits = (observed & flagged).sum()
            alignment.append({
                "target": target, "signal": label, "rows": len(pred),
                "observed": observed.sum(), "flagged": flagged.sum(),
                "hits": hits, "precision": hits / flagged.sum(), "recall": hits / observed.sum(),
            })
    return pd.concat(outputs, ignore_index=True), records, alignment


def write_rows(filename, records):
    common.atomic_text(RESULTS / filename, pd.DataFrame(records).to_csv(
        index=False, float_format="%.8f", lineterminator="\n"
    ))


def main():
    events = pd.read_csv(EVENTS, usecols=[*EVENT_FIELDS, "reaction_date"],
                         parse_dates=["reported_date", "reaction_date"])
    old = pd.read_csv(legacy.REPORTS, usecols=["symbol", "reported_date"],
                      parse_dates=["reported_date"]).rename(columns={"symbol": "stock"})
    sessions = pd.DatetimeIndex([row["date"] for row in common.load_json(legacy.CALENDAR)["sessions"]])
    if (events.duplicated(["stock", "reported_date"]).any()
            or not events.session.isin(["pre-market", "post-market", "unknown"]).all()
            or not events.reported_date.between(sessions[0], LIMIT).all()):
        raise ValueError("Invalid calendar input")
    routes = common.load_json(news.REGISTRY)["quantitative_models"]
    panel, _ = common.load_panel(common.load_protocol(), "RRES-C6")
    rows, _ = news.read_corpus()
    daily = news.features(panel, rows)
    if set(events.stock) != set(daily.stock) or old.stock.nunique() != 20:
        raise ValueError("Expected the 30-name and legacy 20-name archives")
    forecasts, results, sectors = run_projection(routes, events[EVENT_FIELDS], old, sessions, daily)
    write_rows("scores.csv", results)
    write_rows("sectors.csv", sectors)
    common.atomic_parquet(OUTPUT / "predictions.parquet", forecasts)
    print(pd.DataFrame(results).query(
        "sample == 'full' and reference == 'base'"
    ).iloc[:, :12].to_string(index=False), flush=True)
    oracle, diagnostics, alignment = run_oracle(routes, events, sessions, daily, forecasts)
    write_rows("oracle_ex_post_only.csv", diagnostics)
    write_rows("alignment_ex_post_only.csv", alignment)
    common.atomic_parquet(OUTPUT / "oracle_ex_post_only.parquet", oracle)
    inputs = {legacy.REPORTS, legacy.CALENDAR, news.SOURCE, news.ARTICLES, news.SELECTED,
              news.REGISTRY, contract.PANEL_PATH, *(Path(r["prediction_artifact"]) for r in routes)}
    hashes = {path.as_posix(): common.sha256_file(path) for path in sorted(inputs)}
    # Timestamp-only source updates cannot change the fields used by this experiment.
    columns = [*EVENT_FIELDS, "reaction_date"]
    used = events[columns].sort_values(["stock", "reported_date"]).to_csv(
        index=False, lineterminator="\n", date_format="%Y-%m-%d"
    )
    hashes[EVENTS.as_posix() + "#" + ",".join(columns)] = hashlib.sha256(used.encode()).hexdigest()
    common.atomic_json(RESULTS / "inputs.json", hashes)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
