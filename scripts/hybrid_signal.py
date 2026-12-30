"""Experiment 12's first unscored pre-open signal. No trade prices or P&L."""

import numpy as np
import pandas as pd

from scripts import session_hedge_data as hedge
from scripts import universe_transfer_models as models


ENTRY = pd.Timestamp("2026-12-29")
EXIT = pd.Timestamp("2027-01-05")
KEYS = ["forecast_date", "sector", "stock", "benchmark"]
LAGGED = ["day_beta", "gap_beta", "daily_beta", "gap_lag1", "gap_5", "gap_vol21"]
OUTPUT = ["model", "sector_model", "stock_model", "fold", "asof_session", "forecast_date",
          "end_date", "sector", "rank_net", "benchmark", "long", "short", "long_beta",
          "short_beta", "hedge", "entry_weight", "expected_net", "pair_expected_net"]


def preopen(panel, prices, sessions):
    """Reconstruct the six lagged hedge fields without any holding-window marks."""
    if sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Invalid session calendar")
    models.common.validate_panel_information_set(panel)
    entry = sessions.get_indexer(panel.forecast_date)
    if (entry < 1).any() or not np.array_equal(panel.asof_session, sessions.take(entry - 1)):
        raise ValueError("Incorrect previous session")
    universe = pd.MultiIndex.from_frame(panel[["stock", "benchmark"]])
    pairs = universe.unique()
    column = pairs.get_indexer(universe)
    prior = sessions[:entry.max()]
    so, sc, eo, ec = hedge._pair_quotes(prices[prices.trade_date.isin(prior)], prior, pairs)
    gaps = np.log(so / sc.shift(1))

    def beta(stock, etf):
        # _beta shifts estimates by one official session. Extend the *index*
        # for that lag only, leaving today's returns unobserved.
        dates = sessions[:len(prior) + 1]
        values = hedge._beta(stock.reindex(dates), etf.reindex(dates))
        return values.to_numpy()[entry, column]

    def yesterday(frame):
        return frame.to_numpy()[entry - 1, column]

    return panel.assign(
        day_beta=beta(np.log(sc / so), np.log(ec / eo)),
        gap_beta=beta(gaps, np.log(eo / ec.shift(1))),
        daily_beta=beta(np.log(sc / sc.shift(1)), np.log(ec / ec.shift(1))),
        gap_lag1=yesterday(gaps), gap_5=yesterday(gaps.rolling(5).sum()),
        gap_vol21=yesterday(gaps.rolling(21).std(ddof=1)),
    )


def _reconcile(panel, reference):
    """Check every replay stock and date, ignoring all realized targets."""
    if reference.empty or reference.forecast_date.max() >= ENTRY:
        raise ValueError("Need an earlier replay for the audit")
    fields = LAGGED + ["predicted_correlation"]
    actual = panel.set_index(KEYS)[fields].sort_index()
    expected = reference.set_index(KEYS)[fields].sort_index()
    if not actual.index.is_unique or not expected.index.is_unique:
        raise ValueError("Duplicate stock in replay")
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, atol=1e-12, rtol=0.)


def selections(pairs, asof):
    """Follow A's schedule with B's pairs for H, including B's own hedge size."""
    if (len(pairs) != 10 or set(pairs.model) != {"A", "B"}
            or pairs.forecast_date.nunique() != 1 or pairs.sector.nunique() != 5
            or pairs.duplicated(["sector", "model"]).any()):
        raise ValueError("Need matching candidates from A and B in five sectors")
    books = []
    for strategy, selector, picker in (("A", "A", "A"), ("B", "B", "B"), ("H", "A", "B")):
        chosen = pairs[pairs.model.eq(selector) & pairs.rank_net.le(3)]
        schedule = chosen[["sector", "rank_net", "expected_net"]]
        stocks = pairs[pairs.model.eq(picker)].drop(columns="rank_net").rename(
            columns={"expected_net": "pair_expected_net"})
        book = schedule.merge(stocks, on="sector", validate="one_to_one").sort_values("rank_net")
        if list(book.rank_net) != [1, 2, 3]:
            raise ValueError("Incomplete sector ranking")
        weight = (.10 / 3) / (2 + book.hedge.abs())
        if picker == selector:
            np.testing.assert_allclose(weight, book.size_net, atol=1e-14, rtol=0.)
        books.append(book.assign(model=strategy, sector_model=selector, stock_model=picker,
                                 asof_session=asof, entry_weight=weight)[OUTPUT])
    return pd.concat(books, ignore_index=True)


def run(raw, prices, sessions, model, corr, calibration, cfg, exit_date, reference_panel):
    """Audit the first post-v10 allocation against the complete historical replay."""
    if (pd.Timestamp(exit_date) != EXIT or sessions[-1] != ENTRY
            or raw.forecast_date.max() != ENTRY or model.fold != corr.fold):
        raise ValueError("Incorrect first signal date, scheduled exit or model fold")
    if {"day_target", "night_target", "actual_return", "end_date"} & set(raw):
        raise ValueError("Expected pre-open inputs only")
    panel = preopen(raw, prices, sessions).assign(fold=model.fold["name"])
    current = panel.forecast_date.eq(ENTRY)
    if (current.sum() != 75 or panel.loc[current, "sector"].nunique() != 5
            or not panel.loc[current].groupby("sector").size().eq(15).all()):
        raise ValueError("Incomplete first signal cohort")
    required = [*models.T2.core_features, "rolling_beta", "persistence_correlation"]
    missing = ~np.isfinite(panel[required].to_numpy(float)).all(axis=1)
    replay = panel[panel.forecast_date.isin(reference_panel.forecast_date)]
    replay = replay.assign(predicted_correlation=models.predict_correlation(corr, replay))
    _reconcile(replay, reference_panel)
    checks = {
        "forecast_date": str(ENTRY.date()), "end_date": str(EXIT.date()),
        "asof_session": str(sessions[-2].date()), "scored": False, "status": "unscored",
        "replay_rows": len(replay), "replay_dates": int(replay.forecast_date.nunique()),
        "reconciled_fields": LAGGED + ["predicted_correlation"], "signal_rows": int(current.sum()),
        "missing_required_rows": int(missing[current].sum()), "selections": 0,
    }
    if checks["missing_required_rows"]:
        checks["status"] = "cancelled"
        return pd.DataFrame(columns=OUTPUT), checks
    today = panel.loc[current]
    today = today.assign(predicted_correlation=models.predict_correlation(corr, today), end_date=EXIT)
    scores = models.predict_spread(model, today)
    pairs = models.candidates(scores, calibration, .02, cfg)
    books = selections(pairs, sessions[-2])
    checks["selections"] = len(books)
    return books, checks
