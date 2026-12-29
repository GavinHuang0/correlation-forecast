"""V8: compare recent and expanding training data on identical trading dates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data
from scripts import continuous_spread_experiment as accounting
from scripts import matched_spread_rank as models
from scripts import sector_risk_experiment as v6
from scripts import sector_risk_inference as inference
from scripts import sector_risk_rank as ranking
from scripts import sector_selection as selection
from scripts import session_hedge_execution as execution
from scripts import session_hedge_experiment as v3


PROTOCOL = Path("config/spread_return_v8.json")
RESULTS = Path("experiments/spread_return/v8")
OUT = Path("outputs/spread_return/v8")


def rolling_scores(panel, study, cfg, limit):
    """Use the same validation half-year and all earlier rows in the trailing window."""
    if limit < 1:
        raise ValueError("The rolling history must include training data")
    blocks, fits = [], []
    for index in range(study["first_test"], study["last_test"] + 1):
        earliest = f"fold_{index - 1 - limit:02d}"
        active = panel[panel.fold.ge(earliest)]
        window = dict(study, first_test=index, last_test=index)
        scores, calibration = models.walk_forward(
            active, window, cfg, {"windows": 1, "shrink_to_equal": 0.}
        )
        blocks.append(scores)
        train = active[active.fold.lt(f"fold_{index - 1:02d}") & active.forecast_date.ge(study["start"])]
        fits.append(calibration.assign(train_start=train.forecast_date.min(),
                                       training_blocks=train.fold.nunique(), train_rows=len(train)))
    return pd.concat(blocks, ignore_index=True), pd.concat(fits, ignore_index=True)


def candidates(scores, calibration, unit, cfg):
    """Translate the newly calibrated scores to gross dollars exactly as in v4 and v5."""
    picks, _ = models.select(scores, {"matched": ["recent"], "gross_per_sector": unit})
    if not picks.accepted.all():
        raise ValueError("An entirely tied ranking prevents matched entries")
    edges = calibration[["fold", "model", "day_edge", "night_edge"]]
    frame = scores.merge(edges, on=["fold", "model"], how="left", validate="many_to_one")
    frame["score"] = (frame.day_std * frame.day_edge.clip(lower=0.)
                      + frame.night_std * frame.night_edge.clip(lower=0.))
    return selection.opportunities(picks, frame, calibration, cfg)


def check_overlap(pairs, archived, calibration):
    """Compare the dates, sectors and early portfolios for which the history is identical."""
    keys = [*selection.KEYS, "model"]
    columns = ["long", "short", "rank", "expected_net", "entry_weight"]
    current = pairs.set_index(keys).sort_index()
    prior = archived.set_index(keys).sort_index()
    pd.testing.assert_index_equal(current.index, prior.index)
    same = calibration[calibration.train_start.eq(calibration.train_start.min())].fold.unique()
    mask = current.index.get_level_values("fold").isin(same)
    pd.testing.assert_frame_equal(current.loc[mask, columns], prior.loc[mask, columns],
                                  check_exact=False, rtol=0., atol=1e-12)
    return list(same)


def execute(pairs, unit, panel, paths, prices, sessions, calendar, cfg):
    books = []
    for model in "AB":
        part = pairs[pairs.model.eq(model)]
        # Identical arithmetic to v6 prevents rounding from breaking fold-level ties.
        weights = ranking.allocate(part.assign(rank_net=part["rank"]), unit, ["net"])
        for key, variant in [("net", "rolling"), ("all", "rolling_all")]:
            sizes = weights[key]
            trades = part.assign(entry_weight=sizes).loc[sizes > 0]
            daily, _ = execution.execute(trades, paths, prices, sessions, calendar)
            v3.reconcile_targets(trades, panel, daily)
            books.append(daily.assign(model=model, variant=variant))
    costs = cfg["screen"]
    return accounting.charge_costs(pd.concat(books, ignore_index=True),
                                    costs["cost_bps_per_side"], costs["borrow_rate"])


def evaluate(daily, shorter, cfg):
    """Isolate the 2024-26 comparison from changes in early market and sector coverage."""
    year = daily.trade_date.dt.year
    masks = {"full": year.ge(2021), "prior": year.lt(2024), "common": year.ge(2024),
             "before_2026": year.lt(2026), "common_before_2026": year.between(2024, 2025)}
    summaries, intervals = [], []
    costs = cfg["screen"]
    for period, keep in masks.items():
        matched = daily[keep]
        if period.startswith("common"):
            same = shorter[shorter.trade_date.isin(matched.trade_date)]
            matched = pd.concat([matched, same], ignore_index=True)
        stats = accounting.performance(matched, cfg)
        selected = stats[stats.cost_bps.eq(costs["cost_bps_per_side"])
                         & stats.borrow_rate.eq(costs["borrow_rate"]) & stats.fold.eq("pooled")]
        summaries.append(selected.assign(period=period))
        tests = inference.comparisons(matched, cfg, list(matched.variant.unique()), base="expanding")
        intervals.append(tests.assign(period=period))
    return pd.concat(summaries, ignore_index=True), pd.concat(intervals, ignore_index=True)


def main():
    data._verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    spec = json.loads(PROTOCOL.read_bytes())
    path = Path(spec["source"]["manifest"])
    data._verify(path, spec["source"]["manifest_sha256"])
    previous = json.loads(path.read_bytes())
    data._verify(v6.PROTOCOL, previous["protocol_sha256"])
    for file, digest in previous["sha256"].items():
        if file.endswith(".py"):
            data._verify(Path(file), digest)
    _, _, cfg, unit, panel, paths, prices, sessions, studies = v6.load_inputs()
    study = cfg["studies"]["long_ab"]
    calendar = data.study_calendar(cfg, study, sessions)
    scores, calibration = rolling_scores(panel, study, cfg, spec["train_half_years"])
    pairs = candidates(scores, calibration, unit, cfg)
    identical = check_overlap(pairs, studies["long_ab"][0], calibration)
    rolling = execute(pairs, unit, panel, paths, prices, sessions, calendar, cfg)

    def saved(name, labels):
        source = v6.verified(v6.OUT / name / "daily_returns.parquet", previous)
        prior = pd.read_parquet(source)
        selected = prior[prior.variant.isin(labels)]
        return selected.assign(variant=selected.variant.map(labels))

    expanding = saved("long_ab", {"net": "expanding", "all": "all"})
    shorter = saved("primary", {"net": "shorter", "all": "shorter_all"})
    daily = pd.concat([rolling, expanding], ignore_index=True)
    early = daily[daily.fold.isin(identical)]
    for candidate, baseline in [("rolling", "expanding"), ("rolling_all", "all")]:
        v3.check_archive(early[early.variant.eq(candidate)], early, baseline)
    OUT.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(OUT / "daily_returns.parquet", index=False)
    pairs.to_parquet(OUT / "pairs.parquet", index=False)
    scores.to_parquet(OUT / "component_scores.parquet", index=False)
    overview, comparisons = evaluate(daily, shorter, cfg)
    portfolio = accounting.performance(daily, cfg)
    tables = {"overview": overview, "comparisons": comparisons, "portfolio": portfolio,
              "training": calibration}
    v6.save_tables(tables, RESULTS, OUT, PROTOCOL, [Path("scripts/sector_history_experiment.py")],
                   {"verified_identical_folds": identical})
    print((overview.pivot(index=["model", "variant"], columns="period",
                          values="annualized_net") * 100).round(3))


if __name__ == "__main__":
    main()
