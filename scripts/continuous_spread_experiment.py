"""Reproduce the locked lower-turnover stock/sector ETF A/B study."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost

from scripts import continuous_spread_data as data
from scripts import continuous_spread_execution as execution
from scripts import continuous_spread_inference as inference
from scripts import continuous_spread_prices as market
from scripts import continuous_spread_rank as rank
from scripts.build_bollerslev_core_features import sha256_file
from scripts.spread_return_experiment import write_json

RESULTS = Path("experiments/spread_return/v2")
OUT = market.OUT
DAY = ["fold", "trade_date"]


def replay(cfg, predictions):
    """Hold exactly the v1 stock choices with their original hedge and sizing."""
    source = Path(cfg["source"]["v1_panel"]).parent / "primary"
    prior = pd.read_parquet(source / "predictions.parquet")
    keys = rank.KEYS + ["end_date", "model"]
    prior = prior.loc[prior.model.isin(["A", "B"]), keys + ["rolling_beta", "predicted_return"]]
    matched = predictions[keys + ["actual_return", "rolling_beta"]].merge(
        prior, on=keys, how="outer", validate="one_to_one", suffixes=("", "_old")
    )
    if matched.isna().any().any():
        raise ValueError("Unmatched forecast in v1 replay")
    np.testing.assert_allclose(matched.rolling_beta, matched.rolling_beta_old)
    old = pd.read_parquet(source / "daily_returns.parquet")
    old = old[old.model.isin(["A", "B"]) & old.cost_bps_per_side.eq(0)].copy()
    daily = old[DAY + ["model", "gross_return", "gross_exposure", "turnover", "max_abs_weight"]]
    return matched.rename(columns={"predicted_return": "score"}), daily.assign(
        variant="intraday", short_dollar_days=0.0, overnight_return=0.0,
        intraday_return=daily.gross_return
    )


def execute_variant(pairs, variant, prices, sessions, calendar):
    orders = rank.orders(pairs, variant)
    daily, positions = execution.execute(orders, prices, sessions, calendar)
    if positions.empty:
        daily = daily.assign(overnight_return=0.0, intraday_return=0.0)
    else:
        legs = positions.groupby(DAY)[["overnight_return", "intraday_return"]].sum()
        daily = daily.join(legs, on=DAY, validate="one_to_one").fillna(0.0)
    # Independently reconcile daily marks with entire endpoint spread P&L.
    accepted = pairs.accepted if variant == "screened" else pairs.gap.gt(0)
    implied = (pairs.realized_edge * pairs.entry_weight * accepted).groupby(pairs.fold).sum()
    observed = daily.groupby("fold").gross_return.sum()
    np.testing.assert_allclose(observed, implied.reindex(observed.index), atol=1e-12, rtol=0)
    np.testing.assert_allclose(daily.gross_return, daily.overnight_return + daily.intraday_return,
                               atol=1e-12, rtol=0)
    return daily, positions, orders


def run_books(name, cfg, predictions, pairs, prices, sessions, calendar):
    days, marks, tickets = [], [], []
    if name == "primary":
        prior, intraday = replay(cfg, predictions)
        days.append(intraday)
    for model in ("A", "B"):
        selected = pairs[pairs.model.eq(model)]
        books = {"all": selected, "screened": selected}
        if name == "primary":
            saved = prior[prior.model.eq(model)]
            picks = rank.screen(rank.choose_pairs(saved), 0.0, cfg)
            books["replay"] = picks.merge(rank.realized_pairs(saved), on=rank.GROUP,
                                          validate="one_to_one")
        for variant, book in books.items():
            daily, pos, orders = execute_variant(book, variant, prices, sessions, calendar)
            days.append(daily.assign(model=model, variant=variant))
            if not pos.empty:
                marks.append(pos.assign(model=model, variant=variant))
            tickets.append(orders.assign(model=model, variant=variant))
    return pd.concat(days, ignore_index=True), pd.concat(marks, ignore_index=True), pd.concat(
        tickets, ignore_index=True
    )


def charge_costs(daily, bps, borrow):
    trading_cost = daily.turnover * bps / 10000
    borrow_cost = daily.short_dollar_days * borrow / 365
    return daily.assign(trading_cost=trading_cost, borrow_cost=borrow_cost,
                        net_return=daily.gross_return - trading_cost - borrow_cost)


def performance(daily, cfg):
    rows = []
    params = cfg["portfolio"]
    annual = params["annualization"]
    screen = cfg["screen"]
    for (model, variant), group in daily.groupby(["model", "variant"]):
        for fold, part in [("pooled", group), *group.groupby("fold")]:
            part = part.sort_values("trade_date")
            annualized = part[["intraday_return", "overnight_return", "gross_return",
                               "turnover", "short_dollar_days"]].mean() * annual
            gross, turnover = annualized.gross_return, annualized.turnover
            borrow = annualized.short_dollar_days / 365
            record = {
                "model": model, "variant": variant, "fold": fold, "days": len(part),
                "active_days": int(part.gross_exposure.gt(0).sum()),
                "mean_gross_exposure": part.gross_exposure.mean(),
                "peak_gross_exposure": part.gross_exposure.max(),
                "max_abs_weight": part.max_abs_weight.max(),
                "annualized_intraday": annualized.intraday_return,
                "annualized_overnight": annualized.overnight_return,
                "annualized_gross": gross, "annualized_turnover": turnover,
            }
            for rate in params["borrow_grid"]:
                for bps in params["cost_grid_bps"]:
                    base = bps == screen["cost_bps_per_side"] and rate == screen["borrow_rate"]
                    if not base and fold != "pooled":
                        continue
                    ret = charge_costs(part, bps, rate).net_return
                    # Constant reference capital means additive, not reinvested, P&L.
                    curve = np.r_[0.0, ret.cumsum().to_numpy()]
                    vol = ret.std(ddof=1) * np.sqrt(annual)
                    rows.append({
                        **record, "cost_bps": bps, "borrow_rate": rate,
                        "annualized_trading_cost": turnover * bps / 10000,
                        "annualized_borrow_cost": borrow * rate,
                        "annualized_net": ret.mean() * annual, "annualized_volatility": vol,
                        "net_sharpe": ret.mean() * annual / vol if vol else np.nan,
                        "total_net": curve[-1],
                        "max_drawdown_on_reference": (curve - np.maximum.accumulate(curve)).min(),
                        "break_even_bps": (gross - borrow*rate)*10000/turnover if turnover else np.nan,
                    })
    return pd.DataFrame(rows)


def rank_metrics(pairs):
    rows = []
    for model, group in pairs.groupby("model"):
        for fold, part in [("pooled", group), *group.groupby("fold")]:
            admitted = part[part.accepted]
            skipped = part[~part.accepted]
            rows.append({
                "model": model, "fold": fold, "sector_dates": len(part),
                "entry_dates": part.forecast_date.nunique(), "accepted": len(admitted),
                "fraction_accepted": part.accepted.mean(), "mean_ic": part.rank_ic.mean(),
                "pair_accuracy": part.pair_accuracy.mean(),
                "mean_edge": part.realized_edge.mean(),
                "mean_hurdle": part.cost_hurdle.mean(),
                "accepted_expected_edge": admitted.expected_edge.mean(),
                "accepted_realized_edge": admitted.realized_edge.mean(),
                "skipped_realized_edge": skipped.realized_edge.mean(),
            })
    return pd.DataFrame(rows)


def records(frame):
    """Serialize inactive strategies with null Sharpe, never NaN."""
    return json.loads(frame.to_json(orient="records", double_precision=15))


def main():
    cfg = data.load_config()
    prices, sessions, price_audit = market.load_prices()
    panel = data.build_panel(cfg, prices, sessions)
    RESULTS.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT / "panel.parquet", index=False)
    protocol_hash = sha256_file(data.PROTOCOL)
    summary = {"protocol_sha256": protocol_hash, "studies": {}}
    tables = {"ranking": [], "portfolio": [], "comparisons": []}
    charges = cfg["screen"]
    for name, study in cfg["studies"].items():
        directory = OUT / name
        directory.mkdir(exist_ok=True)
        calendar = data.study_calendar(cfg, study, sessions)
        pred, pairs, fits = rank.walk_forward(panel, cfg, study)
        gross, pos, orders = run_books(name, cfg, pred, pairs, prices, sessions, calendar)
        net = charge_costs(gross, charges["cost_bps_per_side"], charges["borrow_rate"])
        paired = inference.compare(net, pairs, cfg)
        scores = rank_metrics(pairs)
        stats = performance(gross, cfg)
        pooled = stats[stats.fold.eq("pooled") & stats.cost_bps.eq(charges["cost_bps_per_side"])
                       & stats.borrow_rate.eq(charges["borrow_rate"])]
        main_pairs = paired[paired.block_sessions.eq(cfg["inference"]["block_sessions"][0])]
        summary["studies"][name] = {
            "rows_per_model": len(pred)//2,
            "ranking": records(scores[scores.fold.eq("pooled")]),
            "portfolio": records(pooled), "comparisons": records(main_pairs)
        }
        for label, table in [("ranking", scores), ("portfolio", stats), ("comparisons", paired)]:
            tables[label].append(table.assign(study=name))
        for label, table in [("predictions", pred), ("pairs", pairs), ("orders", orders),
                             ("positions", pos), ("daily_returns", net)]:
            table.to_parquet(directory / f"{label}.parquet", index=False)
        write_json(directory / "fits.json", fits)
        print(name, pooled[["model", "variant", "annualized_gross", "annualized_net",
                            "net_sharpe", "annualized_turnover"]].to_string(index=False),
              main_pairs.to_string(index=False), sep="\n", flush=True)
    write_json(RESULTS / "summary.json", summary)
    for label, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(
            RESULTS / f"{label}.csv", index=False, float_format="%.12g", lineterminator="\n"
        )
    files = [*Path("scripts").glob("continuous_spread_*.py"), *OUT.rglob("*.parquet"),
             *OUT.glob("*/fits.json"), *RESULTS.glob("*.csv"), RESULTS / "summary.json",
             Path("scripts/spread_return_experiment.py"), Path("scripts/spread_return_inference.py"),
             Path("scripts/spread_return_data.py")]
    write_json(RESULTS / "manifest.json", {
        "protocol_sha256": protocol_hash, "prices": price_audit,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "sklearn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
        "sha256": {path.as_posix(): sha256_file(path) for path in sorted(files)},
    })


if __name__ == "__main__":
    main()
