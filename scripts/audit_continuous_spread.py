"""Post-hoc diagnostics, kept separate from the locked v2 experiments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import continuous_spread_data as data
from scripts import continuous_spread_experiment as exp
from scripts import continuous_spread_rank as rank
from scripts.build_bollerslev_core_features import sha256_file
from scripts.spread_return_inference import _sample_totals


def replay_long(cfg, prices, sessions):
    """Replay archived long-history v1 ridge picks with unchanged v2 execution."""
    source = Path(cfg["source"]["v1_panel"]).parent / "long_ab" / "predictions.parquet"
    digest = json.loads(Path(cfg["source"]["v1_manifest"]).read_bytes())["sha256"]
    if sha256_file(source) != digest[source.as_posix()]:
        raise ValueError("Saved long-history v1 forecasts changed")
    prior = pd.read_parquet(source, columns=rank.KEYS + ["model", "predicted_return"])
    actual = pd.read_parquet(exp.OUT / "long_ab/predictions.parquet").drop(columns="score")
    merge = actual.merge(prior, on=rank.KEYS + ["model"], how="outer", validate="one_to_one")
    if merge.isna().any().any():
        raise ValueError("V1 and v2 long history samples differ")
    calendar = data.study_calendar(cfg, "long_ab", sessions)
    rows = []
    for model, book in merge.rename(columns={"predicted_return": "score"}).groupby("model"):
        pairs = rank.screen(rank.choose_pairs(book), 0, cfg).merge(
            rank.realized_pairs(book), on=rank.GROUP, validate="one_to_one"
        )
        daily, _, _ = exp.execute_variant(pairs, "replay", prices, sessions, calendar)
        rows.append(daily.assign(model=model))
    net = exp.charge_costs(pd.concat(rows), cfg["screen"]["cost_bps_per_side"],
                           cfg["screen"]["borrow_rate"])
    return net.pivot(index=exp.DAY, columns="model", values="net_return").sort_index()


def periods(series, cfg):
    """Distinguish the effect of adding test dates from using earlier training data."""
    recent = series.index.get_level_values("fold") >= "fold_09"
    rows = []
    for label, table in [("2021H2-2026H1", series), ("2021H2-2023H2", series[~recent]),
                         ("2024H1-2026H1", series[recent])]:
        table = table.assign(B_minus_A=table.B-table.A)
        opts = cfg["inference"]
        rng = np.random.default_rng(opts["seed"])
        factor = cfg["portfolio"]["annualization"] / len(table)
        draws = _sample_totals(table, opts["block_sessions"][0], opts["resamples"], rng)
        for col in table.columns:
            lo, hi = np.quantile(draws[col] * factor, [.025, .975])
            by_fold = table[col].groupby(level="fold").sum()
            rows.append({
                "period": label, "model": col, "annualized_net": table[col].sum()*factor,
                "ci_low": lo, "ci_high": hi, "positive_folds": (by_fold > 0).sum(),
                "folds": len(by_fold), "dates": len(table),
            })
    return pd.DataFrame(rows)


def by_sector(cfg):
    positions = pd.read_parquet(exp.OUT / "primary/positions.parquet")
    stock_map = pd.read_parquet(exp.OUT / "panel.parquet", columns=["stock","sector","benchmark"])
    symbols = {sym: sector for stock, sector, etf in stock_map.drop_duplicates().itertuples(index=False)
               for sym in (stock, etf)}
    positions["sector"] = positions.symbol.map(symbols)
    if positions.sector.isna().any():
        raise ValueError("Unknown instrument")
    costs = cfg["screen"]
    pos = exp.charge_costs(positions, costs["cost_bps_per_side"], costs["borrow_rate"])
    daily = pd.read_parquet(exp.OUT / "primary/daily_returns.parquet")
    daily = daily[daily.variant.ne("intraday")]
    cols = ["model", "variant"]
    annualize = cfg["portfolio"]["annualization"] / daily.trade_date.nunique()
    breakdown = pos.groupby(cols + ["sector"])[
        ["intraday_return", "overnight_return", "trading_cost", "borrow_cost", "net_return"]
    ].sum() * annualize
    np.testing.assert_allclose(
        breakdown.groupby(level=cols).net_return.sum(),
        daily.groupby(cols).net_return.sum() * annualize, atol=1e-12
    )
    return breakdown.reset_index()


def main():
    cfg = data.load_config()
    manifest = json.loads((exp.RESULTS / "manifest.json").read_bytes())
    for filename, digest in manifest["sha256"].items():
        if sha256_file(Path(filename)) != digest:
            raise ValueError(f"Reproduce the original v2 run before auditing: {filename}")
    prices, sessions, _ = exp.market.load_prices()
    folder = exp.RESULTS / "diagnostics"
    folder.mkdir(exist_ok=True)
    results = periods(replay_long(cfg, prices, sessions), cfg)
    sector = by_sector(cfg)
    for label, table in [("long_replay", results), ("sector_attribution", sector)]:
        table.to_csv(folder / f"{label}.csv", index=False, float_format="%.12g", lineterminator="\n")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
