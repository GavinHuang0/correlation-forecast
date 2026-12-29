"""Audited inputs for the direct five-session stock/ETF spread experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import build_bollerslev_core_features as core
from scripts import stock_etf_spread_backtest as spread
from scripts.quant_deterministic_news_training_v4 import common, contract


PROTOCOL = Path("config/spread_return_v1.json")
OUT = Path("outputs/spread_return/v1")
KEYS = list(contract.PANEL_KEYS)
NEWS = list(contract.COUPLING_6)
HORIZON = 5


def load_config() -> dict:
    digest = PROTOCOL.with_suffix(".sha256").read_text().split()[0]
    if core.sha256_file(PROTOCOL) != digest:
        raise ValueError("Spread return protocol changed")
    cfg = json.loads(PROTOCOL.read_bytes())
    for name, filename in cfg["inputs"].items():
        if core.sha256_file(Path(filename)) != cfg["sha256"][name]:
            raise ValueError(f"Input changed: {filename}")
    return cfg


def load_assets(cfg: dict) -> tuple[pd.DataFrame, pd.DatetimeIndex, dict]:
    """Verify inputs on every run. Cache aggregation, never forecasts or scores."""
    old = spread.load_protocol(Path(cfg["inputs"]["spread_protocol"]))
    paths = old["inputs"]
    universe = Path(paths["price_universe"])
    calendar = Path(paths["calendar"])
    regular = Path(paths["regular_bar_dir"])
    sessions = core.load_official_sessions(calendar)
    symbols = {s for sector in core.load_sectors(universe)
               for s in (*sector.stocks, sector.benchmark)}
    chunks = core.snapshot_completed_chunks(
        regular, symbols, verify_hashes=True, build_calendar_path=calendar
    )
    raw_hashes = {k: [c.csv_sha256 for c in v] for k, v in chunks.items()}
    signature = {
        "calendar": core.sha256_file(calendar),
        "universe": core.sha256_file(universe),
        "bars": hashlib.sha256(json.dumps(raw_hashes, sort_keys=True).encode()).hexdigest(),
        "aggregation": core.sha256_file(Path(spread.__file__)),
        "intervals": core.sha256_file(Path(core.__file__)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "daily_assets.parquet"
    manifest = cache.with_suffix(".json")
    if cache.exists() and manifest.exists():
        prior = json.loads(manifest.read_bytes())
        if prior["source"] == signature and prior["sha256"] == core.sha256_file(cache):
            return pd.read_parquet(cache), sessions, prior
    data, sessions, _ = spread.load_daily_returns(
        universe_path=universe, regular_dir=regular, calendar_path=calendar,
        end=sessions[-1], verify_hashes=True,
    )
    data.to_parquet(cache, index=False)
    record = {"source": signature, "sha256": core.sha256_file(cache)}
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return data, sessions, record


def attach_target(
    signals: pd.DataFrame, assets: pd.DataFrame, sessions: pd.DatetimeIndex
) -> pd.DataFrame:
    """Keep beta fixed at entry and include t through t+4, even at half-year ends."""
    prices = assets.pivot(
        index="trade_date", columns="symbol", values="rth_simple_return"
    ).reindex(sessions)
    sums = prices.rolling(HORIZON, min_periods=HORIZON).sum().shift(1 - HORIZON)
    starts = sessions.get_indexer(signals["forecast_date"])
    if (starts < 0).any() or (starts + HORIZON > len(sessions)).any():
        raise ValueError("Incomplete official holding calendar")
    legs = []
    for name in ["stock", "benchmark"]:
        cols = sums.columns.get_indexer(signals[name])
        if (cols < 0).any():
            raise ValueError(f"Missing {name} price series")
        legs.append(sums.to_numpy()[starts, cols])
    target = legs[0] - signals["rolling_beta"].to_numpy() * legs[1]
    if not np.isfinite(target).all():
        raise ValueError("Missing spread returns within holding window")
    return signals.assign(
        actual_return=target, end_date=sessions.take(starts + HORIZON - 1)
    )


def validate_calendar(
    frame: pd.DataFrame, sessions: pd.DatetimeIndex, folds: list[dict]
) -> None:
    """The balanced era must have exactly 30 stocks on every eligible start."""
    if frame.duplicated(["stock", "forecast_date"]).any():
        raise ValueError("Duplicate stock-date")
    if set(frame["fold"]) != {f["name"] for f in folds}:
        raise ValueError("Missing or unexpected outer folds")
    for fold in folds:
        part = frame[frame["fold"].eq(fold["name"])]
        dates = sessions[(sessions >= fold["test_start"]) & (sessions <= fold["test_end"])]
        if (part["forecast_date"].min() < dates[0] or part["end_date"].max() > dates[-1]):
            raise ValueError(f"Label crosses {fold['name']} boundary")
        if dates[0] >= pd.Timestamp("2023-01-01"):
            sizes = part.groupby("forecast_date").size()
            if not sizes.eq(30).all() or not sizes.index.equals(dates[:1 - HORIZON]):
                raise ValueError(f"Incomplete balanced panel in {fold['name']}")


def build_panel(cfg: dict, assets: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    paths = cfg["inputs"]
    old = spread.load_protocol(Path(paths["spread_protocol"]))
    quant = json.loads(Path(paths["quant_protocol"]).read_bytes())
    features = cfg["features"]
    # The saved forecast file contains realized correlations as well. The
    # loader only returns pre-open columns, never those future measurements.
    forecasts = spread.load_oos_predictions(
        Path(paths["forecasts"]), target="t2_etf", model=features["forecast_model"]
    )
    if len(forecasts) != old["model_selection"]["rows"]:
        raise ValueError("Forecast count changed")
    signals = spread.attach_signal_features(forecasts, assets, old)
    market = pd.read_parquet(
        paths["quant_panel"], columns=KEYS + ["asof_session", "etf_rth_rc_w"]
        + features["A_market"]
    )
    frame = signals.merge(market, on=KEYS, how="left", validate="one_to_one")
    prior = sessions.get_indexer(frame["forecast_date"]) - 1
    if (prior < 0).any() or not np.array_equal(
        sessions.take(prior).to_numpy(), frame["asof_session"].to_numpy()
    ):
        raise ValueError("Market features are not aligned to the preceding session")
    np.testing.assert_allclose(frame["persistence_correlation"], frame["etf_rth_rc_w"])
    news, audit = common.load_panel(common.load_protocol(), "RRES-C6")
    if audit["sha256"] != cfg["sha256"]["news_panel"]:
        raise ValueError("Unexpected Coupling6 source")
    frame = frame.merge(news[KEYS + NEWS], on=KEYS, how="left", validate="one_to_one")
    div = frame["return_divergence"]
    frame["divergence_x_persistence"] = div * frame["persistence_correlation"]
    frame["divergence_x_change"] = div * frame["predicted_correlation_change"]
    for key in NEWS:
        frame["divergence_x_" + key] = div * frame[key]
    frame = attach_target(frame, assets, sessions)
    validate_calendar(frame, sessions, quant["folds"])
    return frame.sort_values(["forecast_date", "stock"]).reset_index(drop=True)


if __name__ == "__main__":
    assets, calendar, audit = load_assets(load_config())
    print(len(assets), "symbol-days,", len(calendar), "sessions", audit)
