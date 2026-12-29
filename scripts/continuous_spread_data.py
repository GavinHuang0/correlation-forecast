"""Input lock, pre-open covariates and continuous five-session spread labels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import spread_return_data as v1
from scripts.build_bollerslev_core_features import sha256_file
from scripts.spread_return_experiment import feature_sets


PROTOCOL = Path("config/spread_return_v2.json")
HORIZON = 5
GROUP = ["fold", "forecast_date", "sector"]


def _verify(path: Path, expected: str) -> None:
    if sha256_file(path) != expected:
        raise ValueError(f"Input hash mismatch: {path}")


def load_config() -> dict:
    """Verify the v2 lock and the v1 data chain used for both models and replay."""
    _verify(PROTOCOL, PROTOCOL.with_suffix(".sha256").read_text().split()[0])
    cfg = json.loads(PROTOCOL.read_bytes())
    source = cfg["source"]
    manifest = Path(source["v1_manifest"])
    _verify(manifest, source["v1_manifest_sha256"])
    evidence = json.loads(manifest.read_bytes())
    previous = Path(source["v1_config"])
    _verify(previous, evidence["protocol_sha256"])
    _verify(Path(source["quant_config"]), json.loads(previous.read_bytes())["sha256"]["quant_protocol"])
    panel = Path(source["v1_panel"])
    replay = panel.parent / "primary"
    for path in (panel, replay / "predictions.parquet", replay / "daily_returns.parquet"):
        _verify(path, evidence["sha256"][path.as_posix()])
    return cfg


def features(cfg: dict, estimator: str, model: str) -> list[str]:
    """Reuse the exact v1 feature ordering, including explicit levels for trees."""
    lookup = {"pairwise_logit": "ridge", "pairwise_tree": "xgboost"}
    if estimator not in lookup or model not in ("A", "B"):
        raise ValueError(f"Unknown estimator or model: {estimator}/{model}")
    previous = json.loads(Path(cfg["source"]["v1_config"]).read_bytes())
    return feature_sets(previous, lookup[estimator])[model]


def _folds(cfg: dict) -> list[dict]:
    return json.loads(Path(cfg["source"]["quant_config"]).read_bytes())["folds"]


def study_calendar(cfg: dict, study: dict | str, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Keep every official trading date including inactive and wind-down days."""
    if isinstance(study, str):
        study = cfg["studies"][study]
    by_name = {f["name"]: f for f in _folds(cfg)}
    parts = []
    for index in range(study["first_test"], study["last_test"] + 1):
        fold = by_name[f"fold_{index:02d}"]
        dates = sessions[(sessions >= fold["test_start"]) & (sessions <= fold["test_end"])]
        if len(dates) < HORIZON:
            raise ValueError(f"Missing test calendar for {fold['name']}")
        parts.append(pd.DataFrame({"fold": fold["name"], "trade_date": dates}))
    calendar = pd.concat(parts, ignore_index=True)
    if calendar.trade_date.duplicated().any() or not calendar.trade_date.is_monotonic_increasing:
        raise ValueError("Overlapping or non-chronological test dates")
    return calendar


def attach_target(
    signals: pd.DataFrame, prices: pd.DataFrame, sessions: pd.DatetimeIndex
) -> pd.DataFrame:
    """Use fixed adjusted shares from entry open to fifth close, including four nights."""
    if sessions.hasnans or not sessions.is_unique or not sessions.is_monotonic_increasing:
        raise ValueError("Invalid official session calendar")
    entry = sessions.get_indexer(signals["forecast_date"])
    if (entry < 1).any() or (entry + HORIZON > len(sessions)).any():
        raise ValueError("Missing official session for prior close or holding window")
    if not np.array_equal(sessions.take(entry - 1).to_numpy(), signals.asof_session.to_numpy()):
        raise ValueError("Stale or future market features")
    dates = entry[:, None] + np.arange(HORIZON)
    daily = prices.pivot(index="trade_date", columns="symbol", values=["open", "close"])
    daily = daily.reindex(sessions)
    opens = daily["open"]
    closes = daily["close"].reindex(columns=opens.columns)
    legs = []
    for key in ("stock", "benchmark"):
        idx = opens.columns.get_indexer(signals[key])[:, None]
        if (idx < 0).any():
            raise ValueError(f"Missing {key} price series")
        start = opens.to_numpy()[dates, idx]
        end = closes.to_numpy()[dates, idx]
        if any(not np.isfinite(x).all() or (x <= 0).any() for x in (start, end)):
            raise ValueError(f"Invalid or missing {key} mark in holding window")
        legs.append(end[:, -1] / start[:, 0] - 1.0)
    actual = legs[0] - signals.rolling_beta.to_numpy() * legs[1]
    if not np.isfinite(actual).all():
        raise ValueError("Nonfinite spread return")
    return signals.assign(actual_return=actual, end_date=sessions.take(dates[:, -1]))


def build_panel(cfg: dict, prices: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    # Read an allowlist so neither old intraday targets nor news enter the panel.
    predictors = features(cfg, "pairwise_tree", "B")
    keys = ["fold", *v1.KEYS, "asof_session"]
    signals = pd.read_parquet(cfg["source"]["v1_panel"], columns=keys + predictors)
    if signals[keys].isna().any().any() or not np.isfinite(signals[predictors].to_numpy(float)).all():
        raise ValueError("Missing keys or predictors")
    groups = signals.groupby(GROUP)
    if not groups.stock.nunique().eq(6).all() or not groups.benchmark.nunique().eq(1).all():
        raise ValueError("Expected exactly six stocks and one ETF per sector-date")
    np.testing.assert_allclose(
        signals.predicted_correlation - signals.persistence_correlation,
        signals.predicted_correlation_change, atol=1e-12, rtol=0,
    )
    panel = attach_target(signals, prices, sessions)
    v1.validate_calendar(panel, sessions, _folds(cfg))
    return panel.sort_values([*GROUP, "stock"], ignore_index=True)
