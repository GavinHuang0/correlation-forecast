"""Read-only access to the December 2026 trading checkpoint. Run from the repo root."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from scripts import hybrid_experiment as v12
from scripts import hybrid_inputs as inputs
from scripts import hybrid_signal
from scripts import universe_transfer_models as models
from scripts.continuous_spread_data import _verify


ROOT = Path("models/trading/v12")
REPLAY = inputs.ARCHIVE / "replay"
KEYS = [*hybrid_signal.KEYS, "asof_session"]
RHO = "predicted_correlation"


class _ElasticNet:
    """Inference only, with the original imputation and scaling in feature order."""

    def __init__(self, state):
        self.state = state

    def predict(self, frame):
        x = frame.to_numpy(float)
        p = self.state
        x = np.where(np.isnan(x), p["median"], x)
        return ((x - p["mean"]) / p["scale"]) @ p["coef"] + p["intercept"]


def load_checkpoint():
    """Restore the two rankers, T2 ETF ensemble and full-precision edge calibration."""
    path = ROOT / "checkpoint.json"
    _verify(path, path.with_suffix(".sha256").read_text().split()[0])
    state = json.loads(path.read_bytes())
    for name, digest in state["sha256"].items():
        _verify(Path(name), digest)
    fit = json.loads((v12.v10.RESULTS / "summary.json").read_bytes())["fit"]
    upstream, downstream = fit["correlation"], fit["spread"]
    features = list(models.CORRELATION_FEATURES)
    logs = sorted(set(features) & set(models.common.panel_schema.LOG1P_FEATURES))
    if features != upstream["features"] or logs != state["log1p"]:
        raise ValueError("T2 ETF feature order or transformation changed")
    tree = XGBRegressor()
    tree.load_model(ROOT / "t2_etf_tree.json")
    fold = downstream["fold"]
    spread = models.SpreadFit(downstream["models"], fold)
    corr = models.CorrelationFit(tree, _ElasticNet(state["elastic_net"]), upstream["tree_weight"], fold)
    return spread, corr, pd.DataFrame(state["calibration"])


def align_forecasts(panel, forecasts):
    """Require exactly one raw T2 ETF prediction for every historical input key."""
    if set(forecasts.columns) != {*KEYS, RHO} or not forecasts.columns.is_unique:
        raise ValueError(f"Expected only {KEYS} and {RHO}")
    index = pd.MultiIndex.from_frame(panel[KEYS])
    values = forecasts.set_index(KEYS)[RHO]
    if (len(values) != len(index) or not index.is_unique or not values.index.is_unique
            or not index.isin(values.index).all()):
        raise ValueError("Forecast keys do not match the replay")
    rho = values.reindex(index).to_numpy(float)
    if not np.isfinite(rho).all() or (np.abs(rho) > 1).any():
        raise ValueError("Expected finite raw correlations in [-1, 1]")
    return rho


def replay_candidates(forecasts=None):
    """Reconstruct historical scores and candidate pairs without realized returns or P&L."""
    spec, cfg = inputs.design()
    spread, corr, calibration = load_checkpoint()
    manifest = json.loads((inputs.RESULTS / "replay/manifest.json").read_bytes())["sha256"]
    for name, digest in manifest.items():
        if name.endswith(".py") or Path(name) == REPLAY / "inputs.json":
            _verify(Path(name), digest)
    raw, prices, sessions, _ = v12.load_inputs(REPLAY)
    rows, _ = v12.window(raw, sessions, spec["replay"])
    panel = hybrid_signal.preopen(rows, prices, sessions)
    panel["fold"] = spread.fold["name"]
    panel["end_date"] = sessions.take(sessions.get_indexer(panel.forecast_date) + 4)
    panel[RHO] = (models.predict_correlation(corr, panel) if forecasts is None
                  else align_forecasts(panel, forecasts))
    scores = models.predict_spread(spread, panel)
    pairs = models.candidates(scores, calibration, .02, cfg)
    return scores, pairs, v12.compare.hybrid_pairs(pairs)


def verify_replay():
    """Check the saved fit against archived stock scores, pairs and actual A/B/H entries."""
    hashes = json.loads((inputs.RESULTS / "replay/manifest.json").read_bytes())["sha256"]

    def read(name):
        path = REPLAY / name
        _verify(path, hashes[path.as_posix()])
        return pd.read_parquet(path)

    scores, pairs, hybrid = replay_candidates()
    for actual, expected in ((scores, read("scores.parquet")),
                             (pairs, read("expanded75/candidates.parquet"))):
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=0., atol=1e-12)
    start = json.loads(inputs.PROTOCOL.read_bytes())["replay"]["start"]
    columns = ["forecast_date", "sector", "benchmark", "long", "short", "hedge", "entry_weight"]
    entries = 0
    for arm, (schedule, picker) in v12.compare.ARMS.items():
        candidates = hybrid if arm == "H" else pairs[pairs.model.eq(arm)]
        chosen = candidates[candidates.forecast_date.ge(start) & candidates.rank_net.le(3)]
        actual = chosen.assign(entry_weight=chosen.size_net)
        orders = read(f"expanded75/{schedule}_orders.parquet")
        expected = orders[orders.variant.eq(picker)]
        left, right = (table[columns].sort_values(columns[:2], ignore_index=True)
                       for table in (actual, expected))
        pd.testing.assert_frame_equal(left, right, check_exact=False, rtol=0., atol=1e-12)
        entries += len(left)
    print(f"Matched {len(scores):,} scores, {len(pairs):,} pairs and {entries:,} A/B/H entries.")


if __name__ == "__main__":
    verify_replay()
