"""Recover July's shadow-book inputs without replacing any v10 trading decisions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import universe_transfer_experiment as v10
from scripts.continuous_spread_data import _verify, sha256_file
from scripts.spread_return_experiment import write_json


SOURCE = Path("outputs/spread_return/v11/source")
MANIFEST = v10.RESULTS / "manifest.json"
MANIFEST_SHA256 = "989d712df7f7b774e44b99c59ddd3ff8795d293baf7c3485d5b624bfe77dc845"
START = "2026-07-01"


def _archive():
    _verify(MANIFEST, MANIFEST_SHA256)
    manifest = json.loads(MANIFEST.read_bytes())
    _verify(v10.PROTOCOL, manifest["protocol_sha256"])
    for filename, digest in manifest["sha256"].items():
        _verify(Path(filename), digest)
    spec = v10.load_spec()
    summary = json.loads((v10.RESULTS / "summary.json").read_bytes())
    if summary["skipped_entry_dates"] or summary["protocol_sha256"] != manifest["protocol_sha256"]:
        raise ValueError("Expected the complete v10 entry calendar")
    return spec, summary


def _overlap(new, saved, start):
    """Match every archived value in its original order, including missingness."""
    holdout = new.loc[new.forecast_date.ge(start)].reset_index(drop=True)
    pd.testing.assert_frame_equal(holdout, saved.reset_index(drop=True), atol=1e-12, rtol=0.)
    return holdout


def _rebuild_features():
    spec, summary = _archive()
    test = spec["evaluation"]
    raw, prices, sessions, provenance = v10.features.build(
        v10.ROOT, start=START, end=test["end"])
    for key in ["input_sha256", "verified_chunks_sha256"]:
        if provenance[key] != summary["inputs"][key]:
            raise ValueError("The original historical data have changed")
    _overlap(raw, pd.read_parquet(v10.OUT / "features.parquet"), test["start"])
    pd.testing.assert_frame_equal(prices, pd.read_parquet(v10.OUT / "prices.parquet"), check_exact=True)
    pd.testing.assert_index_equal(sessions, pd.DatetimeIndex(
        pd.read_parquet(v10.OUT / "sessions.parquet").session), check_names=False)
    SOURCE.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(SOURCE / "features.parquet", index=False)
    write_json(SOURCE / "features.json", {
        "v10_manifest": MANIFEST_SHA256, "verified_chunks_sha256": provenance["verified_chunks_sha256"],
        "sha256": sha256_file(SOURCE / "features.parquet")})


def _dates(raw, sessions, test):
    days = sessions[(sessions >= START) & (sessions <= test["end"])]
    calendar = pd.DataFrame({"trade_date": days, "fold": test["fold"]})
    holdout = raw[raw.forecast_date.ge(test["start"])]
    v10.evaluation_dates(holdout, sessions, test)
    if (not pd.DatetimeIndex(sorted(raw.forecast_date.unique())).equals(days[:-4])
            or not raw.groupby("forecast_date").size().eq(50).all()
            or raw.duplicated(["forecast_date", "stock"]).any()
            or not np.array_equal(raw.asof_session, sessions.take(sessions.get_indexer(raw.forecast_date)-1))):
        raise ValueError("Missing or misaligned stock-date in the extended input history")
    return calendar


def _prices():
    return (pd.read_parquet(v10.OUT / "prices.parquet"),
            pd.DatetimeIndex(pd.read_parquet(v10.OUT / "sessions.parquet").session, name=None))


def _native_daily(study, dates):
    saved = []
    for model in "AB":
        daily = pd.read_parquet(v10.OUT / study / f"{model}_sectors_daily.parquet")
        own = daily.loc[daily.variant.eq(model)]
        if not np.array_equal(own.trade_date, dates):
            raise ValueError("Missing native portfolio dates")
        saved.append(own.assign(model=model, variant="net"))
    return pd.concat(saved, ignore_index=True)


def _cache_keys(studies):
    return ["features.parquet", "july_panel.parquet", *[f"{k}_july.parquet" for k in studies]]


def _verify_cache(audit, studies):
    if (audit["v10_manifest"] != MANIFEST_SHA256 or set(audit["sha256"]) != set(_cache_keys(studies))
            or audit["builder_sha256"] != sha256_file(Path(__file__))):
        raise ValueError("Wrong v11 input cache or builder, rerun prepare_v10()")
    for name, digest in audit["sha256"].items():
        _verify(SOURCE / name, digest)


def prepare_v10(*, rebuild_features=False):
    """Compute a July warmup and require a full replay of v10 before caching it."""
    spec, summary = _archive()
    test = spec["evaluation"]
    cutoff = test["start"]
    if rebuild_features or not (SOURCE / "features.json").is_file():
        _rebuild_features()
    provenance = json.loads((SOURCE / "features.json").read_bytes())
    if (provenance["v10_manifest"] != MANIFEST_SHA256
            or provenance["verified_chunks_sha256"] != summary["inputs"]["verified_chunks_sha256"]):
        raise ValueError("Mismatched feature history")
    _verify(SOURCE / "features.parquet", provenance["sha256"])
    raw = pd.read_parquet(SOURCE / "features.parquet")
    prices, sessions = _prices()
    calendar = _dates(raw, sessions, test)
    raw, skipped = v10.filter_entries(raw)
    if skipped:
        raise ValueError(f"Required pre-open history missing on {skipped}")
    members = pd.read_csv(v10.RESULTS / "membership.csv")
    if not (members.filed.lt(START) & members.effective_from.le(START)
            & members.effective_until_exclusive.gt(test["end"])).all():
        raise ValueError("July would predate publication or eligibility")
    corr, corr_fit = v10.models.fit_correlation()
    model, calibration, fit = v10.models.fit_spread()
    if (corr_fit["validation_last_label"] >= START or calibration.valid_end.ge(START).any()
            or corr_fit["panel_sha256"] != summary["fit"]["correlation"]["panel_sha256"]
            or fit["panel_sha256"] != summary["fit"]["spread"]["panel_sha256"]):
        raise ValueError("Wrong training data or cutoff")
    raw["predicted_correlation"] = v10.models.predict_correlation(corr, raw)
    panel, _ = v10.hedge.build(raw.assign(fold=test["fold"]), prices, sessions, "fixed")
    old = pd.read_parquet(v10.OUT / "fixed_panel.parquet")
    actual = _overlap(panel, old, cutoff)
    scores = v10.models.predict_spread(model, panel.drop(columns=["day_target", "night_target", "actual_return"]))
    old_scores = pd.read_parquet(v10.OUT / "scores.parquet")
    replay = _overlap(scores, old_scores, cutoff)
    fields = ["day_raw", "night_raw", "day_std", "night_std"]
    audit = {
        "v10_manifest": MANIFEST_SHA256, "builder_sha256": sha256_file(Path(__file__)),
        "verified_chunks_sha256": provenance["verified_chunks_sha256"],
        "warmup_start": START, "evaluation_start": cutoff, "warmup_sessions": int(calendar.trade_date.lt(cutoff).sum()),
        "last_training_label": corr_fit["validation_last_label"], "replayed_forecasts": len(actual),
        "max_correlation_error": float((actual.predicted_correlation - old.predicted_correlation).abs().max()),
        "max_score_error": float((replay[fields] - old_scores[fields]).abs().max().max()),
        "studies": {},
    }
    cfg = v10.models._locked(2)
    for name in spec["studies"]:
        eligible = members.loc[members.new_only, "stock"] if name == "new_only" else members.stock
        pairs = v10.models.candidates(scores[scores.stock.isin(eligible)], calibration, .02, cfg)
        archived = pd.read_parquet(v10.OUT / name / "candidates.parquet")
        matching = _overlap(pairs, archived, cutoff)
        july = pairs[pairs.forecast_date.lt(cutoff)]
        audit["studies"][name] = {
            "warmup_pairs": len(july), "replayed_pairs": len(matching),
            "max_expected_net_error": float((matching.expected_net - archived.expected_net).abs().max()),
        }
        july.to_parquet(SOURCE / f"{name}_july.parquet", index=False)
    panel.loc[panel.forecast_date.lt(cutoff)].to_parquet(SOURCE / "july_panel.parquet", index=False)
    audit["sha256"] = {name: sha256_file(SOURCE / name) for name in _cache_keys(spec["studies"])}
    write_json(SOURCE / "audit.json", audit)
    return audit


def load_v10():
    """Return the continuous July history and the untouched Aug–Dec portfolios."""
    spec, _ = _archive()
    test = spec["evaluation"]
    audit = json.loads((SOURCE / "audit.json").read_bytes())
    _verify_cache(audit, spec["studies"])
    prices, sessions = _prices()
    july = pd.read_parquet(SOURCE / "july_panel.parquet")
    archived = pd.read_parquet(v10.OUT / "fixed_panel.parquet")
    panel = pd.concat([july, archived], ignore_index=True)
    calendar = _dates(panel, sessions, test)
    replay, paths = v10.hedge.build(panel, prices, sessions, "fixed")
    pd.testing.assert_frame_equal(replay, panel, atol=1e-12, rtol=0.)
    dates = calendar.loc[calendar.trade_date.ge(test["start"]), "trade_date"]
    archives = {}
    for name in spec["studies"]:
        warm = pd.read_parquet(SOURCE / f"{name}_july.parquet")
        saved = pd.read_parquet(v10.OUT / name / "candidates.parquet")
        full = pd.concat([warm, saved], ignore_index=True)
        full = full.sort_values(["model", "fold", "forecast_date", "sector"], ignore_index=True)
        if (len(full) != 10 * (len(calendar)-4) or full.duplicated(["model", "sector", "forecast_date"]).any()
                or not warm.forecast_date.lt(test["start"]).all()):
            raise ValueError("Inconsistent candidate history")
        archives[name] = full, _native_daily(name, dates)
    return panel, paths, prices, sessions, calendar, archives, audit


if __name__ == "__main__":
    print(json.dumps(prepare_v10(), indent=2))
