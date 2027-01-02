"""Recompute the 5E headline scores and the 5F coverage identities from saved tables."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

NEWS = Path("experiments/forecast_transfer/news")
MODELS = NEWS / "extractors"
SOURCES = NEWS / "providers"


def verify_files():
    files = {}
    manifests = [MODELS / "audit.json", SOURCES / "joint.json"]
    manifests.extend(SOURCES / name / "audit.json" for name in ("alpaca", "alpha", "filings"))
    for manifest in manifests:
        for name, expected in json.loads(manifest.read_bytes())["files"].items():
            if name not in files:
                digest = hashlib.sha256()
                with Path(name).open("rb") as stream:
                    for chunk in iter(lambda: stream.read(2 ** 20), b""):
                        digest.update(chunk)
                files[name] = digest.hexdigest()
            if files[name] != expected:
                raise ValueError(f"File mismatch for {name} in {manifest}")
    return len(files)


def scores(group, k):
    y = group.actual.to_numpy()
    p = group[[f"p{j}" for j in range(k)]].to_numpy()
    if (p < 0).any() or not np.isfinite(p).all():
        raise ValueError("Invalid probability")
    np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-8)
    guess = p.argmax(axis=1)
    f1 = f1_score(y, guess, labels=np.unique(y), average="macro", zero_division=0)
    brier = (1 - 2 * p[np.arange(len(y)), y] + (p ** 2).sum(axis=1)).mean()
    return np.array([f1, (guess == y).mean(), brier])


def verify_scores():
    audit = json.loads((MODELS / "audit.json").read_bytes())
    labels = pd.read_csv(NEWS / "reference/labels.csv", keep_default_na=False).set_index("uid")
    for split in ("primary", "strict"):
        sub = labels.loc[labels[split]]
        dev = sub[sub.split == "development"]
        test = sub[sub.split == "evaluation"]
        if dev.published.max() >= test.published.min() or set(dev.component) & set(test.component):
            raise ValueError(f"Training overlap for {split}")
    test = labels[labels.primary & labels.split.eq("evaluation")]
    data = pd.read_csv(MODELS / "probabilities.csv", dtype={"key": str}, float_precision="round_trip")
    if len(data) != audit["rows"] or data.duplicated(["field", "model", "key"]).any():
        raise ValueError("Unexpected primary predictions")
    cols = ["f1", "accuracy", "brier"]
    metrics = pd.read_csv(MODELS / "metrics.csv").query("sample == 'primary'").set_index(["field", "model"])
    core = pd.read_csv(MODELS / "core.csv").query("sample == 'primary'").set_index("model")
    legacy = pd.read_csv(MODELS / "legacy.csv").set_index("uid")
    matched = pd.read_csv(MODELS / "matched.csv").set_index("model")
    if not legacy.index.is_unique or len(legacy) != 77:
        raise ValueError("Unexpected W17 overlap")
    np.testing.assert_allclose(scores(legacy, 4), matched.loc["flan_w17", cols].to_numpy(float), atol=1e-8)
    results = {}
    for (field, model), g in data.groupby(["field", "model"]):
        ids = g.key.str[:16]
        ref = test.loc[ids]
        if field == "firm":
            truth = [int(t in firms.split("+")) for t, firms in zip(g.key.str[17:], ref.firms)]
        elif field == "surprise":
            truth = ref.surprise.ne("X").astype(int)
        elif field == "review":
            truth = ref.review_flag.astype(int)
        elif field == "relation":
            truth = ref.novelty.map({"N": 0, "C": 0, "U": 1, "R": 2})
            if ref.context_id.eq("").any():
                raise ValueError("Missing earlier context")
        else:
            truth = ref[field].map(audit["codes"][field].index)
        np.testing.assert_array_equal(g.actual, truth)
        metric = metrics.loc[(field, model)]
        if len(g) != metric.n:
            raise ValueError("Support mismatch")
        result = scores(g, len(audit["codes"][field]))
        np.testing.assert_allclose(result, metric[cols].to_numpy(float), atol=1e-8)
        if field in ("event", "status", "scope") and model in core.index:
            results.setdefault(model, []).append(result)
        if field == "event":
            same = g.set_index("key").loc[legacy.index]
            np.testing.assert_array_equal(same.actual, legacy.actual)
            np.testing.assert_allclose(scores(same, 4), matched.loc[model, cols].to_numpy(float), atol=1e-8)
    if len(results) != len(core) or any(len(v) != 3 for v in results.values()):
        raise ValueError("Incomplete core scores")
    for model, parts in results.items():
        np.testing.assert_allclose(np.mean(parts, axis=0), core.loc[model, cols].to_numpy(float), atol=1e-8)
    return len(data)


def verify_joint():
    d = pd.read_csv(SOURCES / "joint.csv")
    key = ["horizon", "window", "method", "filing"]
    if d.duplicated(key + ["group"]).any():
        raise ValueError("Duplicate coverage group")
    added = d.alpaca_added.fillna(0)
    overlap = d.both.fillna(0)
    np.testing.assert_array_equal(d.filings_new - overlap, d.residual_filings)
    np.testing.assert_array_equal(d.names + added + d.residual_filings, d["union"])
    np.testing.assert_allclose(d["union"] / d.rows, d.share, atol=1e-9)
    # Reconcile every coverage variant against the individual companies.
    stocks = pd.read_csv(SOURCES / "alpaca/daily.csv").stock.unique()
    counts = ["rows", "names", "alpaca_added", "filings_new", "both", "residual_filings", "union"]
    by_stock = d[d.group.isin(stocks)].groupby(key)[counts].sum(min_count=1)
    all_stocks = d[d.group.eq("all")].set_index(key)[counts].sort_index()
    if len(stocks) != 30 or len(all_stocks) != 36:
        raise ValueError("Incomplete source comparison")
    pd.testing.assert_frame_equal(all_stocks, by_stock)
    return len(all_stocks)


if __name__ == "__main__":
    print(f"Verified {verify_files()} files across five manifests, {verify_scores()} predictions "
          f"and {verify_joint()} coverage comparisons.")
