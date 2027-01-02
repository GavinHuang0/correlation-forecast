"""5G exploratory checks. Apply each input screen independently to the frozen queue."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits

from scripts import news5g_eval as ev, news5g_features as fg
from scripts.compare_news_provider_overlap import normalize_title
from scripts.forecast_transfer import common, csv
from scripts.news5g_features import ID, KEY

REPORT = fg.REPORT / "filters"
LOCAL = fg.LOCAL / "filters"
LOOKBACK = pd.Timedelta(hours=72)
THRESHOLD = .80


def near_duplicates(a):
    """Only the earlier triangle of pair similarities is eligible. Keep the first exact input."""
    d = a.sort_values(["publication", "article_id"]).drop_duplicates(ID).reset_index(drop=True)
    if d.empty or d[ID].isna().any() or d.article_id.duplicated().any():
        raise ValueError("Invalid input identifiers")
    title = d.headline.map(normalize_title).to_numpy()
    if (title == "").any():
        raise ValueError("Empty normalized headline")
    text = d.headline + " " + d.headline + "\n" + d.description
    vec = HashingVectorizer(n_features=2**19, ngram_range=(1, 2), stop_words="english",
                            alternate_sign=False, norm="l2").transform(text)
    ordered = pd.DatetimeIndex(d.publication)
    left = ordered.searchsorted(ordered - LOOKBACK)
    same = np.zeros(len(d), dtype=bool)
    peak = np.zeros(len(d))
    for start in range(0, len(d), 200):
        end = min(len(d), start + 200)
        first = left[start]
        sim = (vec[start:end] @ vec[first:end].T).toarray()
        for i in range(start, end):
            if i > left[i]:
                same[i] = (title[left[i]:i] == title[i]).any()
                peak[i] = sim[i - start, left[i] - first:i - first].max()
    return d[[ID]].assign(same_title=same, max_cosine=peak, removed=same | (peak >= THRESHOLD))


def screens(a, excluded):
    """Never use a development match as evidence for removing another article."""
    d = a[~a[ID].isin(excluded)].copy()
    prior = near_duplicates(d)
    masks = {"base": pd.Series(True, index=d.index),
             "near72": ~d[ID].isin(prior.loc[prior.removed, ID])}
    for name, minutes in [("before0845", 15), ("before0800", 60)]:
        masks[name] = d.publication < (d.cutoff - pd.Timedelta(minutes=minutes))
    return prior, {name: d[keep] for name, keep in masks.items()}


def design(grid, a, x, scores, firms, tag):
    """No backfilling. Stock and market features are subsets of the original selection."""
    x = x[x.article_id.isin(a.article_id)].reset_index(drop=True)
    m = a[a.market_candidate_first]
    if not x["copy"].equals(x.duplicated(KEY + [ID])):
        raise ValueError("Filter changed exact copy order")
    n = fg.counts(grid, x, m)
    counts = np.log1p(n)
    frame, _, expanded, rel, attrs = fg.semantics(grid, x, m, scores, firms, tag)
    out = {"dedup": counts[["n_dedup"]], "timing": counts[fg.TIMING],
           tag: pd.concat([counts[fg.TIMING], frame[expanded + rel + attrs]], axis=1)}
    info = dict(excerpts=a[ID].nunique(), stock_excerpts=x[ID].nunique(), market_excerpts=len(m),
                unique_assignments=int(n.n_dedup.sum()), stock_days=len(grid),
                issuer_days=int(n.n_issuer.gt(0).sum()), peer_days=int(n.n_peer.gt(0).sum()),
                market_mornings=m.forecast_date.nunique(), unassigned=int(n.n_raw.eq(0).sum()))
    return out, info


def build(tag):
    grid, a, x, excluded, paths = fg.load()
    cols = ["article_id", "headline", "description"]
    text = pd.read_parquet(fg.RAW / "articles.parquet", columns=cols)
    a = a.merge(text, how="left", on="article_id", validate="1:1")
    article = fg.LOCAL / f"{tag}_article.parquet"
    firm = fg.LOCAL / f"{tag}_firm.parquet"
    scores, firms = pd.read_parquet(article), pd.read_parquet(firm)
    fg.check_scores(a, x, scores, firms)
    decisions, variants = screens(a, excluded)
    feat = fg.LOCAL / "features.parquet"
    sets = fg.LOCAL / "sets.json"
    source = pd.read_parquet(feat).sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(grid, source[KEY])
    names = json.loads(sets.read_bytes())
    paths += [article, firm, feat, sets, Path("scripts/news5g_features.py"),
              Path("scripts/compare_news_provider_overlap.py")]
    inputs, pairs, ledger = {}, [], []
    for name, part in variants.items():
        matrices, row = design(grid, part, x, scores, firms, tag)
        for model, frame in matrices.items():
            key, base = name + "_" + model, "base_" + model
            values = frame.to_numpy()
            if name == "base":
                pd.testing.assert_frame_equal(frame, source[names[model]])
            else:
                pairs.append((key, base))
            inputs[key] = values
            if (values > inputs[base] + 1.e-10).any():
                raise ValueError("Removing inputs unexpectedly increased an exposure")
            row[model + "_changed_rows"] = int(np.any(np.abs(inputs[base] - values) > 1.e-10, axis=1).sum())
        ledger.append(dict(screen=name, **row))
    return grid, inputs, pairs, pd.DataFrame(ledger), decisions, paths


def main(tag):
    dest = LOCAL if tag == "hybrid" else LOCAL / tag
    out = REPORT if tag == "hybrid" else dest
    grid, inputs, pairs, ledger, decisions, paths = build(tag)
    print(ledger.to_string(index=False), flush=True)
    common.atomic_parquet(dest / "duplicate_decisions.parquet", decisions)
    paths.extend([dest / "duplicate_decisions.parquet", REPORT / "README.md",
                  Path("scripts/news5g_filters.py"), Path("scripts/news5g_eval.py"),
                  Path("scripts/forecast_evidence.py"), Path("scripts/earnings_persistence_analysis.py"),
                  Path("scripts/selection_benchmark.py"), ev.SELECTION, ev.ROOT / "PLAN.md"])
    tables, predictions, summary = {}, [], {}
    idx = pd.MultiIndex.from_frame(grid)
    for target in fg.frozen.CHOICES:
        panel = ev.panel(target)
        pos = idx.get_indexer(pd.MultiIndex.from_frame(panel[KEY]))
        if (pos < 0).any() or len(np.unique(pos)) != len(pos):
            raise ValueError("Incomplete comparison")
        by_target = {k: v[pos] for k, v in inputs.items()}
        rows, pred, info = ev.evaluate(panel, by_target, pairs, by_target["base_dedup"][:, 0] == 0.)
        summary[target] = info
        predictions.append(pred)
        for k, d in rows.items():
            tables.setdefault(k, []).append(d)
        paths += [ev.LABELS / f"{target}.parquet", fg.frozen.DATA / f"{target}.csv"]
    forecast = pd.concat(predictions, ignore_index=True)
    if len(forecast) != 59160 or forecast.duplicated(fg.frozen.KEY).any() or forecast.protected.sum() != 8744:
        raise ValueError("Invalid scored forecast sample")
    common.atomic_parquet(dest / "predictions.parquet", forecast)
    paths.append(dest / "predictions.parquet")
    tables["screens"] = [ledger]
    for k, blocks in tables.items():
        path = out / f"{k}.csv"
        csv(path, pd.concat(blocks, ignore_index=True))
        paths.append(path)
    common.atomic_json(out / "audit.json", dict(
        exploratory=True, method=tag, coverage=summary, threshold=THRESHOLD, horizon_hours=72,
        title_matches=int(decisions.same_title.sum()), cosine_matches=int(decisions.max_cosine.ge(THRESHOLD).sum()),
        union_matches=int(decisions.removed.sum()), files={p.as_posix(): common.sha256_file(p) for p in paths}))
    print("Verified and scored", len(forecast), "rows", tag)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tag", choices=("emb", "hybrid"), default="hybrid")
    with threadpool_limits(limits=1):
        main(cli.parse_args().tag)
