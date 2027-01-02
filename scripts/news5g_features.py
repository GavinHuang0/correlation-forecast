"""5G. Build paired stock-day counts and text features without any outcome fields.

Run with no arguments for controls or list the complete set of available tags,
e.g. python -m scripts.news5g_features w17 words emb qwen hybrid.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import selection_benchmark as frozen
from scripts.forecast_transfer import common, csv
from scripts.news5g_prepare import LOCAL, RAW, REPORT

DAY = "forecast_date"
KEY = [DAY, "sector", "stock"]
ID = "extract_id"
PAIR = [ID, "stock"]
EXCLUDE = LOCAL / "exclude.parquet"
FILINGS = LOCAL.parent / "providers/filings/flags.parquet"
W17 = Path("data/features/news_semantic/massive_v3/flan_w17_lite_k16/daily_features.parquet")
TAGS = ("w17", "words", "emb", "qwen", "hybrid")
EVENT = ["event_" + k for k in "OPMX"]
SCOPE = ["scope_" + k for k in "FSMX"]
STATUS = ["status_" + k for k in "FAO"]
ROLES = ["issuer", "peer", "market"]
TIMING = ["n_" + role + "_" + t for role in ROLES for t in ("earlier", "overnight")]


def load():
    paths = [RAW / "articles.parquet", RAW / "assignments.parquet", FILINGS]
    expected = {}
    for file in (REPORT.parent / "routing/audit.json", REPORT.parent / "providers/filings/audit.json"):
        expected.update(json.loads(file.read_bytes())["files"])
    for file in paths:
        if common.sha256_file(file) != expected[file.as_posix()]:
            raise ValueError("Changed source " + str(file))
    a = pd.read_parquet(paths[0], columns=["article_id", ID, DAY, "publication", "cutoff", "text_sha256",
                "selected", "afterclose", "primary", "market_candidate", "market_candidate_first"])
    a = a[a.primary].copy()
    x = pd.read_parquet(paths[1], columns=KEY + ["article_id", "publication", "text_sha256",
                "visible", "peer_visible", "peers_seen", "old_named", "old_peer", "copy"])
    x = x.merge(a[["article_id", DAY, "publication", "text_sha256", ID, "afterclose"]],
                how="left", validate="m:1")
    if (a.isna().any().any() or x.isna().any().any() or (a.publication >= a.cutoff).any()
            or a.duplicated("article_id").any() or a[ID].nunique() != 17934
            or not x["copy"].equals(x.duplicated(KEY + [ID]))
            or set(x.article_id) != set(a.loc[a.selected, "article_id"])
            or not x.groupby(["article_id", "sector"]).size().eq(6).all()):
        raise ValueError("5C grid or excerpt mismatch")
    excluded = pd.read_parquet(EXCLUDE)[ID]
    if (len(excluded) != 332 or excluded.duplicated().any() or not excluded.isin(a[ID]).all()):
        raise ValueError("Unexpected development overlap")
    grid = frozen.load("t1_etf")[KEY].sort_values(KEY).reset_index(drop=True)
    return grid, a, x, excluded, paths + [EXCLUDE, frozen.MANIFEST, frozen.DATA / "t1_etf.csv"]


def summarize(d, grid, columns, *, market=False):
    """Zero-fill empty mornings after aggregation. Never assign a market story to a firm."""
    keys = [DAY] if market else KEY
    totals = d.groupby(keys, sort=False)[columns].sum().reset_index()
    out = grid.merge(totals, on=keys, how="left", validate="m:1" if market else "1:1")
    return out[columns].fillna(0.).astype(float)


def counts(grid, assignments, market):
    """Overlapping roles are separate predictors. An article contributes at most once per role."""
    x = assignments.copy()
    keep = ~x["copy"]
    x["n_raw"] = 1
    x["n_dedup"] = keep
    x["n_legacy_issuer"] = keep & x.old_named
    x["n_legacy_peer"] = keep & x.old_peer
    x["n_issuer"] = keep & x.visible
    x["n_peer"] = keep & x.peer_visible
    m = market.copy()
    m["n_market"] = 1
    m["n_selected_market"] = m.selected
    for frame, roles in [(x, ["issuer", "peer"]), (m, ["market", "selected_market"])]:
        for role in roles:
            col = "n_" + role
            frame[col + "_earlier"] = frame[col] * (~frame.afterclose)
            frame[col + "_overnight"] = frame[col] * frame.afterclose
    stock = summarize(x, grid, [c for c in x if c.startswith("n_")])
    broad = summarize(m, grid, [c for c in m if c.startswith("n_")], market=True)
    return pd.concat([stock, broad], axis=1)


def filings(grid, f):
    data = grid.merge(f, on=[DAY, "stock"], how="left", validate="1:1")
    if data.isna().any().any():
        raise ValueError("Missing filing day")
    other = data.other & ~data.scheduled & ~data.results
    overnight = other & data.specific & data.overnight_specific
    return pd.DataFrame({"filing_broad": other.astype(float), "filing_overnight": overnight.astype(float)})


def legacy_w17(grid, x):
    """Archived gate, routing and cues on the original all-article inputs, kept as a sensitivity."""
    shares = ["wlite_" + k for k in (
        "event_share_firm_operating_financial", "event_share_policy_corporate",
        "event_share_macro_market", "route_share_target_idiosyncratic", "route_share_peer_idiosyncratic",
        "route_share_common", "rule_status_cue_share_confirmed_action", "rule_status_cue_share_scheduled_expected",
        "rule_status_cue_share_rumor_unconfirmed", "rule_status_cue_share_analysis_opinion")]
    count = "wlite_selected_assignment_count"
    empty = "wlite_observed_no_selected_article"
    old = pd.read_parquet(W17, columns=KEY + ["variant_id", count, empty] + shares)
    old[DAY] = pd.to_datetime(old[DAY])
    d = grid.merge(old, on=KEY, how="left", validate="1:1")
    if (not d.variant_id.eq("canonical").all() or not d[empty].eq(d[count].eq(0)).all()
            or not d[shares].isna().eq(d[count].eq(0), axis=0).all().all()):
        raise ValueError("Unexpected archived W17 coverage")
    expected = summarize(x.assign(selected=1), grid, ["selected"])
    np.testing.assert_array_equal(d[count], expected.selected)
    d["wlite_log_selected"] = np.log1p(d[count])
    return d[["wlite_log_selected", empty] + shares].fillna(0.)


def check_scores(a, x, scores, firms):
    """Require exactly the 5C input keys and every explicitly visible article-company pair."""
    expected = a.loc[a.selected if firms is None else a.primary, ID]
    if scores[ID].duplicated().any() or set(scores[ID]) != set(expected):
        raise ValueError("Article probability keys differ")
    for cols in ([EVENT] if firms is None else [EVENT, SCOPE, STATUS]):
        p = scores[cols].to_numpy(float)
        if (not np.isfinite(p).all() or (p < 0.).any() or (p > 1.).any()
                or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-6)):
            raise ValueError("Invalid article score")
    if firms is not None:
        available = pd.MultiIndex.from_frame(firms[PAIR])
        need = pd.MultiIndex.from_frame(x.loc[x.visible, PAIR]).unique()
        if (available.has_duplicates or len(available) != len(need) or not need.isin(available).all()
                or not firms.p_central.between(0., 1.).fillna(False).all()):
            raise ValueError("Invalid company probabilities")


def relevance(x, firms):
    """A shared story contributes one mean across named peers, always excluding the target."""
    links = x.merge(firms[PAIR + ["p_central"]], on=PAIR, how="left", validate="m:1")
    if not links.visible.equals(links.p_central.notna()):
        raise ValueError("Unmatched visible firms")
    central = links.p_central.fillna(0.)
    total = central.groupby([links.article_id, links.sector]).transform("sum")
    peer = ((total - central) / links.peers_seen.clip(lower=1)).where(links.peer_visible, 0.)
    return central.to_numpy(), peer.to_numpy()


def semantics(grid, x, m, scores, firms, tag):
    """Compare all event extractors on selected IDs. Full designs add SPY market evidence."""
    fields = EVENT if firms is None else EVENT + SCOPE + STATUS
    a = x.merge(scores[[ID] + fields], on=ID, how="left", validate="m:1")
    # 'selected' filters only the market queue. All stock assignments were already selected.
    queue = m[m.selected] if firms is None else m
    b = queue.merge(scores[[ID] + fields], on=ID, how="left", validate="m:1")
    if a[fields].isna().any().any() or b[fields].isna().any().any():
        raise ValueError("Incomplete matched scores")
    if firms is not None:
        a["central_issuer"], a["central_peer"] = relevance(x, firms)
    stock = a[~a["copy"]]
    out = []
    matched, expanded, attributes, rel = [], [], [], []
    for role, part, scope in [("issuer", stock[stock.visible], "F"),
                              ("peer", stock[stock.peer_visible], "S"), ("market", b, "M")]:
        is_market = role == "market"
        prefix = tag + "_" + role + "_"
        cols = EVENT[:3]
        if firms is not None:
            cols = cols + ["scope_" + scope, "status_F"]
            attributes.extend([prefix + "scope_" + scope, prefix + "status_F"])
            if not is_market:
                cols.append("central_" + role)
                rel.append(prefix + "central_" + role)
        aggregate = summarize(part, grid, cols, market=is_market).add_prefix(prefix)
        out.append(aggregate)
        events = [prefix + c for c in EVENT[:3]]
        expanded.extend(events)
        if is_market and firms is not None:
            chosen = summarize(part[part.selected], grid, EVENT[:3], market=True)
            out.append(chosen.add_prefix(prefix + "selected_"))
            matched.extend([prefix + "selected_" + c for c in EVENT[:3]])
        else:
            matched.extend(events)
    frame = np.log1p(pd.concat(out, axis=1))
    return frame, matched, expanded, rel, attributes


def controls(grid, a, x, excluded, flags):
    m = a[a.market_candidate_first]
    if m[ID].duplicated().any() or set(m.loc[m.selected, ID]) != set(a.loc[a.market_candidate & a.selected, ID]):
        raise ValueError("Market queue not aligned to selected article set")
    all_counts = counts(grid, x, m)
    x = x[~x[ID].isin(excluded)].reset_index(drop=True)
    m = m[~m[ID].isin(excluded)].reset_index(drop=True)
    n = counts(grid, x, m)
    f = np.log1p(n)
    f["any_assignment"] = n.n_raw.gt(0).astype(float)
    f["visible_issuer"] = n.n_issuer.gt(0).astype(float)
    f["visible_issuer_all"] = all_counts.n_issuer.gt(0).astype(float)
    complete = np.log1p(all_counts[TIMING]).add_suffix("_all")
    f = pd.concat([f, complete, filings(grid, flags)], axis=1)
    sets = dict(
        any=["any_assignment"], raw=["n_raw"], dedup=["n_dedup"],
        visible=["visible_issuer"], visible_all=["visible_issuer_all"],
        issuer=["n_issuer"], peer=["n_peer"], market=["n_market"],
        legacy=["n_legacy_issuer", "n_legacy_peer", "n_selected_market"],
        named=["n_issuer", "n_peer", "n_selected_market"],
        roles=["n_issuer", "n_peer", "n_market"],
        timing_selected=[c.replace("n_market", "n_selected_market") for c in TIMING],
        timing=TIMING, timing_all=list(complete),
    )
    pairs = [["raw", "any"], ["dedup", "raw"], ["issuer", "visible"], ["visible_all", "visible"],
             ["named", "legacy"], ["roles", "named"], ["timing", "roles"], ["timing_selected", "named"],
             ["timing", "timing_selected"], ["timing_all", "timing"]]
    return f, sets, pairs, x, m


def build(tags):
    grid, a, x, excluded, files = load()
    f, sets, pairs, assigned, market = controls(grid, a, x, excluded, pd.read_parquet(FILINGS))
    if f.visible_issuer_all.sum() != 5443 or f.visible_issuer.sum() > 5443:
        raise ValueError("Incorrect 5C issuer coverage")
    old = legacy_w17(grid, x)
    files.append(W17)
    sets["legacy_w17"] = list(old)
    pairs.append(["legacy_w17", "timing_all"])
    frames = [grid, f, old]
    for tag in tags:
        path = LOCAL / f"{tag}_article.parquet"
        files.append(path)
        scores = pd.read_parquet(path)
        firms = None
        if tag != "w17":
            path = LOCAL / f"{tag}_firm.parquet"
            files.append(path)
            firms = pd.read_parquet(path)
        check_scores(a, x, scores, firms)
        frame, matched, expanded, rel, attributes = semantics(grid, assigned, market, scores, firms, tag)
        frames.append(frame)
        if tag != "hybrid":  # Its event head is identical to Qwen 4B.
            model = tag + "_event"
            sets[model] = sets["timing_selected"] + matched
            pairs.append([model, "timing_selected"])
            for competitor in ("w17", "words"):
                if competitor in tags and TAGS.index(competitor) < TAGS.index(tag):
                    pairs.append([model, competitor + "_event"])
        if tag != "w17":
            sets[tag] = sets["timing"] + expanded + rel + attributes
            pairs.append([tag, "timing"])
        if tag == "hybrid":
            sets["relevance"] = sets["timing"] + rel
            sets["event_all"] = sets["timing"] + expanded
            pairs.extend([["relevance", "timing"], ["event_all", "timing"], ["hybrid", "relevance"],
                          ["hybrid", "event_all"]])
            for competitor in ("words", "emb", "qwen"):
                if competitor in tags:
                    pairs.append([tag, competitor])
    for kind in ("broad", "overnight"):
        col = "filing_" + kind
        sets[col] = [col]
        for base in ("timing", "hybrid"):
            if base in sets:
                sets[base + "_" + kind] = sets[base] + [col]
                pairs.append([base + "_" + kind, base])
    pairs.append(["filing_overnight", "filing_broad"])
    columns = sorted({col for cols in sets.values() for col in cols})
    panel = pd.concat(frames, axis=1)[KEY + columns]
    if (len(panel) != 15030 or not panel.columns.is_unique or panel.duplicated(KEY).any()
            or not np.isfinite(panel[columns]).all().all() or (panel[columns] < 0).any().any()
            or any(len(col) != len(set(col)) for col in sets.values())):
        raise ValueError("Invalid stock-day features")
    for target in frozen.CHOICES:
        test = frozen.load(target)[KEY].merge(panel, on=KEY, how="left", validate="1:1")
        if test.isna().any().any():
            raise ValueError("Incomplete forecast grid for " + target)
    inventory = dict(stock_days=len(panel), dates=panel[DAY].nunique(), selected_before=x[ID].nunique(),
                     selected_after=assigned[ID].nunique(), excluded_excerpts=len(excluded),
                     assigned_rows=len(assigned), exact_copies=int(assigned["copy"].sum()),
                     visible_pairs=int((assigned.visible & ~assigned["copy"]).sum()),
                     visible_stock_days=int(f.visible_issuer.sum()), no_assignment=int(f.n_raw.eq(0).sum()),
                     market_selected=int(market.selected.sum()), market_full=len(market),
                     filing_broad=int(f.filing_broad.sum()), filing_overnight=int(f.filing_overnight.sum()))
    return panel, sets, pairs, inventory, files


def main(tags):
    if len(tags) != len(set(tags)) or not set(tags).issubset(TAGS):
        raise ValueError("Invalid or repeated extractor tag")
    panel, sets, pairs, inventory, paths = build(tags)
    common.atomic_parquet(LOCAL / "features.parquet", panel)
    common.atomic_json(LOCAL / "sets.json", sets)
    common.atomic_json(LOCAL / "pairs.json", pairs)
    info = panel.drop(columns=KEY)
    stats = info.agg(["mean", "std", "max"]).T
    stats["nonzero"] = info.gt(0).sum()
    csv(REPORT / "feature_columns.csv", stats.rename_axis("column").reset_index())
    csv(REPORT / "feature_sets.csv", [dict(model=k, size=len(v), columns=" ".join(v)) for k, v in sets.items()])
    paths += [LOCAL / f for f in ("features.parquet", "sets.json", "pairs.json")]
    paths += [REPORT / "feature_columns.csv", REPORT / "feature_sets.csv", Path("scripts/news5g_features.py")]
    common.atomic_json(REPORT / "features.json", dict(
        inventory=inventory, methods=tags, files={p.as_posix(): common.sha256_file(p) for p in paths}))
    print(inventory)
    print("Features", panel.shape[1] - len(KEY), "sets", len(sets), "pairs", len(pairs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tags", nargs="*", metavar="EXTRACTOR", help=", ".join(TAGS))
    main(cli.parse_args().tags)
