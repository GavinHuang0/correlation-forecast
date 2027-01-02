"""5C. Replay stock assignments and construct an independent market review queue.

No news labels or price outcomes are used in routing. The paired-day and scheduled
release diagnostics are joined only after the proposed local tables are written.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts import (build_v2_semantic_corpus as corpus, news5_coverage as cov,
                     news5_events as events, selection_benchmark as frozen)
from scripts.forecast_news_audit import ARTICLES, SELECTED, SOURCE
from scripts.forecast_transfer import csv, common

REPORT = cov.ROOT.parent / "routing"
LOCAL = cov.LOCAL.parent / "routing"
DAY = cov.DAY
KEY = cov.KEY
ID = "article_id"
TEXT = "text_sha256"
CHANNELS = ["target", "peer", "industry", "market", "unresolved"]
PAIR = events.DEST / "pairs.csv"
RELEASES = events.DEST / "release_articles.csv"
TRACE = events.DEST / "trace.csv"
REFERENCE = cov.LOCAL / "availability.parquet"


def load_archive():
    """The 5A normalized table is hashed, time-ordered and unique by provider ID."""
    articles, calendar, closes = events.news.load()
    first = calendar.get_loc(events.BEGIN)
    dates = calendar[first:]
    table = events.news.assign(articles, calendar, closes, first).rename(
        columns={events.ID: ID, "title": "headline"})
    if not dates.max() == events.END or len(dates) != 501:
        raise ValueError("Different calendar")
    if not np.array_equal(cov.dates_for(table.publication, calendar), table[DAY]):
        raise ValueError("Cutoff mismatch")
    # Apply the same word-boundary excerpt policy as the old semantic corpus.
    full = table.description
    table["description"] = full.map(lambda t: corpus.bounded_description(t)[0])
    table["clipped"] = table.description.ne(full)
    table["model_text"] = [corpus.shared_model_text(h, t)
                           for h,t in zip(table.headline, table.description)]
    table[TEXT] = table.model_text.map(corpus.sha256_text)
    table["broad"] = events.broad(table.headline)
    table["broad_text"] = events.broad(table.model_text)
    table["updated"] = table.headline.str.contains(r"\bupdated\b", case=False)
    table["spy_only"] = table.query_tickers.eq("SPY")
    table["weight"] = np.exp2(-table.age / 12)
    return table, dates


def load_legacy(table):
    """Reconcile the original selection before changing how evidence is counted."""
    selected = pd.read_parquet(SELECTED, columns=["assignment_id", ID, DAY, TEXT,
                                                  "target_ticker", "sector", "role", "aggregation_weight"])
    selected[DAY] = pd.to_datetime(selected[DAY])
    selected = selected[selected[DAY].between(events.BEGIN, events.END)].rename(columns={"target_ticker":"stock"})
    source = pq.read_table(SOURCE, columns=[
        "assignment_id", "candidate_roles.direct", "roles.direct",
        "candidate_roles.sector_common", "candidate_roles.macro_common", "roles.sector_common",
        "roles.macro_common", "provider_tickers", "source_query_scope_complete",
        "candidate_assignment_complete", "point_in_time_version_safe", "entity_map_effective_dated"])
    info = source.rename_columns(["assignment_id", "direct", "visible", "sector_raw", "macro_raw",
                                  "sector_seen", "macro_seen", "tags", "complete_query", "complete_role",
                                  "version_safe", "dated_aliases"]).to_pandas()
    rows = selected.merge(info, on="assignment_id", how="left", validate="1:1")
    if (rows.isna().any().any() or not rows.complete_query.all() or not rows.complete_role.all()
            or rows.version_safe.any() or rows.dated_aliases.any()):
        raise ValueError("Reassess coverage and version assumptions")
    rows = rows.merge(table[[ID, DAY, TEXT, "weight", "clipped", "publication"]],
                      on=[ID, DAY, TEXT], how="left", validate="m:1")
    if not np.allclose(rows.weight, rows.pop("aggregation_weight"), atol=1e-12, rtol=0):
        raise ValueError("Legacy time, excerpt or weight mismatch")
    rows["tagged"] = [symbol in tags for symbol, tags in zip(rows.stock, rows.pop("tags"))]
    rows["clipped_only"] = rows.direct & ~rows.visible & rows.clipped
    # Differentiate tag only from mention outside the excerpt, including tagged clipped mentions.
    if rows.clipped_only.any():
        targets = cov.d2.load_targets(cov.TARGETS)
        aliases = cov.d2.build_aliases(targets, cov.d2.load_static_rules(cov.RULES, targets))
        fields = [events.ID, "title", "description"]
        full = pd.read_csv(cov.NORMAL, usecols=fields, keep_default_na=False).set_index(events.ID)
        part = rows.loc[rows.clipped_only]
        rows.loc[part.index, "clipped_only"] = [
            cov.has_name(corpus.shared_model_text(full.at[i,"title"], full.at[i,"description"]), stock, aliases)
            for i, stock in zip(part[ID], part.stock)]
    rows["tag_only"] = rows.tagged & ~rows.visible & ~rows.clipped_only
    if not rows.direct.equals(rows.visible | rows.clipped_only | rows.tag_only):
        raise ValueError("Unexplained direct evidence")
    legacy = pd.read_parquet(ARTICLES, columns=[events.ID, DAY, "model_text_sha256"])
    legacy[DAY] = pd.to_datetime(legacy[DAY])
    legacy = legacy[legacy[DAY].between(events.BEGIN, events.END)].rename(
        columns={events.ID: ID, "model_text_sha256": TEXT})
    if len(legacy.merge(table, on=[ID, DAY, TEXT], validate="1:1")) != len(legacy):
        raise ValueError("Legacy input discrepancy")
    table["routed"] = table[ID].isin(legacy[ID])
    if (~table.routed & ~table.spy_only).any():
        raise ValueError("Unexpected non-SPY loss")
    return rows


def route_assignments(rows):
    """Retain overlapping, named roles without multiplying recency mass.

    Rows within one article and sector cover the whole peer basket. Peer names
    are bounded-text matches on other firms only. No sector average replaces
    an issuer observation. Tag and out-of-view hits do not imply a visible hit.
    """
    x = rows.sort_values(["publication", ID, "sector", "stock"]).reset_index(drop=True).copy()
    group = x.groupby([DAY, ID, "sector"], sort=False)
    if (x.duplicated([ID,"stock"]).any() or not group.stock.size().eq(6).all()
            or not x.role.eq("C").equals(x.sector_raw | x.macro_raw)
            or not x.role.eq("I").equals(x.direct & ~x.role.eq("C"))):
        raise ValueError("Unexpected selection unit")
    for field, suffix in [("visible","seen"), ("direct","raw")]:
        x["peers_" + suffix] = group[field].transform("sum") - x[field].astype(int)
    x["peer_visible"] = x.peers_seen.gt(0)
    x["peer_tag_or_clipped"] = x.peers_raw.gt(x.peers_seen)
    x["common_named"] = x.visible & x.role.eq("C")
    x["old_named"] = x.visible & x.role.eq("I")
    x["old_peer"] = x.peer_visible & x.role.eq("P")
    # A repeated bounded excerpt has one budget per stock and session. Preserve
    # every provider ID in the ledger, use only the earliest version's weight.
    x["copy"] = x.duplicated(KEY+[TEXT])
    x["budget"] = x.weight.where(~x["copy"], 0.)
    seen = x[["visible", "peer_visible", "sector_seen", "macro_seen"]].copy()
    seen["unresolved"] = ~seen.any(axis=1)
    split = seen.div(seen.sum(axis=1), axis=0).mul(x.budget, axis=0)
    split.columns = ["w_"+s for s in CHANNELS]
    np.testing.assert_allclose(split.sum(axis=1), x.budget, atol=1e-12, rtol=0)
    x["unresolved"] = seen.unresolved
    return pd.concat([x, split], axis=1)


def market_queue(table, x):
    """Produce a single article ledger. All unions are idempotent on provider ID."""
    a = table.sort_values(["publication", ID]).reset_index(drop=True).copy()
    expected = (a[DAY]+pd.Timedelta(hours=9)).dt.tz_localize(cov.ZONE).dt.tz_convert("UTC")
    hours = (a.cutoff - a.publication).dt.total_seconds()/3600.
    if (a[ID].duplicated().any() or not a.cutoff.eq(expected).all()
            or not hours.gt(0).all() or not np.allclose(hours, a.age, rtol=0., atol=1e-12)):
        raise ValueError("Duplicate or late input")
    a["selected"] = a[ID].isin(x[ID])
    a["macro_raw"] = a[ID].isin(x.loc[x.macro_raw, ID])
    a["macro_seen"] = a[ID].isin(x.loc[x.macro_seen, ID])
    a["restored"] = ~a.selected & a.spy_only
    a["primary"] = a.selected | a.spy_only
    a["wide"] = a.primary | a.broad
    a["market_candidate"] = a.primary & (a.spy_only | a.broad | a.macro_raw)
    a["wide_candidate"] = a.market_candidate | a.broad
    for col in ["primary", "wide", "market_candidate", "wide_candidate"]:
        eligible = a.loc[a[col]]
        keep = ~eligible.duplicated([DAY,TEXT])
        a[col+"_first"] = a.index.isin(eligible.index[keep])
    a["candidate_weight"] = a.weight.where(a.market_candidate_first, 0.)
    a["extract_id"] = a.loc[a.primary].groupby([DAY,TEXT])[ID].transform("first")
    if (set(a.loc[a.primary_first,ID]) != set(a.loc[a.primary,"extract_id"])
            or not set(x[ID]).issubset(set(a[ID]))):
        raise ValueError("Unmapped extraction input")
    # Confirmed event status is intentionally absent. A SPY query is a retrieval
    # hint and no occurrence of this variable contributes to issuer weights.
    return a


def stock_panel(x, grid):
    flags = ["visible", "common_named", "old_named", "peer_visible", "old_peer",
             "sector_seen", "macro_seen", "unresolved", "direct", "clipped_only",
             "tag_only", "peer_tag_or_clipped", "copy"]
    unique = x[~x["copy"]]
    old = x.groupby(KEY).agg(selected=(ID,"size"), visible_control=("visible","sum"),
                              old_control=("old_named","sum"), direct_control=("direct","sum"))
    sums = unique.groupby(KEY)[flags+["budget"]+["w_"+s for s in CHANNELS]].sum()
    sums["copy"] = x.groupby(KEY)["copy"].sum()
    sums["dual"] = (unique.visible & unique.peer_visible).groupby([unique[f] for f in KEY]).sum()
    p = grid[KEY].merge(old.join(sums).reset_index(), on=KEY, how="left", validate="1:1").fillna(0)
    if len(p) != len(old) + int(p.selected.eq(0).sum()):
        raise ValueError("Assignment outside grid")
    p["target_minus_peer"] = p.w_target - p.w_peer
    p["target_relative"] = p.w_target - p.groupby(KEY[:2]).w_target.transform("mean")
    np.testing.assert_allclose(p[["w_"+s for s in CHANNELS]].sum(axis=1), p.budget, atol=1e-12, rtol=0)
    return p


def market_panel(a, dates):
    p = pd.DataFrame(index=pd.DatetimeIndex(dates, name=DAY))
    flags = {"raw": a.broad, "legacy": a.selected & a.broad,
             "primary": a.primary_first & a.broad, "wide": a.wide_first & a.broad,
             "restored": a.restored, "restored_broad": a.restored & a.broad,
             "buffer": a.primary_first & a.broad & a.age.gt(.25),
             "legacy_buffer": a.selected & a.broad & a.age.gt(.25),
             "primary_afterclose": a.primary_first & a.broad & a.afterclose,
             "legacy_afterclose": a.selected & a.broad & a.afterclose,
             "market_candidates": a.market_candidate_first,
             "broad_text": a.market_candidate_first & a.broad_text,
             "queued": a.primary_first}
    for name, mask in flags.items():
        p[name] = mask.groupby(a[DAY]).sum().reindex(p.index, fill_value=0).astype(int)
    p["candidate_weight"] = a.candidate_weight.groupby(a[DAY]).sum().reindex(p.index,fill_value=0.)
    return p.reset_index()


def coverage(p):
    day = p.drop_duplicates(DAY)
    spread = p.groupby(KEY[:2]).w_target
    denom = len(p)
    return dict(stock_days=denom, dates=len(day), no_assignment=p.selected.eq(0).sum(),
                no_text_roles=p.selected.eq(p.unresolved+p["copy"]).sum(),
                old_named=p.old_control.gt(0).sum(), any_visible=p.visible_control.gt(0).sum(),
                named=p.visible.gt(0).sum(), newly_attributed=(p.visible.gt(0)&p.old_control.eq(0)).sum(),
                lost=(p.visible.eq(0)&p.old_control.gt(0)).sum(),
                old_share=p.old_control.gt(0).mean(), named_share=p.visible.gt(0).mean(),
                tag_without_name=(p.tag_only.gt(0)&p.visible.eq(0)).sum(),
                clipped_without_name=(p.clipped_only.gt(0)&p.visible.eq(0)).sum(),
                peer=p.peer_visible.gt(0).sum(), peer_old=p.old_peer.gt(0).sum(),
                both_on_one_article=p.dual.gt(0).sum(), no_direct=p.visible.eq(0).sum(),
                groups_with_spread=(spread.max()-spread.min()).gt(1e-12).sum(),
                groups=spread.ngroups,
                old_broad=day.legacy.gt(0).sum(), primary_broad=day.primary.gt(0).sum(),
                wide_broad=day.wide.gt(0).sum(), restored_market_days=day.restored.gt(0).sum())


def check_control(p):
    reference = pd.read_parquet(REFERENCE, columns=KEY+["selected","visible","visible_I","direct"])
    joined = p.merge(reference, on=KEY, validate="1:1", suffixes=("", "_ref"))
    if len(joined) != len(p):
        raise ValueError("Missing 5A stock-days")
    for field, prior in [("selected","selected_ref"), ("visible_control","visible_ref"),
                         ("old_control","visible_I"), ("direct_control","direct_ref")]:
        if not joined[field].eq(joined[prior]).all():
            raise ValueError("Failed 5A replay for "+field)
    if not p.visible.gt(0).equals(p.visible_control.gt(0)):
        raise ValueError("Deduplication changed visibility")


def compare(p, m):
    data = p.merge(m, on=DAY, how="left", validate="m:1")
    counts, parts = [], []
    for target in frozen.CHOICES:
        ref = frozen.load(target)
        q = ref[KEY+["protected"]].merge(data, on=KEY, how="left", validate="1:1")
        if q.isna().any().any():
            raise ValueError("Missing forecast rows")
        for group,b in [("all",q), ("protected",q[q.protected]), ("ordinary",q[~q.protected])]:
            counts.append(dict(forecast=target, group=group, **coverage(b)))
        if target.endswith("etf"):
            for col in ("sector","stock"):
                for name,b in q.groupby(col):
                    parts.append(dict(horizon=target[:2], group=col, part=name, **coverage(b)))
    return pd.DataFrame(counts), pd.DataFrame(parts)


def diagnostics(m, a):
    # Outcomes determine only the rows compared here. Never let them enter route construction.
    pairs = pd.read_csv(PAIR, parse_dates=["event","control"])
    indexed = m.set_index(DAY)
    matches = []
    for (label,h), r in pairs.groupby(["group","horizon"]):
        for field in ["legacy","primary","wide","legacy_buffer","buffer",
                      "legacy_afterclose","primary_afterclose","restored_broad"]:
            u = indexed.loc[r.event,field].to_numpy()
            v = indexed.loc[r.control,field].to_numpy()
            matches.append(dict(group=label,horizon=h,rule=field,n=len(u),
                                event=(u>0).sum(),control=(v>0).sum(),
                                event_only=((u>0)&(v==0)).sum(),control_only=((v>0)&(u==0)).sum(),
                                event_mean=u.mean(),control_mean=v.mean()))
    paired = pd.DataFrame(matches)
    anchor = pd.read_csv(events.DEST/"matched.csv")
    old = anchor[anchor.metric.eq("selected")]
    validate = paired[paired.rule.eq("legacy")].merge(old, on=["group","horizon"], validate="1:1")
    if len(validate)!=len(old) or not (validate.event.eq(validate.event_dates)
                                       & validate.control.eq(validate.control_dates)).all():
        raise ValueError("Failed matched-day replay")
    trace = pd.read_csv(TRACE, parse_dates=[DAY]).rename(columns={events.ID:ID})
    kept = [ID,DAY,"selected","broad","broad_text","restored","primary","wide",
            "market_candidate","macro_raw","macro_seen","updated"]
    example = trace[[ID,DAY,"published_et"]].merge(a[kept],on=[ID,DAY],how="left",validate="1:1")
    if example.isna().any().any():
        raise ValueError("Changed spot checks")
    labels = pd.read_csv(RELEASES,parse_dates=[DAY])
    labels = labels.loc[labels.kind.ne("fed"),[ID,DAY,"status","minutes_to_cutoff"]]
    relevant = labels.merge(a[kept],on=[ID,DAY],how="left",validate="1:1")
    if relevant.isna().any().any():
        raise ValueError("Unknown release IDs")
    hits = relevant[~relevant.status.isin(["preview_only","unrelated"])]
    release_report = []
    for field in ["selected","primary","wide","market_candidate"]:
        subset = hits[hits[field]]
        ok = subset[~subset.status.isin(["stale_preview","opposite_market"])]
        release_report.append(dict(pool=field, reaction_dates=subset[DAY].nunique(),
                                   no_observed_conflict=ok[DAY].nunique(),
                                   strict=ok.loc[~ok.updated, DAY].nunique(),
                                   before_0845=subset.loc[subset.minutes_to_cutoff.gt(15),DAY].nunique()))
    return paired, example, pd.DataFrame(release_report)


def inventory(a):
    out = []
    for name, z in [("all",a), ("spy_only",a[a.spy_only]), ("restored",a[a.restored])]:
        for field in ["raw","routed","selected","primary","wide","market_candidate","wide_candidate"]:
            v = z if field=="raw" else z[z[field]]
            active = v.drop_duplicates([DAY, TEXT])
            out.append(dict(source=name,stage=field,ids=len(v),text_days=len(active),dates=v[DAY].nunique(),
                            broad_ids=v.broad.sum(),broad_dates=v.loc[v.broad, DAY].nunique(),
                            broad_text_ids=v.broad_text.sum(),updated=v.updated.sum(),
                            max_daily=v.groupby(DAY).size().max() if len(v) else 0))
    return pd.DataFrame(out)


def build():
    a, dates = load_archive()
    x = route_assignments(load_legacy(a))
    a = market_queue(a, x)
    p = stock_panel(x, frozen.load("t1_etf"))
    m = market_panel(a, dates)
    check_control(p)
    # Join frozen scores only via grid keys. Preserve no-news rows explicitly.
    if x.duplicated(KEY+[ID]).any() or len(p)!=len(dates)*30 or len(m)!=len(dates):
        raise ValueError("Broken routing scope")
    if set(a.loc[a.restored,ID]) & set(x[ID]):
        raise ValueError("SPY leak into stock assignments")
    return a, x, p, m


def main():
    inputs = [cov.NORMAL, cov.CAL, cov.RULES, cov.TARGETS, events.news.MANIFEST,
              ARTICLES, SELECTED, SOURCE, REFERENCE, frozen.MANIFEST,
              PAIR, TRACE, RELEASES, events.DEST/"matched.csv",
              *(frozen.DATA/(target+".csv") for target in frozen.CHOICES)]
    # Pin the exact source files agreed in the two 5A audits.
    prior = {}
    for path in [cov.ROOT/"audit.json", events.DEST/"audit.json"]:
        prior.update(json.loads(path.read_bytes())["files"])
        inputs.append(path)
    for path in inputs:
        if path.as_posix() in prior and common.sha256_file(path)!=prior[path.as_posix()]:
            raise ValueError("5A input changed "+str(path))
    a, x, p, m = build()
    local = []
    for name,d in [("articles",a),("assignments",x),("daily",p),("market",m)]:
        path = LOCAL/(name+".parquet")
        common.atomic_parquet(path,d)
        if not pd.read_parquet(path).equals(d):
            raise ValueError("Failed round trip "+name)
        local.append(path)
    coverage_table, groups = compare(p, m)
    paired, examples, release = diagnostics(m, a)
    routes = inventory(a)
    changed = m[m.legacy.eq(0) & m.wide.gt(0)].copy()
    matched = pd.read_csv(PAIR,parse_dates=["event"])
    for h in (1,5):
        mask = matched.horizon.eq(h) & matched.group.eq("jump")
        changed["jump_"+str(h)] = changed[DAY].isin(matched.loc[mask,"event"]).astype("boolean")
    changed["in_five_panel"] = changed[DAY].isin(frozen.load("t2_etf")[DAY])
    changed.loc[~changed.in_five_panel,"jump_5"] = pd.NA
    fields = ["visible","common_named","peer_visible","tag_only","clipped_only",
              "sector_seen","macro_seen","unresolved","copy","budget"]+["w_"+s for s in CHANNELS]
    roles = x.groupby("role")[fields].sum().assign(assignments=x.groupby("role").size()).reset_index()
    paths = []
    for name,d in [("coverage",coverage_table),("groups",groups),("paired",paired),
                   ("trace",examples),("releases",release),("routes",routes),("roles",roles),
                   ("recovered",changed)]:
        path = REPORT/(name+".csv")
        csv(path,d)
        paths.append(path)
    common.atomic_json(REPORT/"audit.json",dict(
        files={f.as_posix():common.sha256_file(f) for f in [*inputs,*local,*paths,Path("scripts/news5_route.py")]},
        forecast_rows=int(coverage_table.query("group=='all'").stock_days.sum()),
        assignments=len(x), distinct_issuer_inputs=int((~x["copy"]).sum()), source_ids=len(a),
        queue_ids=int(a.primary.sum()), queue_excerpts=int(a.primary_first.sum()),
        restored_ids=int(a.restored.sum()), assignments_from_restored=0,
        strict_publication_cutoff=True, receipt_verified=False, version_verified=False,
        target_budget_error=float((p[["w_"+s for s in CHANNELS]].sum(axis=1)-p.budget).abs().max())))
    print(coverage_table.query("group=='all'").to_string(index=False))
    print(paired.query("group=='jump'").to_string(index=False))
    print(release.to_string(index=False))


if __name__=="__main__":
    main()
