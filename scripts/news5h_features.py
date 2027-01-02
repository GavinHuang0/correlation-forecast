"""5H.1–3. Build the full pre-open exposure panel before projecting onto forecast dates."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import news5g_features as g, news5g_filters as screens, news5h_breadth as b
from scripts.forecast_transfer import common, csv

ROOT = g.REPORT.parent / "relative"
OUT = g.LOCAL.parent / "relative"
DAY, KEY, ID = g.DAY, g.KEY, g.ID
HISTORY = 63
START = HISTORY + 1
TAGS = ("direct", "emb", "qwen", "hybrid")
PRIMARY = ("direct", "hybrid")
SEED = 5803
REL = ["common", "sector_gap", "stock_gap", "market"]
LEVELS = ["issuer", "sector_count", "market"]


def prior_center(raw, days=HISTORY):
    """Group rows by position within the fixed daily universe. No current value in baseline."""
    x = np.asarray(raw, dtype=float)
    if x.ndim != 3 or not np.isfinite(x).all() or len(x) <= days:
        raise ValueError("Invalid daily exposure matrix")
    flat = pd.DataFrame(x.reshape(len(x), -1))
    prior = flat.shift().rolling(days, min_periods=days)
    excess = flat - prior.mean()
    scaled = excess / prior.std(ddof=0).clip(lower=.25)
    return tuple(a.fillna(0.).to_numpy().reshape(x.shape) for a in (excess, scaled))


def validate_grid(grid):
    n = grid[DAY].nunique()
    if (grid.isna().any().any() or not grid[KEY].equals(grid[KEY].sort_values(KEY).reset_index(drop=True))
            or grid.duplicated([DAY, "stock"]).any() or len(grid) != 30*n
            or grid[["sector","stock"]].drop_duplicates().shape[0] != 30
            or not grid.groupby([DAY,"sector"]).size().eq(6).all()):
        raise ValueError("Expected 30 stable companies, five equally sized industries per morning")
    return n


def log_counts(grid, links, market):
    """One article at most once within sector. Use maximum centrality for a shared link."""
    d = links if "weight" in links else links.assign(weight=1.)
    if d.duplicated([DAY, "stock", ID]).any() or market.duplicated([DAY, ID]).any():
        raise ValueError("Duplicate input")
    issuer = d.groupby(KEY).weight.sum().rename("issuer")
    sector = d.groupby([DAY,"sector",ID]).weight.max().groupby(level=[0,1]).sum().rename("sector_count")
    broad = market.groupby(DAY).weight.sum().rename("market")
    out = grid[KEY].join(issuer,on=KEY).join(sector,on=[DAY,"sector"]).join(broad,on=DAY)
    return np.log1p(out[LEVELS].fillna(0.).astype(float))


def components(grid, frame):
    """Compare each firm with the other five and each sector with the other four."""
    sector_day = [grid[DAY],grid.sector]
    issuer, sectors = frame.issuer, frame.sector_count
    peer_avg = (issuer.groupby(sector_day).transform("sum") - issuer)/5
    common = sectors.groupby(grid[DAY]).transform("mean")
    return frame.assign(common=common, sector_gap=(sectors-common)*1.25, stock_gap=issuer-peer_avg)


def activity(grid, counts):
    n = validate_grid(grid)
    excess, scaled = prior_center(counts[LEVELS].to_numpy().reshape(n,30,-1))
    def frame(x):
        return components(grid,pd.DataFrame(x.reshape(-1,3), columns=LEVELS))
    return pd.concat([components(grid, counts).add_prefix("level_"),frame(excess),
                      frame(scaled)[REL].add_prefix("std_")],axis=1)


def design(grid, a, x, tag, info):
    keep = x.visible & ~x["copy"] & x.article_id.isin(a.article_id)
    links = x.loc[keep, KEY+[ID]].reset_index(drop=True)
    m = a.loc[a.market_candidate_first,[DAY,ID]].reset_index(drop=True)
    if tag=="direct":
        m["weight"] = 1.
    else:
        scores, firms = info[tag]
        links = links.merge(firms,on=[ID,"stock"],how="left",validate="1:1").rename(columns={"p_central":"weight"})
        links = links.merge(scores[[ID,*g.EVENT]],on=ID,how="left",validate="m:1")
        m["weight"] = m[ID].map(scores.set_index(ID).scope_M)
    if links.isna().any().any() or m.isna().any().any():
        raise ValueError("Incomplete 5G projections")
    counts = log_counts(grid, links, m)
    features = pd.concat([activity(grid, counts), b.breadth(grid,links)],axis=1)
    stats = dict(excerpts=a[ID].nunique(),issuer_links=len(links),issuer_days=int(counts.issuer.gt(0).sum()),
                 sector_days=int(counts.sector_count.gt(0).sum()//6),market_articles=len(m),
                 market_dates=m[DAY].nunique(),shared_days=int(features.shared.gt(0).sum()),
                 isolated_days=int(features.isolated.gt(0).sum()),separate_days=int(features.separate.gt(0).sum()))
    return features, stats


def control_indices(n, seed=SEED, rotation=1):
    """Reassign full dates only within the available feature history, never using a later date."""
    order = np.arange(n*30).reshape(n,5,6)
    rng = np.random.default_rng(seed)
    prior = np.zeros(n,dtype=int)
    prior[START:] = rng.integers(HISTORY,np.arange(START,n))
    prior[:START] = 0
    return order[prior].ravel(), np.roll(order,rotation,axis=2).ravel()


def blocks(grid, values, label, primary):
    """Build lagged columns on the unbroken calendar, including half-year ends."""
    n = validate_grid(grid)
    base = list(REL)+list(b.FIELDS)
    lag = values[base].shift(30,fill_value=0.).add_prefix("lag_")
    sets = {"combined":base, "lag":list(lag), "joint":base+list(lag)}
    parts = [values,lag]
    if primary:
        sets.update(relative=REL, breadth=b.FIELDS, levels=["level_"+c for c in REL],
                    scaled=["std_"+c for c in REL], issuer=["issuer"], sector=["sector_count"],
                    common=["common"], industry=["sector_gap"], stock=["stock_gap"], market=["market"],
                    reach=b.FIELDS[:3], peer=b.FIELDS[3:], absolute=["level_"+k for k in LEVELS])
        for name in ("relative","breadth","common","industry","stock","market","reach","peer"):
            cols = sets[name]
            sets[name+"_lag"] = ["lag_"+c for c in cols]
            sets[name+"_joint"] = cols+sets[name+"_lag"]
        for control,index in zip(("past","wrong"),control_indices(n)):
            p = values[base].iloc[index].reset_index(drop=True).add_prefix(control+"_")
            parts.append(p)
            sets[control] = list(p)
        sets["lag_wrong"] = list(lag)+sets["wrong"]
        sets["lag_past"] = list(lag)+sets["past"]
    selected = sorted({c for cols in sets.values() for c in cols})
    raw = pd.concat(parts,axis=1)[selected]
    if not raw.columns.is_unique or not np.isfinite(raw.to_numpy()).all():
        raise ValueError("Nonunique or missing design")
    prefix = label+"_"
    return raw.add_prefix(prefix),{prefix+k:[prefix+c for c in cols] for k,cols in sets.items()}


def sources():
    grid,a,x,exclude,paths = g.load()
    expected = {}
    manifests = [g.REPORT/"features.json",g.REPORT/"filters/audit.json"]
    for path in manifests:
        expected.update(json.loads(path.read_bytes())["files"])
    text = pd.read_parquet(g.RAW/"articles.parquet",columns=["article_id","headline","description"])
    a = a.merge(text,on="article_id",validate="1:1",how="left")
    if a[["headline","description"]].isna().any().any():
        raise ValueError("Missing input")
    decisions = screens.near_duplicates(a[~a[ID].isin(exclude)])
    saved = g.LOCAL/"filters/duplicate_decisions.parquet"
    pd.testing.assert_frame_equal(decisions, pd.read_parquet(saved))
    paths.append(saved)
    info = {}
    for tag in TAGS[1:]:
        files=[g.LOCAL/f"{tag}_{task}.parquet" for task in ("article","firm")]
        info[tag] = tuple(pd.read_parquet(p) for p in files)
        g.check_scores(a,x,*info[tag])
        paths.extend(files)
    for path in paths:
        if common.sha256_file(path)!=expected[path.as_posix()]:
            raise ValueError("Source changed "+str(path))
    return grid,a,x,exclude,info,paths+manifests


def screen(a, excluded, minutes=0, near=True):
    d = a[~a[ID].isin(excluded) & (a.publication < a.cutoff-pd.Timedelta(minutes=minutes))]
    if near:
        decisions = screens.near_duplicates(d)
        d = d[~d[ID].isin(decisions.loc[decisions.removed,ID])]
    return d


def main():
    grid,raw,x,excluded,info,paths = sources()
    plans = [("main",0,True,excluded,TAGS),("early0845",15,True,excluded,PRIMARY),
             ("early0800",60,True,excluded,PRIMARY),("exact",0,False,excluded,PRIMARY),
             ("unfiltered",0,True,[],("direct",))]
    frames,sets,inventory = [grid],{},[]
    for name,minutes,near,omit,tags in plans:
        a = screen(raw,omit,minutes=minutes,near=near)
        for tag in tags:
            current, stats = design(grid,a,x,tag,info)
            label = tag if name=="main" else name+"_"+tag
            feature, cfg = blocks(grid,current,label,name=="main")
            if set(cfg)&set(sets): raise ValueError("Repeated model")
            frames.append(feature)
            sets.update(cfg)
            inventory.append(dict(screen=name,tag=tag,**stats))
        print(name,len(a),len(sets),flush=True)
    panel = pd.concat(frames,axis=1)
    if not panel.columns.is_unique or len(panel)!=15030:
        raise ValueError("Invalid full panel")
    common.atomic_parquet(OUT/"features.parquet",panel)
    common.atomic_json(OUT/"sets.json",sets)
    csv(ROOT/"inventory.csv",inventory)
    csv(ROOT/"feature_sets.csv",[dict(name=k,count=len(v),columns=" ".join(v)) for k,v in sets.items()])
    stats=panel.drop(columns=KEY).agg(["mean","std","min","max"]).T
    csv(ROOT/"feature_columns.csv",stats.rename_axis("column").reset_index())
    paths += [OUT/"features.parquet",OUT/"sets.json",ROOT/"inventory.csv",ROOT/"feature_sets.csv",
              ROOT/"feature_columns.csv",ROOT/"PLAN.md",Path(__file__).resolve().relative_to(Path.cwd()),
              Path("scripts/news5h_breadth.py"),Path("scripts/news5g_features.py"),Path("scripts/news5g_filters.py")]
    common.atomic_json(ROOT/"inputs.json",dict(seed=SEED,history=HISTORY,start=START,
                   files={p.as_posix():common.sha256_file(p) for p in paths}))
    print("Feature columns",len(panel.columns)-len(KEY),"sets",len(sets))


if __name__=="__main__":
    main()
