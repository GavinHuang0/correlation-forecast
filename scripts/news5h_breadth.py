"""5H.2. Morning breadth from deduplicated, explicitly visible article–company links."""
import numpy as np
import pandas as pd

DAY = "forecast_date"
ID = "extract_id"
KEY = [DAY, "sector", "stock"]
EVENT = ["event_O", "event_P", "event_M"]
FIELDS = ["firms", "sectors", "across", "peers", "isolated", "shared", "separate"]


def _inputs(grid, links):
    if grid.empty or grid[KEY].isna().any().any() or grid.duplicated([DAY, "stock"]).any():
        raise ValueError("One grid row per stock and day required")
    if grid.groupby([DAY, "sector"]).size().lt(2).any():
        raise ValueError("A peer must be present")
    if (links[KEY + [ID]].isna().any().any() or links.duplicated([DAY, "stock", ID]).any()
            or not pd.MultiIndex.from_frame(links[KEY]).isin(pd.MultiIndex.from_frame(grid[KEY])).all()):
        raise ValueError("Duplicate or unmatched article-company links")
    d = links[KEY + [ID]].copy().reset_index(drop=True)
    d["weight"] = links["weight"].to_numpy(float) if "weight" in links else 1.
    if not d.weight.between(0., 1.).all():
        raise ValueError("Invalid involvement scores")
    if set(EVENT + ["event_X"]).intersection(links.columns):
        if not set(EVENT).issubset(links.columns):
            raise ValueError("Incomplete event vector")
        cols = EVENT + (["event_X"] if "event_X" in links else [])
        p = links[cols].to_numpy(float)
        if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
                or (p.sum(1) > 1 + 1e-7).any()
                or ("event_X" in cols and not np.allclose(p.sum(1), 1., atol=1e-7, rtol=0))):
            raise ValueError("Invalid event probabilities")
        d[EVENT] = p[:, :3]
        if d.groupby([DAY, ID])[EVENT].nunique().gt(1).any().any():
            raise ValueError("Event vectors must agree within an excerpt")
    return d


def _peer_pairs(d):
    """Maximum evidence per distinct peer from co-mentions or separate stories."""
    cols = KEY + [ID, "weight"] + (EVENT if "event_O" in d else [])
    pairs = d[cols].merge(d[cols], on=[DAY, "sector"], suffixes=("", "_peer"))
    pairs = pairs[pairs.stock != pairs.stock_peer].copy()
    shared = pairs[ID] == pairs.extract_id_peer
    # Different IDs alone would let two articles naming both firms also qualify
    # as separate stories. Require each of the two to omit the other name.
    mentions = pd.MultiIndex.from_frame(d[[DAY, ID, "stock"]])
    other_in_first = pd.MultiIndex.from_frame(pairs[[DAY, ID, "stock_peer"]]).isin(mentions)
    target_in_second = pd.MultiIndex.from_frame(pairs[[DAY, "extract_id_peer", "stock"]]).isin(mentions)
    separate = ~shared & ~other_in_first & ~target_in_second
    joint = pairs.weight * pairs.weight_peer
    pairs["shared"] = joint.where(shared, 0.)
    if "event_O" in d:
        # Similarity of two event distributions. Unknown/other gives no credit.
        joint *= sum(pairs[c] * pairs[c + "_peer"] for c in EVENT)
    pairs["separate"] = joint.where(separate, 0.)
    best = pairs.groupby(KEY + ["stock_peer"])[["shared", "separate"]].max()
    return best.groupby(level=KEY).sum()


def _cross_industry(d):
    """Count an industry at most once if a story names a second industry."""
    sectors = d.groupby([DAY, ID, "sector"], as_index=False).weight.max()
    pairs = sectors.merge(sectors, on=[DAY, ID], suffixes=("", "_other"))
    pairs = pairs[pairs.sector != pairs.sector_other].copy()
    pairs["across"] = pairs.weight * pairs.weight_other
    return pairs.groupby([DAY, "sector"]).across.max().groupby(level=DAY).sum()


def breadth(grid, links):
    """Return seven fractions or bounded scores in grid order.

    The caller has applied its cutoff, text deduplication and exclusions. Only
    links from the focal morning contribute, including the peer denominators.
    Each company-day-excerpt occurs once. Optional weight is central involvement.
    """
    d = _inputs(grid, links)
    if d.empty:
        return pd.DataFrame(0., index=grid.index, columns=FIELDS)
    single = d.groupby([DAY, ID]).stock.transform("size").eq(1)
    d["isolated"] = d.weight.where(single, 0.)
    coverage = d.groupby(KEY)[["weight", "isolated"]].max()
    x = grid[KEY].copy().join(coverage, on=KEY).join(_peer_pairs(d), on=KEY).fillna(0.)
    day = x.groupby(DAY)
    industry = x.groupby([DAY, "sector"])
    n_peer = industry.stock.transform("size") - 1
    n_sector = day.sector.transform("nunique")
    x["firms"] = day.weight.transform("mean")
    by_sector = industry.weight.max().groupby(level=DAY).mean()
    x["sectors"] = x[DAY].map(by_sector)
    x["across"] = x[DAY].map(_cross_industry(d)).fillna(0.) / n_sector
    x["peers"] = (industry.weight.transform("sum") - x.weight) / n_peer
    x[["shared", "separate"]] = x[["shared", "separate"]].div(n_peer, axis=0)
    out = x[FIELDS].astype(float)
    if not out.index.equals(grid.index) or not ((out >= -1e-7) & (out <= 1 + 1e-7)).all().all():
        raise ValueError("Unexpected grid order or invalid breadth")
    return out.clip(0., 1.)
