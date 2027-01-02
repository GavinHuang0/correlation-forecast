"""Half-year, prior-only residual corrections. All returned predictions are Fisher z."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import residual_profile as r
from scripts.forecast_transfer import INDEX, common, csv

LEVEL = ["offset_market", "offset_sector", "offset_stock"]
SLOPE = ["slope_pooled", "slope_within", "slope_split", "slope_pair", "slope_levels"]
RISK = ["risk_market", "risk_local", "risk_joint", "risk_interact", "risk_stale", "risk_shock"]
NAMES = LEVEL + SLOPE + RISK


def offset_estimates(p, train):
    """One prior half of pseudo-observations per level. Estimate deviations sequentially."""
    fit = p.loc[train, ["actual_fisher_z","baseline","sector","stock"]].copy()
    fit["resid"] = fit.actual_fisher_z - fit.baseline
    if fit.empty or not np.isfinite(fit.resid).all():
        raise ValueError("No valid training sample")
    market = np.full(len(p),fit.resid.sum()/(len(fit)+126*30))
    def shrink(col, prior):
        count = fit.groupby(col).size()
        pred = fit.groupby(col).resid.sum()/(count+prior)
        return p[col].map(pred).fillna(0.).to_numpy()
    fit["resid"] -= fit.resid.mean()
    sector = market + shrink("sector",126*6)
    fit["resid"] -= fit.groupby("sector").resid.transform("mean")
    stock = sector + shrink("stock",126)
    return dict(zip(LEVEL, [market,sector,stock]))


def within(p, train, col):
    """Change relative to past values for the same name. No current-fold labels."""
    means = p.loc[train].groupby("stock")[col].mean()
    levels = p.stock.map(means)
    if levels.isna().any():
        raise ValueError("Missing stock history")
    return p[col] - levels


def regressors(p, train):
    x = pd.DataFrame(index=p.index)
    x["forecast"] = p.baseline
    x["deviation"] = within(p,train,"baseline")
    x["cross_market"] = x.deviation.groupby(p.forecast_date).transform("mean")
    group = x.deviation.groupby([p.forecast_date, p.sector]).transform("mean")
    x["cross_sector"] = group - x.cross_market
    x["cross_firm"] = x.deviation - group
    x["pair_gap"] = within(p,train,"other")-x.deviation
    x[r.RISK] = p[r.RISK]
    stale = ["stale_"+s for s in r.RISK]
    x[stale] = p[stale]
    for risk in ["vix","relative","common"]:
        x["interaction_"+risk] = x.deviation * (x[risk]-x.loc[train,risk].mean())
    x["fall"] = p.market_move.le(-.01).astype(float)
    x["vol_jump"] = p.vix_jump.ge(2).astype(float)
    x["vol_fall"] = p.vix_jump.le(-2).astype(float)
    split = ["cross_market","cross_sector","cross_firm"]
    cols = dict(slope_pooled=["forecast"], slope_within=["deviation"], slope_split=split,
                slope_pair=split+["pair_gap"], slope_levels=split,
                risk_market=r.MARKET, risk_local=r.LOCAL, risk_joint=r.RISK,
                risk_interact=r.RISK + ["deviation","interaction_vix","interaction_relative","interaction_common"],
                risk_stale=stale, risk_shock=["fall","vol_jump","vol_fall"])
    return x, cols


def ridge_correction(x, y, train, test):
    """Train-only scaling. Penalize coefficients by one training set, no intercept."""
    location = x.loc[train].mean()
    scale = x.loc[train].std(ddof=0).replace(0.,1.)
    z = ((x-location)/scale).clip(-4.,4.).to_numpy(copy=True)
    fit = z[train]
    # Center again after clipping, so each model estimates only a slope correction.
    z -= fit.mean(axis=0)
    fit = z[train]
    beta = np.linalg.solve(fit.T@fit + len(fit)*np.eye(x.shape[1]), fit.T@y[train])
    return z[test]@beta, beta


def correct(p, folds=r.FOLDS):
    y = (p.actual_fisher_z-p.baseline).to_numpy()
    out = p[[*INDEX,"baseline"]].copy()
    out[NAMES] = np.tile(p.baseline.to_numpy()[:,None], (1,len(NAMES)))
    coef = []
    for f in folds[1:]:
        train = (p.fold.lt(f) & ~p.extended).to_numpy()
        test = (p.fold.eq(f) & ~p.extended).to_numpy()
        start = p.forecast_date[p.fold.eq(f)].min()
        end = p.end_date[train].max()
        if not train.any() or not test.any() or not end < start:
            raise ValueError("Incomplete or immature history")
        offsets = offset_estimates(p,train)
        for name, d in offsets.items():
            out.loc[test,name] += d[test]
        features, cols = regressors(p,train)
        for name, fields in cols.items():
            increment, beta = ridge_correction(features[fields],y,train,test)
            if name == "slope_levels":
                increment += offsets["offset_stock"][test]
            out.loc[test,name] += increment
            for term, b in zip(fields,beta):
                coef.append(dict(target=p.target.iat[0], fold=f, model=name, term=term, coefficient=b,
                                 train=train.sum(), adjusted=test.sum(), latest=end, first=start))
    if not np.isfinite(out[NAMES]).all().all():
        raise ValueError("Nonfinite prediction")
    locked = p.extended | p.fold.eq(folds[0])
    if not out.loc[locked,NAMES].eq(p.loc[locked,"baseline"],axis=0).all().all():
        raise ValueError("Unexpected change to the earnings or warm-up forecasts")
    return out, coef


def main():
    r.sources()
    ctx = r.context()
    rows = []
    for target in r.TARGETS:
        p = r.prepare(target,ctx)
        out, coefs = correct(p)
        rows.extend(coefs)
        common.atomic_parquet(r.OUTPUT/"levels"/f"{target}.parquet",out)
        later = p.fold.ne(r.FOLDS[0])
        loss = out.loc[later,["baseline",*NAMES]].sub(p.actual_fisher_z[later],axis=0).pow(2).mean()
        print(target, (100*(1-loss/loss.baseline)).round(3).to_dict(),flush=True)
    csv(r.RESULTS/"coefficients.csv",rows)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
