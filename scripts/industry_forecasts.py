"""Recalibrate forecasts with different degrees of industry pooling on the scorecard grid."""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import transfer_calibration as cal, regime_adaptive as adaptive
from scripts import residual_profile as profile, residual_evidence as residuals
from scripts import residual_updates as updates, residual_gap as gap, jump_models as jump
from scripts.forecast_transfer import INDEX, LABELS, ROOT, OUT, common, csv

DEST, DATA = ROOT/"industry", OUT/"industry"
TARGETS = tuple(profile.BASES)
DATE = "forecast_date"
WINDOWS = ["fold_10","fold_11","fold_12","fold_13"]
META = [*INDEX,"target","end_date",*LABELS,"extended","event","post"]
SHARES = {"pooled":0., "partial":.25, "half":.50, "separate":1.}


def raw_fits(target,df,replay):
    benchmark = cal._align(df,adaptive.stage2.benchmark(target),["anchor"]).anchor
    if replay:
        return pd.DataFrame({"pooled":benchmark})
    paths = [DATA/f"{family}/{target}.parquet" for family in ("base","ridge")]
    local = pd.read_parquet(paths[0])
    names = ["pooled","separate","separate_fixed"]
    if target.startswith("t1"):
        names.append("separate_local")
    base = cal._align(df,local,names)
    np.testing.assert_allclose(benchmark,base.pooled,atol=1e-9,rtol=0)
    for name in ("partial","half"):
        base[name] = base.pooled + SHARES[name]*(base.separate-base.pooled)
    if "separate_local" in base:
        base["partial_local"] = base.pooled + .25*(base.separate_local-base.pooled)
    alt = cal._align(df,pd.read_parquet(paths[1]),["pooled","partial","separate"])
    return base.join(alt.add_prefix("ridge_"))


def calibrate(target,df,features,forecasts,states):
    """One joint calendar/stock regression per candidate. ETF weights vary by date."""
    cols = cal._design(cal.HORIZONS[target])[1]["joint"]
    x = features[cols].to_numpy(float)
    if not (df[DATE].is_monotonic_increasing and df.groupby(DATE).size().eq(30).all()
            and df.index.equals(forecasts.index) and df.index.equals(features.index)):
        raise ValueError("Mismatched calibration sample")
    y = df.actual_fisher_z.to_numpy()[:,None] - forecasts.to_numpy()
    parts, audit = [], []
    rule = profile.BASES[target].removeprefix("extended_")
    for fold in cal.TEST:
        i,j = df.fold.lt(fold),df.fold.eq(fold)
        last = df.end_date[i].max()
        first = df.loc[j,DATE].min()
        if not last < first:
            raise ValueError("Immature labels")
        if target.endswith("loo"):
            beta,_,rank,_ = np.linalg.lstsq(x[i],y[i],rcond=None)
            if rank!=x.shape[1]:
                raise ValueError("Redundant calendar controls")
            adjustment = x[j]@beta
        else:
            # Daily cross-products over the 30 stocks with multiple forecast columns.
            train = x[i].reshape(-1,30,x.shape[1])
            test = x[j].reshape(-1,30,x.shape[1])
            w = adaptive.date_weights(states.loc[df[DATE][i].unique()],states.loc[df[DATE][j].unique()])[rule]
            xx = train.transpose(0,2,1)@train
            xy = train.transpose(0,2,1)@y[i].reshape(len(train),30,-1)
            def aggregate(a):
                return (w@a.reshape(len(train),-1)).reshape(len(test),*a.shape[1:])
            coef = np.linalg.solve(aggregate(xx),aggregate(xy))
            adjustment = (test@coef).reshape(j.sum(),-1)
        parts.append(forecasts[j]+adjustment)
        audit.append(dict(target=target,fold=fold,rule=rule,train_rows=i.sum(),test_rows=j.sum(),
                          last_train_label=last,first_forecast=first))
    return pd.concat(parts,ignore_index=True),audit


def early_adjustment(days,p):
    """Replicate the scorecard's prior-only incremental common shift through 08:30 ET."""
    resid = (p.actual_fisher_z-p.corrected).where(~p.extended).groupby(p[DATE]).mean()
    np.testing.assert_array_equal(days[DATE],resid.index)
    series = days.join(resid.rename("residual"),on=DATE,validate="1:1")
    change = pd.Series(0.,index=series.index)
    for f in WINDOWS:
        i,j = jump.split(series,f)
        tr = series[i & series.residual.notna()]
        def pred(cols):
            x,v = jump.design(tr,series[j],cols)
            return jump.ridge(x,tr.residual.to_numpy(),v,penalty=1.)[1]
        change.loc[j] = pred(jump.PRICE+jump.PRE)-pred(jump.PRICE)
    return p[DATE].map(change.set_axis(series[DATE])).where(~p.extended,0.)


def downstream(target,p,sessions,flags,days):
    """Use earlier errors of this arm throughout, with the previous study's fixed rules."""
    if target=="t1_etf":
        return p.baseline
    pos = sessions.get_indexer(p[DATE].iloc[::30])
    ends = sessions.get_indexer(p.end_date.iloc[::30])
    if (pos<0).any() or not np.all(ends-pos==cal.HORIZONS[target]-1):
        raise ValueError("Incomplete calendar")
    sector = pd.factorize(p.sector.iloc[:30])[0]
    err = (p.actual_fisher_z-p.baseline).to_numpy().reshape(-1,30)
    eligible = (~p.extended).to_numpy().reshape(-1,30)
    if target=="t1_loo":
        hier = updates.corrections(pos,ends,err,eligible,sector)[0][2].ravel()
        gap_forecast = gap.predict(p,flags,"baseline")[0].gap_past
        p["combined"] = p.baseline+hier+(gap_forecast-p.baseline)
    else:
        compact = residuals.add_compact(p)[0].compact
        reversal = updates.reversal(pos,ends,err,eligible,sector)[0][0].ravel()
        p["combined"] = p.baseline+.75*(compact-p.baseline+reversal)
    p["corrected"] = residuals.repeated(p,"combined")[0]
    if target.startswith("t2"):
        p["corrected"] += early_adjustment(days,p)
    return p.corrected


def select_share(panel,by_sector):
    """Only earlier completed half-years choose among fixed local shares."""
    result = panel.pooled.copy()
    records = []
    for fold in WINDOWS:
        past = panel.fold.lt(fold) & ~panel.extended
        test = panel.fold.eq(fold)
        if not panel.end_date[past].max() < panel[DATE][test].min():
            raise ValueError("Invalid selection period")
        for sec in (sorted(panel.sector.unique()) if by_sector else [None]):
            i,j = (past,test) if sec is None else (past & panel.sector.eq(sec), test & panel.sector.eq(sec))
            loss = panel.loc[i,list(SHARES)].sub(panel.actual_fisher_z[i],axis=0).pow(2).mean()
            if not np.isfinite(loss).all():
                raise ValueError("No prior scores")
            best = loss.idxmin()
            result.loc[j] = panel.loc[j,best]
            records.append(dict(target=panel.target.iloc[0],fold=fold,sector=sec or "all",
                                dates=panel.loc[i,DATE].nunique(),last_label=panel.end_date[i].max(),
                                first_test=panel[DATE][j].min(),arm=best,local_weight=SHARES[best]))
    return result,records


def market_days(h):
    prices = pd.read_parquet(OUT/f"jumps/market{h}.parquet")
    response = pd.read_parquet(OUT/"jumps/response.parquet",columns=[DATE,*jump.PRE])
    d = prices[prices[DATE].ge("2024-01-01")].merge(response,how="left",on=DATE,validate="1:1")
    d["fold"] = ["fold_%02d"%int(part-4039) for part in jump.half(pd.DatetimeIndex(d[DATE]))]
    if not np.isfinite(d[jump.PRICE+jump.PRE]).all().all():
        raise ValueError("Missing market inputs")
    return d


def forecasts(target,states,flags,replay=False):
    df,x = cal.features(target)
    raw = raw_fits(target,df,replay)
    levels,audit = calibrate(target,df,x,raw,states)
    p = profile.baseline(target)
    mask = df.fold.isin(cal.TEST)
    if not df.loc[mask,INDEX].reset_index(drop=True).equals(p[INDEX]):
        raise ValueError("Unexpected protected rows")
    sessions = cal.cal.sessions()
    days = market_days(cal.HORIZONS[target])
    panel = p[META].copy()
    np.testing.assert_array_equal(panel.stock.to_numpy().reshape(-1,30),
                                  np.tile(panel.stock.iloc[:30],(len(p)//30,1)))
    panel["session"] = sessions.get_indexer(panel[DATE])
    panel["jump"] = panel[DATE].map(days.set_index(DATE).change).ge(.15)
    panel["registered"] = df.loc[mask,"active"].to_numpy()
    panel["benchmark"] = p.baseline
    panel = panel.join(raw[mask].reset_index(drop=True).add_prefix("raw_"))
    working = panel[META].join(days.set_index(DATE)[["vix","vix_change","market_move","market_abs"]]
                               .rename(columns={"vix_change":"vix_jump"}),on=DATE,validate="m:1")
    for name in raw.columns:
        baseline = levels[name].where(~p.extended,p.baseline)
        if name=="pooled":
            np.testing.assert_allclose(baseline,p.baseline,atol=1e-10,rtol=0)
            baseline = p.baseline
        panel["cal_"+name] = baseline
        panel[name] = downstream(target,working.assign(baseline=baseline),sessions,flags,days)
    choices = []
    if not replay:
        for name in ("choose_global","choose_sector"):
            panel[name],details = select_share(panel,name=="choose_sector")
            choices.extend(details)
    panel = panel[panel.fold.isin(WINDOWS)].reset_index(drop=True)
    previous = pd.read_parquet(OUT/f"jumps/stocks/{target}.parquet")
    if not panel[META[:5]].equals(previous[META[:5]]) or not panel.extended.equals(previous.extended):
        raise ValueError("Changed scorecard keys")
    np.testing.assert_array_equal(panel.jump,previous.jump_event)
    incumbent = previous["reference" if target.startswith("t1") else "add_pre"]
    delta = float((panel.pooled-incumbent).abs().max())
    np.testing.assert_allclose(panel.pooled,incumbent,rtol=0,atol=1e-10)
    for name in [*raw.columns,*([] if replay else ["choose_global","choose_sector"])]:
        np.testing.assert_array_equal(panel.loc[panel.extended,name],incumbent[panel.extended])
    if panel.isna().any().any() or not np.isfinite(panel.select_dtypes(include="number")).all().all():
        raise ValueError("Incomplete results")
    print(target,len(panel),"replay error",delta,"protected",panel.extended.sum(),flush=True)
    return panel, audit, choices, delta


def gap_flags():
    path = DATA/"gap_flags.parquet"
    if not path.exists():
        inputs,audit = gap.b.inputs()
        expected = common.load_json(gap.b.RESULTS/"audit.json")
        if any(expected[k]!=v for k,v in audit.items()):
            raise ValueError("Changed pre-open data")
        common.atomic_parquet(path,gap.flags(gap.b.signals(inputs)))
        common.atomic_json(DEST/"gap.json",{"sha256":common.sha256_file(path)})
    if common.sha256_file(path)!=common.load_json(DEST/"gap.json")["sha256"]:
        raise ValueError("Gap input changed")
    return pd.read_parquet(path)


def run(replay=False):
    states = adaptive.market()
    flags = gap_flags()
    fits,choices,deltas = [],[],{}
    files = [DATA/"gap_flags.parquet",OUT/"jumps/response.parquet",
             OUT/"jumps/market1.parquet",OUT/"jumps/market5.parquet"]
    for t in TARGETS:
        panel,audit,decisions,deltas[t] = forecasts(t,states,flags,replay)
        fits.extend(audit)
        choices.extend(decisions)
        if not replay:
            out = DATA/f"{t}.parquet"
            common.atomic_parquet(out,panel)
            files.extend([out,DATA/f"base/{t}.parquet",DATA/f"ridge/{t}.parquet",
                          OUT/f"protected/{t}.parquet",OUT/f"jumps/stocks/{t}.parquet"])
    if not replay:
        csv(DEST/"choices.csv",choices)
        csv(DEST/"calibration.csv",fits)
        common.atomic_json(DEST/"replay.json",dict(max_error=deltas,
                          sha256={p.as_posix():common.sha256_file(p) for p in files}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    with threadpool_limits(limits=1):
        run(parser.parse_args().replay)
