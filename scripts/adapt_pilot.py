"""Experiment 1F. Test older research blocks with fixed intraday targets and a lag-only model."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.adapt_pilot_fetch import DATA, DEST, GROUPS, NAMES, ET
from scripts.correlation_training import build_targets as targets
from scripts.learning_source import SIP

ARCHIVE = Path("data/features/quant/training_v1/correlation_targets_and_loo_features.parquet")
PRIMARY = Path("outputs/forecast_transfer/weighting/uniform/final")
INDEX = ["forecast_date", "stock", "sector"]
HOLIDAYS = set(pd.to_datetime("""
2008-09-01 2008-11-27 2008-12-25 2015-01-01 2015-01-19 2015-02-16 2015-04-03
2015-05-25 2015-07-03 2015-09-07 2015-11-26 2015-12-25 2016-01-01 2016-01-18
""".split()))
SHORT = set(pd.to_datetime("2008-11-28 2008-12-24 2015-11-27 2015-12-24".split()))
BLOCKS = {"overlap": ("2016-01","2016-01"), "prior": ("2015-01","2015-12"),
          "crisis": ("2008-08","2008-12")}
RULES = {"since2016": [], "add2015": ["prior"], "add2008": ["crisis"],
         "both": ["prior","crisis"]}


def grid(first,last):
    sessions = pd.bdate_range(first+"-01",pd.Timestamp(last+"-01")+pd.offsets.MonthEnd())
    sessions = sessions[~sessions.isin(HOLIDAYS)]
    bars = pd.DatetimeIndex(np.concatenate([
        pd.date_range(day+pd.Timedelta(minutes=570),periods=14 if day in SHORT else 26,
                      freq="15min").values for day in sessions]))
    return sessions,bars


def interval(bars,index):
    op = bars.pivot(index="bin",columns="ticker",values="open").reindex(index=index,columns=NAMES)
    close = bars.pivot(index="bin",columns="ticker",values="close").reindex(index=index,columns=NAMES)
    previous = close.shift()
    first = index.indexer_at_time("09:30")
    previous.iloc[first] = op.iloc[first]
    return np.log(close/previous)


def build_labels(returns,sessions):
    keys = {}
    labels = returns.index.strftime("%H:%M:%S")
    dates = returns.index.normalize()
    for day in sessions:
        keys[day] = frozenset(labels[dates==day])
    frames = {name: pd.DataFrame({"trade_date":dates,"interval_key":labels,
                "log_return":returns[name].values}).dropna() for name in NAMES}
    out = []
    for sector,names in GROUPS.items():
        group = targets.core.Sector(sector,names[-1],tuple(names[:-1]))
        for stock in group.stocks:
            comps = targets.build_common_rth_components(frames,group,stock,keys)
            a,b = [targets.target_and_lag_frame(c,sessions.copy(),prefix=f)
                    for f,c in zip(("etf","loo"),comps)]
            out.append(a.merge(b,on="forecast_date",validate="1:1").assign(stock=stock,sector=sector))
    return pd.concat(out,ignore_index=True)


def summary(df,block,sessions,index,returns):
    rows = []
    for ticker in NAMES:
        f = df.loc[df.ticker==ticker].set_index("bin").reindex(index)
        r = returns[ticker]
        days = r.notna().groupby(index.normalize()).all()
        rows.append(dict(block=block,ticker=ticker,dates=len(sessions),expected=len(f),
             observed=f.close.notna().sum(),final_minute=f["last"].eq(14).sum(),
             full_days=days.sum(),max_abs_log_return=r.abs().max()))
    return rows


def read_block(block):
    first,last = BLOCKS[block]
    months = pd.period_range(first,last,freq="M").astype(str)
    raw = pd.concat([pd.read_parquet(DATA/(m+".parquet")) for m in months])
    sessions,index = grid(first,last)
    if set(raw.bin.dt.normalize().unique())!=set(sessions):
        raise ValueError(f"Unexpected sessions in {block}")
    returns = interval(raw,index)
    return build_labels(returns,sessions),summary(raw,block,sessions,index,returns),returns


def overlap(old,local,returns):
    parts = []
    for name in NAMES:
        d = pd.read_csv(SIP/name/"2016.csv.gz",usecols=["timestamp_utc","open","close"])
        d["bin"] = pd.to_datetime(d.timestamp_utc,utc=True).dt.tz_convert(ET).dt.tz_localize(None)
        parts.append(d.assign(ticker=name))
    ref = interval(pd.concat(parts),returns.index)
    rebuilt = build_labels(ref,ref.index.normalize().unique())
    pairs = []
    for name in NAMES:
        r = pd.DataFrame({"archive":returns[name],"sip":ref[name]}).dropna()
        gap = (r.archive-r.sip).abs()*10000
        pairs.append(dict(ticker=name,n=len(r),corr=r.archive.corr(r.sip),
                          median_bp=gap.median(),p95_bp=gap.quantile(.95),max_bp=gap.max()))
    rows = []
    for h in ["t1","t2"]:
        for bench in ["etf","loo"]:
            k = f"target_{bench}_{h}_correlation"
            ix = old.set_index(INDEX)[k].dropna()
            recreat = rebuilt.set_index(INDEX)[k].reindex(ix.index)
            y = local.set_index(INDEX)[k].reindex(ix.index)
            np.testing.assert_allclose(recreat,y,atol=1e-10,rtol=0)
            for sector in GROUPS:
                part = ix.index.get_level_values("sector")==sector
                u,v = ix[part],y[part]
                rows.append(dict(target=h+"_"+bench,sector=sector,n=len(u),corr=u.corr(v),
                     bias=(u-v).mean(),mae=(u-v).abs().mean(),p95_abs=(u-v).abs().quantile(.95)))
    return pd.DataFrame(pairs),pd.DataFrame(rows)


def design(frame,target):
    h,bench = target.split("_")
    out = frame[INDEX].copy()
    out["end"] = frame.forecast_date if h=="t1" else frame.target_etf_t2_end_date
    out["y"] = frame[f"target_{bench}_{h}_fisher_z"]
    out["rho"] = frame[f"target_{bench}_{h}_correlation"]
    for tag in "dwm":
        out[tag] = np.arctanh(frame[f"{bench}_rth_rc_{tag}"].clip(-.995,.995))
    return out.dropna().reset_index(drop=True)


def estimate(train,test):
    cols = ["d","w","m"]
    def fit(t,v):
        model = make_pipeline(StandardScaler(),Ridge(alpha=10.))
        return model.fit(t[cols],t.y).predict(v[cols])
    if train.end.max()>=test.forecast_date.min():
        raise ValueError("Future outcome in fit")
    y = .75*fit(train,test)
    for sector in GROUPS:
        mask = test.sector.eq(sector)
        if mask.any():
            y[mask] += .25*fit(train[train.sector==sector],test[mask])
    return y


def forecast(target,local,older):
    d = design(local,target)
    extra = {k:design(v,target) for k,v in older.items()}
    out,counts = [],[]
    for start in pd.date_range("2020-01-01","2026-01-01",freq="6MS"):
        stop = start+pd.DateOffset(months=6)
        fold = f"{start.year}H{1 if start.month==1 else 2}"
        base = d[d.end<start]
        test = d[(d.forecast_date>=start)&(d.end<stop)].copy()
        for rule,blocks in RULES.items():
            train = pd.concat([base]+[extra[k] for k in blocks],ignore_index=True)
            if train.duplicated(INDEX).any():
                raise ValueError("Duplicate training samples")
            test[rule] = estimate(train,test)
            counts.append(dict(target=target,half=fold,rule=rule,train=len(train),test=len(test),
                          train_first=train.forecast_date.min(),train_last=train.end.max(),
                          test_first=test.forecast_date.min(),test_last=test.end.max()))
        out.append(test.assign(half=fold))
    result = pd.concat(out,ignore_index=True)
    ref = pd.read_parquet(PRIMARY/(target+".parquet"),columns=[*INDEX,"actual_fisher_z","actual_correlation"])
    x = result[result.half>="2024H2"].set_index(INDEX).sort_index()
    y = ref[ref.sector.isin(GROUPS)].set_index(INDEX).sort_index()
    if len(x)!=len(y) or not x.index.equals(y.index):
        raise ValueError("Different primary dates")
    np.testing.assert_allclose(x[["y","rho"]],y[["actual_fisher_z","actual_correlation"]],atol=1e-10,rtol=0)
    return result,counts


def evaluate(d,target):
    rows = []
    tests = {"primary":d[d.half>="2024H2"], "early":d[d.half<"2024H2"], "all":d,
             **dict(list(d.groupby("half")))}
    for period,f in tests.items():
        for sector in ["both",*GROUPS]:
            g = f if sector=="both" else f[f.sector==sector]
            for scale in ("z","rho"):
                preds = g[list(RULES)]
                error = (preds.sub(g.y,axis=0) if scale=="z" else np.tanh(preds).sub(g.rho,axis=0))**2
                mse = error.mean()
                gains = 100*(1-mse/mse.since2016)
                lo,hi = [pd.Series(np.nan,index=list(RULES)) for _ in range(2)]
                if period in ("primary","all","early"):
                    # Resample ten adjacent origins within each half. All stocks on a date stay together.
                    rng = np.random.default_rng(1751)
                    sums = np.zeros((2000,len(RULES)))
                    for _,q in g.groupby("half"):
                        dat = error.loc[q.index].groupby(q.forecast_date).sum()
                        n = len(dat)
                        draw = rng.integers(0,n-9,size=(len(sums),(n+9)//10,1))
                        idx = (draw+np.arange(10)).reshape(len(sums),-1)[:,:n]
                        sums += dat.values[idx].sum(axis=1)
                    lo,hi = [pd.Series(x,index=list(RULES)) for x in
                            np.percentile(100*(1-sums/sums[:,0:1]),[2.5,97.5],axis=0)]
                for k in RULES:
                    rows.append(dict(target=target,period=period,sector=sector,scale=scale,
                           rule=k,n=len(g),dates=g.forecast_date.nunique(),mse=mse[k],gain=gains[k],
                           lo=lo[k],hi=hi[k]))
    return rows


def csv(df,name):
    pd.DataFrame(df).to_csv(DEST/(name+".csv"),index=False,float_format="%.10f")


def run():
    DEST.mkdir(parents=True,exist_ok=True)
    local = pd.read_parquet(ARCHIVE)
    local = local[local.sector.isin(GROUPS)].copy()
    status,counts,scores,support,older = [],[],[],[],{}
    for block in BLOCKS:
        x,stats,rets = read_block(block)
        status.extend(stats)
        if block=="overlap":
            a,b = overlap(x,local,rets)
            csv(a,"overlap_bars")
            csv(b,"overlap_labels")
            print("Overlap",a["corr"].min(),b.mae.max(),flush=True)
            if a["corr"].min()<.95 or b.mae.max()>.10:
                raise ValueError("Review source mismatch")
        else:
            older[block] = x
        print(block,len(x),flush=True)
    csv(status,"coverage")
    for target in ("t1_etf","t1_loo","t2_etf","t2_loo"):
        for block,f in older.items():
            for sector,q in f.groupby("sector"):
                eligible = design(q,target)
                support.append(dict(block=block,sector=sector,target=target,possible=len(q),
                  observed=q["target_"+target.split("_")[1]+"_"+target[:2]+"_correlation"].count(),
                  training=len(eligible),dates=eligible.forecast_date.nunique(),
                  first=eligible.forecast_date.min(),last=eligible.end.max()))
        predictions,log = forecast(target,local,older)
        counts.extend(log)
        predictions.to_parquet(DATA/(target+".parquet"),index=False)
        scores.extend(evaluate(predictions,target))
        print(target,len(predictions),flush=True)
    csv(counts,"fits")
    csv(scores,"scores")
    csv(support,"support")
    files = [ARCHIVE,*sorted(DATA.glob("*.parquet")),*sorted(PRIMARY.glob("*.parquet"))]
    hashes = {p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (DEST/"hashes.json").write_text(json.dumps(hashes,indent=2))
    s = pd.DataFrame(scores)
    print(s.query("period=='primary' and sector=='both' and scale=='z' and rule!='since2016'").round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
