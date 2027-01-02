"""Direct array checks for the extension. No production target or lag functions."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import extend_core as core
from scripts.extend_core import ft, ROOT, OUT, DATE


def load_matrix(symbols,dates,counts):
    files=core.snapshot(symbols,False)
    bars=[]
    for s in symbols:
        frame=pd.concat([pd.read_csv(v.csv_path,usecols=["trade_date","bar_start_et","open","close"])
                         for v in files[s]],ignore_index=True)
        frame=frame[frame.trade_date.le(str(dates[-1].date()))]
        days=dates.get_indexer(pd.to_datetime(frame.trade_date))
        clock=pd.to_datetime(frame.bar_start_et,format="%H:%M:%S")
        bins=(clock.dt.hour*60+clock.dt.minute-570)//15
        if np.any(days<0) or np.any(bins<0) or np.any(bins>=counts[days]):
            raise ValueError("Invalid timestamp")
        values=np.full((len(dates),26,2),np.nan)
        values[days,bins]=frame[["open","close"]]
        bars.append(values)
    prices=np.stack(bars,axis=2)
    op=prices[:,0,:,0]
    close=prices[...,1]
    prev=close[np.arange(len(dates)),counts-1]
    result=np.full((len(dates),27,len(symbols)),np.nan)
    result[1:,0]=np.log(op[1:]/prev[:-1])
    result[:,1]=np.log(close[:,0]/op)
    result[:,2:]=np.diff(np.log(close),axis=1)
    return result


def moments(x,y):
    valid=np.isfinite(x)&np.isfinite(y)
    a,b=np.where(valid,x,0),np.where(valid,y,0)
    c,d=np.minimum(a,0),np.minimum(b,0)
    out=np.stack([q.sum(axis=1) for q in (a*b,a*a,b*b,c*d,c*c,d*d)],axis=1)
    return valid,out


def rho(values):
    x,y,z=values
    return x/np.sqrt(y*z) if y>0 and z>0 else np.nan


def history(x,y,counts,locations,full=True):
    valid,mom=moments(x,y)
    required=valid.sum(axis=1)>=np.maximum(15,.8*(counts+1))
    mom[~(required & valid[:,0])]=np.nan
    results={}
    for i in locations:
        columns={}
        for neg,k in (("",0),("negative_",3)):
            if full:
                for tag,n in [("d",1),("w",5),("m",21)]:
                    columns["rc_"+neg+tag]=rho(mom[i-n:i,k:k+3].sum(axis=0))
            if i<500:
                raise ValueError("Invalid window")
            data=mom[i-500:i,k:k+3]
            ok=np.isfinite(data).all(axis=1)
            for tag,n in [("d",1),("w",5),("m",21),("q",63)]:
                w=(n/(n+1))**np.arange(499,-1,-1)
                v=np.nan
                if ok[-1] and ok.sum()>=490 and w[ok].sum()>=.99*w.sum()-1e-12:
                    v=rho(w[ok]@data[ok])
                columns["exp_rc_"+neg+tag]=v
        results[i]=columns
    return pd.DataFrame.from_dict(results,orient="index")


def sample(group,d,dates,counts):
    prices=load_matrix([*group.stocks,group.benchmark],dates,counts)
    mask=np.isfinite(prices[:,1:]).all(axis=2).sum(axis=1)==counts
    rows=[]
    for j,s in enumerate(group.stocks):
        stock=d[(d.stock==s)&(d[DATE]<core.START)]
        available=dates.get_indexer(stock[DATE])
        if not len(available):
            raise ValueError("No added history for "+s)
        # Test the beginning and end of the extension, bridge and two later points.
        picks=np.unique([available[np.argmin(np.abs(available-i))] for i in
                          (501,630,754,756,757,780,1010,1200,1256)])
        x=prices[:,:,j]
        peers=np.delete(prices[:,:,:6],j,axis=2)
        loo=np.log1p(np.expm1(peers).mean(axis=2))
        full_peer=(np.isfinite(loo).sum(axis=1)==counts+1)
        parts=[]
        for b,y in (("etf",prices[:,:,6]),("loo",loo)):
            _,m=moments(x[:,1:],y[:,1:])
            m[~mask]=np.nan
            feats=history(x,y if b=="etf" else np.where(full_peer[:,None],y,np.nan),counts,picks).add_prefix(b+"_")
            for h in (1,5):
                feats[f"target_{b}_t{1 if h==1 else 2}_correlation"]=[rho(m[i:i+h,:3].sum(axis=0)) for i in picks]
            for n in (1,5,21):
                feats[f"{b}_r{n}"]=[rho(m[i-n:i,:3].sum(axis=0)) for i in picks]
            parts.append(feats)
        pairs=[history(prices[:,:,u],prices[:,:,v],counts,picks,False) for u,v in combinations(range(6),2)]
        parts.append((sum(pairs)/len(pairs)).add_prefix("sector_"))
        calculated=pd.concat(parts,axis=1)
        observed=stock.set_index(DATE).loc[dates[picks],calculated.columns]
        np.testing.assert_allclose(calculated.to_numpy(),observed.to_numpy(),atol=1e-10,rtol=0,equal_nan=True)
        rows.append(dict(sector=group.name,stock=s,origins=len(picks),columns=len(calculated.columns),
                         numeric=int(observed.count().sum()),missing=int(observed.isna().sum().sum()),
                         max_diff=np.nanmax(np.abs(calculated.to_numpy()-observed.to_numpy()))))
    return rows


def run():
    contents=json.loads((ROOT/"audit.json").read_bytes())["files"]
    for p,digest in contents.items():
        if ft.common.sha256_file(Path(p))!=digest:
            raise ValueError("Changed input "+p)
    data=pd.concat([pd.read_parquet(OUT/f"{file}.parquet") for file in ("dense","semiconductor_loo")],
                   ignore_index=True).sort_values([DATE,"sector","stock"])
    if data.duplicated(ft.KEYS).any():
        raise ValueError("Repeated input")
    records=[r for r in core.price.load_calendar_records(core.CALENDAR) if r[0]<=str(core.THROUGH.date())]
    dates=pd.DatetimeIndex(r[0] for r in records)
    counts=np.array([26 if r[2]=="16:00" else 14 for r in records])
    result=[]
    for group in core.price.load_sectors(core.target.DEFAULT_CONFIG):
        result+=sample(group,data,dates,counts)
    df=pd.DataFrame(result)
    ft.common.atomic_text(ROOT/"direct.csv",df.to_csv(index=False,float_format="%.12g",lineterminator="\n"))
    print(df.groupby("sector").agg({"origins":"sum","numeric":"sum","missing":"sum","max_diff":"max"}))


if __name__=="__main__":
    run()
