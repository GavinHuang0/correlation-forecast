"""How closely do 15-minute bars from the alternate feed reproduce existing labels?"""
import numpy as np
import pandas as pd
from scripts.extend_prices_fetch import RAW,SECTORS
from scripts.extend_fit import ft,ROOT,csv,common
from scripts.learning_source import SIP


def reconstruct(bars,dates):
    bins=pd.DatetimeIndex(np.concatenate([pd.date_range(d+pd.Timedelta(minutes=570),freq="15min",periods=26)
                                          for d in dates]))
    if (bars.duplicated(["ticker","bin"]).any() or len(bins)!=494):
        raise ValueError("Unexpected control grid")
    z=bars.pivot(index="bin",columns="ticker",values=["open","close"]).reindex(bins)
    prior=z.close.shift(1)
    prior.iloc[::26]=z.open.iloc[::26]
    values=np.log(z.close/prior)
    pieces=[]
    for sector,group in SECTORS.items():
        r=values[group].to_numpy().reshape(len(dates),26,7)
        ok=np.isfinite(r).all((1,2))
        for j,name in enumerate(group[:-1]):
            x=r[:,:,j]
            b=np.log1p(np.expm1(np.delete(r[:,:,:6],j,axis=2)).mean(2))
            for label,y in [("etf",r[:,:,6]),("loo",b)]:
                raw=np.stack([(x*x).sum(1),(y*y).sum(1),(x*y).sum(1)],axis=1)
                raw[~ok]=np.nan
                for horizon,n in [("t1",1),("t2",5)]:
                    a=np.lib.stride_tricks.sliding_window_view(raw,n,axis=0).sum(axis=-1)
                    rho=a[:,2]/np.sqrt(a[:,0]*a[:,1])
                    pieces.append(pd.DataFrame(dict(stock=name,sector=sector,forecast_date=dates[:len(a)],
                                            target=horizon+"_"+label,rho=rho)))
    return pd.concat(pieces,ignore_index=True)


def main():
    new=RAW/"2016-01.parquet"
    outside=pd.read_parquet(new)
    dates=pd.DatetimeIndex(sorted(outside.bin.dt.normalize().unique()))
    orig=[]
    files=[new,ft.hist.DENSE]
    for symbol in sum(SECTORS.values(),[]):
        path=SIP/symbol/"2016.csv.gz"
        f=pd.read_csv(path,usecols=["timestamp_utc","open","close"])
        f["bin"]=pd.to_datetime(f.timestamp_utc,utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
        orig.append(f.loc[f.bin.dt.month.eq(1)].assign(ticker=symbol))
        files.append(path)
    keys=["sector","stock","forecast_date","target"]
    local=reconstruct(pd.concat(orig),dates)
    ext=reconstruct(outside,dates)
    official=pd.read_parquet(ft.hist.DENSE)
    for spec in ft.core.target_specs():
        ref=official.set_index(ft.KEYS)[spec.correlation_column]
        test=local[local.target==spec.name].set_index(ft.KEYS)
        np.testing.assert_allclose(test.rho,ref.reindex(test.index),atol=1e-10,rtol=0,equal_nan=True)
    data=local.merge(ext,on=keys,validate="1:1",suffixes=("_local","_public")).dropna()
    result=[]
    for group in ["sector","stock"]:
        for (name,t),g in data.groupby([group,"target"]):
            diff=g.rho_public-g.rho_local
            result.append(dict(group=group,name=name,target=t,n=len(g),corr=g.rho_public.corr(g.rho_local),
                         mae=diff.abs().mean(),p95=diff.abs().quantile(.95),max_abs=diff.abs().max(),bias=diff.mean()))
    table=pd.DataFrame(result)
    csv(ROOT/"panel/overlap.csv",table)
    common.atomic_json(ROOT/"panel/overlap.json",dict(rows=len(data),files={p.as_posix():common.sha256_file(p) for p in files}))
    print(table.query("group=='sector'").pivot(index="name",columns="target",values="mae").round(4).to_string())


if __name__=="__main__":
    main()
