"""Historical forecast errors, uncertainty and stress episodes, using prior predictions only."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev, forecast_transfer as ft
from scripts.adapt_stress_ridge import DEST, DATA, RULES, OMIT


def masks(d):
    dt = d.forecast_date
    balanced = d.groupby("forecast_date").stock.transform("size").eq(30)
    high = (d.market>=.50)&(d.past>=.50)&~d.jump
    other = d.observed&~d.jump&~high
    samples = {
        "all":dt.notna(), "balanced":balanced, "past":dt.lt("2024-07-01"),
        "latest":dt.ge("2024-07-01"), "post2020":dt.ge("2021-01-01"),
        "ex2025H1":d.fold.ne("fold_11"), "jump_ex2025H1":d.jump&d.fold.ne("fold_11"),
        "ex2020_2025H1":dt.ge("2021-01-01")&d.fold.ne("fold_11"),
        "2020FebMar":dt.between("2020-02-01","2020-03-31"),
        "2020AprJun":dt.between("2020-04-01","2020-06-30"),
        "2022":dt.dt.year.eq(2022), "2023Mar":dt.dt.strftime("%Y-%m").eq("2023-03"),
        "2025H1":d.fold.eq("fold_11"),
        "observed":d.observed, "missing_market":~d.observed,
        "jump":d.jump,"balanced_jump":d.jump&balanced, "high":high, "other":other,
        "quiet":other&(d.market<.35)&(d.past<.35)&(d.change.abs()<.10),
        "after1_5":d.after.between(1,5), "after6_10":d.after.between(6,10),
        "after11_20":d.after.between(11,20), "before2024_jump":d.jump&dt.lt("2024-01-01")
    }
    for key,keep in samples.items():
        yield "sample",key,keep
    for col in ["fold","sector","stock"]:
        for val in sorted(d[col].unique()):
            yield col,val,d[col].eq(val)
    if d.target.iloc[0].startswith("t2"):
        for h in range(5):
            yield "offset",str(h),d.session.mod(5).eq(h)


def episode_scores(d,loss,names,group,scale):
    """Treat an overlapping cluster as one resampling unit, preserving duration in the loss."""
    x = pd.DataFrame(loss[d.jump]).groupby(d.episode[d.jump].to_numpy()).sum().to_numpy()
    if len(x)<2:
        raise ValueError("Insufficient events")
    def gain(a):
        return 100*(1-a[...,1:]/a[...,0,None])
    draws = np.random.default_rng(1717).multinomial(len(x),np.full(len(x),1./len(x)),size=2000)
    lo,hi = np.percentile(gain(draws@x),[2.5,97.5],axis=0)
    point = gain(x.sum(axis=0))
    excl = gain(x.sum(axis=0)-x)
    wins = (gain(x)>1e-8).sum(axis=0)
    return [dict(**group,scale=scale,rule=name,episodes=len(x),wins=wins[i],gain=point[i],
            lo=lo[i],hi=hi[i],omit_min=excl[:,i].min(),omit_max=excl[:,i].max())
            for i,name in enumerate(names[1:])]


def scores(d,names,kind,omit=False):
    if omit:
        d = d[d.fold>="fold_03"].reset_index(drop=True)
    if d.duplicated(ft.INDEX).any() or not np.isfinite(d[names+ft.LABELS]).all().all():
        raise ValueError("Invalid stress panel")
    group = dict(target=d.target.iloc[0],kind=kind,family="omissions" if omit else "history")
    plan = [(tag,name,keep.to_numpy()) for tag,name,keep in masks(d) if keep.any()]
    z = d[names].to_numpy()
    rho = np.tanh(z)
    metrics = []
    intervals = []
    clusters = []
    for scale,err in (("z",z-d.actual_fisher_z.to_numpy()[:,None]),("rho",rho-d.actual_correlation.to_numpy()[:,None])):
        loss = err**2
        clusters.extend(episode_scores(d,loss,names,group,scale))
        for attr,name,keep in plan:
            mse = loss[keep].mean(axis=0)
            gains = 100*(1-mse/mse[0])
            avg = err[keep].mean(axis=0)
            n = int(keep.sum())
            dates = d.forecast_date[keep].nunique()
            episodes = d.episode[keep&(d.episode>0)].nunique()
            metrics.extend(dict(**group,scale=scale,split=attr,sample=name,rows=n,dates=dates,episodes=episodes,
                        rule=k,mse=m,bias=a,gain=g) for k,m,a,g in zip(names,mse,avg,gains))
        daily = pd.DataFrame(loss).groupby([d.fold,d.forecast_date],sort=True).sum()
        sizes = tuple(daily.groupby(level=0).size())
        values = daily.to_numpy()
        point = 100*(1-values.sum(0)[1:]/values.sum(0)[0])
        halves = daily.groupby(level=0).sum().to_numpy()
        changes = 100*(1-halves[:,1:]/halves[:,[0]])
        wins = (changes>1e-8).sum(axis=0)
        for k in (10,20):
            drawn = ev.weights(sizes,k)@values
            boot = 100*(1-drawn[:,1:]/drawn[:,[0]])
            lo,hi = np.percentile(boot,[2.5,97.5],axis=0)
            a,b = ev.simultaneous(point,boot)
            intervals.extend(dict(**group,scale=scale,rule=key,block=k,gain=point[i],wins=wins[i],
                    halves=len(halves),lo=lo[i],hi=hi[i],sim_lo=a[i],sim_hi=b[i],
                    worst=changes[:,i].min(),best=changes[:,i].max()) for i,key in enumerate(names[1:]))
    return metrics,intervals,clusters


def score(kind):
    base = DATA.parent/"base" if kind=="native" else DATA/kind
    names = RULES+["stress","match","smooth","joint"] if kind=="native" else RULES
    detail,summaries,coverage,files,episodes = [],[],[],[],[]
    for spec in ft.core.target_specs():
        path = base/f"{spec.name}.parquet"
        market = DATA/f"market{1 if spec.horizon=='t1' else 5}.parquet"
        d = pd.read_parquet(path).reset_index(drop=True)
        d = d.merge(pd.read_parquet(market),on="forecast_date",how="left",validate="many_to_one")
        if d.session.isna().any() or d.stock.nunique()!=30 or d.fold.nunique()!=13:
            raise ValueError("Missing stress dates")
        if kind=="native":
            ref = DATA/f"ridge/{spec.name}.parquet"
            files.append(ref)
            old = pd.read_parquet(ref)
            pd.testing.assert_frame_equal(d[ft.INDEX+ft.LABELS],old[ft.INDEX+ft.LABELS])
            omitted = DATA/f"omit/{spec.name}.parquet"
            arm = pd.read_parquet(omitted)
            files.append(omitted)
            pd.testing.assert_frame_equal(d.loc[d.fold>="fold_03",ft.INDEX+ft.LABELS].reset_index(drop=True),
                                          arm[ft.INDEX+ft.LABELS])
            d = d.merge(arm[ft.INDEX+OMIT],how="left",on=ft.INDEX,validate="one_to_one")
        if kind=="lag":
            ref = DATA/f"ridge/{spec.name}.parquet"
            files.append(ref)
            old = pd.read_parquet(ref)
            aligned = d.set_index(ft.INDEX).loc[old.set_index(ft.INDEX).index]
            np.testing.assert_allclose(aligned[ft.LABELS],old[ft.LABELS],rtol=0,atol=1e-12)
        for fold,p in d.groupby("fold"):
            dates = p.drop_duplicates("forecast_date")
            coverage.append(dict(target=spec.name,fold=fold,rows=len(p),dates=len(dates),
                balanced=p.groupby("forecast_date").size().eq(30).sum(),
                observed=dates.observed.sum(),jumps=dates.jump.sum(),high=((dates.market>=.5)&(dates.past>=.5)&~dates.jump).sum(),
                **{s:u.forecast_date.nunique() for s,u in p.groupby("sector")}))
        records,rows,jumps = scores(d,names,kind)
        episodes.extend(jumps)
        detail.extend(records)
        summaries.extend(rows)
        records,rows,jumps = scores(d,["full",*OMIT],kind,True)
        episodes.extend(jumps)
        detail.extend(records)
        summaries.extend(rows)
        files.extend([path,market])
        print(kind,spec.name,len(d),len(detail),flush=True)
    for tag,rows in [("segments",detail),("scores",summaries),("coverage",coverage),("episodes",episodes)]:
        path = DEST/kind/f"{tag}.csv"
        ft.csv(path,rows)
        files.append(path)
    ft.common.atomic_json(DEST/kind/"scores.json",dict(files={f.as_posix():ft.common.sha256_file(f) for f in files}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kinds",nargs="*",default=["ridge","lag","native"])
    with threadpool_limits(limits=1):
        for task in parser.parse_args().kinds:
            score(task)
