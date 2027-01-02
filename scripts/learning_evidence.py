"""Compare matched daily losses across the history/width grid and native replays."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev, industry_forecasts as ind
from scripts.learning_grid import MODELS, WIDTH, AGE, DEST, DATA, ft


def segments(d):
    yield "all",np.ones(len(d),bool)
    for sector in sorted(d.sector.unique()):
        yield sector,d.sector.eq(sector)
    yield "omit_2025H1",d.fold.ne("fold_11")
    yield "jump",d.jump
    yield "nonjump",~d.jump
    yield "unprotected",~d.extended
    april = pd.Timestamp("2025-04-07")
    yield "omit_Apr7",~(d.forecast_date.le(april)&d.end_date.ge(april))
    if d.target.iat[0].startswith("t2"):
        for k in range(5):
            yield f"phase_{k}",d.session.mod(5).eq(k)


def comparisons():
    # Loss reduction when extending a given training sample, for the same estimator.
    rows = []
    for m in MODELS:
        for age in AGE:
            for k in WIDTH[:-1]:
                for sample in ("in","overall"):
                    rows.append(("width",f"{sample}_{m}_{age}_6",f"{sample}_{m}_{age}_{k}"))
            for k in WIDTH[:-1]:
                rows.append(("transfer",f"in_{m}_{age}_{k}",f"out_{m}_{age}_{k}"))
        for age in AGE[:-1]:
            for k in WIDTH:
                rows.append(("history",f"in_{m}_all_{k}",f"in_{m}_{age}_{k}"))
        for layer in ("base","final"):
            for age in AGE[:-1]:
                rows.append(("history",f"{layer}_{m}_all",f"{layer}_{m}_{age}"))
            for age in AGE:
                if m!="pooled":
                    rows.append(("pooling",f"{layer}_{m}_{age}",f"{layer}_pooled_{age}"))
        for age in AGE:
            prior = "industry" if m=="partial" else "scorecard"
            rows.append(("baseline",f"final_{m}_{age}",prior))
            if m == "partial":
                rows.append(("baseline",f"final_{m}_{age}","industry_tuned"))
                rows.append(("pooling",f"final_{m}_{age}",f"final_separate_{age}"))
    return rows


def losses(g,d,scale):
    fields = [c for c in g if c.startswith(scale+"_")]
    grid = g[fields].rename(columns=lambda c:c[len(scale)+1:])
    names = [f"{m}_{year}" for m in MODELS for year in AGE]
    cols = ["scorecard","industry","industry_tuned"]+["base_"+k for k in names]+names
    estimates = d[cols].rename(columns={k:"final_"+k for k in names})
    if scale=="z":
        err = estimates.sub(d.actual_fisher_z,axis=0)
    else:
        err = np.tanh(estimates).sub(d.actual_correlation,axis=0)
    return grid.join(err**2)


def evidence(d,loss,scale):
    target = d.target.iat[0]
    sizes = tuple(d.groupby("fold").forecast_date.nunique())
    daily = loss.groupby([d.fold,d.forecast_date]).mean()
    folds = daily.groupby(level=0).sum().to_numpy()
    x = daily.to_numpy()
    kind,m,r = zip(*comparisons())
    a,b = loss.columns.get_indexer(m),loss.columns.get_indexer(r)
    if min(a.min(),b.min())<0 or not np.isfinite(x).all():
        raise ValueError("Invalid loss matrix")
    def gain(v):
        return 100*(1-v[...,a]/v[...,b])
    boot = gain(ev.weights(sizes)@x)
    lo,hi = np.quantile(boot,[.025,.975],axis=0)
    lo20,hi20 = np.quantile(gain(ev.weights(sizes,20)@x),[.025,.975],axis=0)
    fold_gain = gain(folds)
    values = x.mean(0)
    out = pd.DataFrame(dict(target=target,scale=scale,question=kind,model=m,reference=r,
               gain=gain(values),lo=lo,hi=hi,lo20=lo20,hi20=hi20,rmse=np.sqrt(values[a]),
               reference_rmse=np.sqrt(values[b]),wins=(fold_gain>1e-9).sum(0),
               **dict(zip(sorted(d.fold.unique()),fold_gain))))
    # Separately compare the four rolling windows to all history, or four widths to six.
    out["sim_lo"],out["sim_hi"] = np.nan,np.nan
    for (q,_),idx in out.groupby(["question","model"]).groups.items():
        if q in ("width","history"):
            left,right = ev.simultaneous(out.loc[idx,"gain"].to_numpy(),boot[:,idx])
            out.loc[idx,"sim_lo"] = left
            out.loc[idx,"sim_hi"] = right
    details = []
    for key,mask in segments(d):
        summary = loss[mask].mean().to_numpy()
        details.append(pd.DataFrame(dict(target=target,scale=scale,segment=key,
                    rows=int(mask.sum()),dates=d.loc[mask,"forecast_date"].nunique(),
                    model=loss.columns,mse=summary,rmse=np.sqrt(summary))))
    return out,pd.concat(details,ignore_index=True)


def curves(d,loss,scale):
    rows = []
    mean = loss.mean()
    for sample in ("in","out","overall"):
        for m in MODELS:
            for age in AGE:
                for k in (WIDTH[:-1] if sample=="out" else WIDTH):
                    mse = mean[f"{sample}_{m}_{age}_{k}"]
                    rows.append(dict(target=d.target.iat[0],scale=scale,sample=sample,
                          model=m,years=age,stocks=k,mse=mse,rmse=np.sqrt(mse),
                          excess_vs_full=100*(mse/mean[f"in_{m}_all_6"]-1)))
    return pd.DataFrame(rows)


def run():
    comparisons_all,parts,grid,history = [],[],[],[]
    for t in ind.TARGETS:
        g = pd.read_parquet(DATA/f"grid/{t}.parquet").sort_values(ft.INDEX).reset_index(drop=True)
        d = pd.read_parquet(DATA/f"final/{t}.parquet").sort_values(ft.INDEX).reset_index(drop=True)
        keys = [*ft.INDEX,*ft.LABELS,"end_date"]
        pd.testing.assert_frame_equal(g[keys],d[keys],check_dtype=False,atol=1e-12,rtol=0,check_exact=False)
        prior = pd.read_parquet(ind.DATA/f"{t}.parquet").sort_values(ft.INDEX).reset_index(drop=True)
        pd.testing.assert_frame_equal(d[keys],prior[keys])
        d["industry_tuned"] = prior["partial_local" if t.startswith("t1") else "partial"]
        if d.duplicated(ft.INDEX).any() or not d.groupby("forecast_date").size().eq(30).all():
            raise ValueError("Unbalanced test dates")
        for scale in ("z","rho"):
            loss = losses(g,d,scale)
            comparisons_one,seg = evidence(d,loss,scale)
            comparisons_all.append(comparisons_one)
            parts.append(seg)
            grid.append(curves(d,loss,scale))
            for layer in ("base","final"):
                for m in MODELS:
                    for age in AGE:
                        mse = loss[f"{layer}_{m}_{age}"].mean()
                        history.append(dict(target=t,scale=scale,stage=layer,model=m,years=age,
                            mse=mse,rmse=np.sqrt(mse),
                            excess_vs_all=100*(mse/loss[f"{layer}_{m}_all"].mean()-1)))
    ft.csv(DEST/"comparisons.csv",pd.concat(comparisons_all,ignore_index=True))
    ft.csv(DEST/"segments.csv",pd.concat(parts,ignore_index=True))
    ft.csv(DEST/"grid.csv",pd.concat(grid,ignore_index=True))
    ft.csv(DEST/"history.csv",history)
    print(pd.DataFrame(history).query("stage=='final' and scale=='z'").pivot(
           index=["target","model"],columns="years",values="excess_vs_all").round(3).to_string())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
