"""5H.3 repeated earlier dates and within-industry rotations on the exchange calendar."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import news5h_eval as e, news5h_features as f
from scripts.forecast_transfer import csv


def draws(n, count=50):
    for k in range(1,6):
        yield "wrong",k,f.control_indices(n,rotation=k)[1]
    for seed in range(f.SEED,f.SEED+count):
        yield "past",seed,f.control_indices(n,seed=seed)[0]


def main():
    x,sets=e.inputs()
    pred=pd.read_parquet(e.OUT/"predictions.parquet")
    rows=[]
    n=x.forecast_date.nunique()
    for target in e.g.frozen.CHOICES:
        p,pos,keep=e.target_grid(x,target)
        saved=pred[pred.target==target].reset_index(drop=True)
        pd.testing.assert_frame_equal(saved[e.KEY],p[e.KEY])
        train,_=e.monthly_plan(p,keep)
        z=p.benchmark_z.to_numpy()
        y=p.actual_fisher_z.to_numpy()-z
        for tag in f.PRIMARY:
            values=x[sets[tag+"_combined"]].to_numpy(dtype=float)
            lag=x[sets[tag+"_lag"]].to_numpy(dtype=float)[pos]
            for arm,seed,permutation in draws(n):
                fake=values[permutation[pos]]
                for kind,block in [("combined",fake),("joint",np.hstack([fake,lag]))]:
                    trial=z+e.correction(block,y,train)
                    if seed in (1,f.SEED):
                        column=tag+("_lag_" if kind=="joint" else "_")+arm
                        np.testing.assert_allclose(trial,saved[column],atol=1e-12,rtol=0)
                    true=saved[tag+"_"+kind].to_numpy()
                    for scale,label,fun in [("z",p.actual_fisher_z.to_numpy(),lambda a:a),
                                            ("rho",p.actual_correlation.to_numpy(),np.tanh)]:
                        base=(fun(z)-label)**2
                        a=(fun(true)-label)**2
                        b=(fun(trial)-label)**2
                        for part,use in [("all",slice(None)),("jump",p.jump.to_numpy()),("nonjump",~p.jump.to_numpy())]:
                            total=base[use].sum()
                            rows.append(dict(target=target,tag=tag,model=kind,control=arm,index=seed,scale=scale,
                                part=part,aligned=100*(1-a[use].sum()/total),gain=100*(1-b[use].sum()/total)))
        print("Scored",target,flush=True)
    d=pd.DataFrame(rows)
    csv(e.ROOT/"placebos.csv",d)
    keys=["target","tag","model","scale","part","control"]
    summary=d.assign(better=d.aligned>d.gain).groupby(keys).agg(
        aligned=("aligned","first"),n=("gain","size"),avg=("gain","mean"),median=("gain","median"),
        minimum=("gain","min"),maximum=("gain","max"),aligned_better=("better","sum")).reset_index()
    csv(e.ROOT/"placebo_summary.csv",summary)
    print(summary.query("model=='combined' and scale=='z' and part=='all'").round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
