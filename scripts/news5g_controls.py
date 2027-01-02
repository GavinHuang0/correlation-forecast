"""Repeat 5G negative controls. The first draw in each group reproduces the main control."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import news5g_eval as run
from scripts.forecast_transfer import csv


def variants(keys, x, draws=50):
    if (keys.duplicated(run.KEY).any() or not keys.reset_index(drop=True).equals(keys.sort_values(run.KEY).reset_index(drop=True))
            or not keys.groupby([run.DATE,"sector"]).size().eq(6).all()
            or not keys.groupby(run.DATE).size().eq(30).all()):
        raise ValueError("Not a six-stock industry grid")
    days=len(keys)//30
    base=x.reshape(days,5,6,-1)
    yield "aligned",0,x
    for i in range(1,6):
        yield "wrong",i,np.roll(base,i,axis=2).reshape(x.shape)
    for i in range(draws):
        past=np.random.default_rng(run.SEED+i).integers(0,np.arange(1,days))
        if not (past<np.arange(1,days)).all():
            raise ValueError("Future article")
        y=np.zeros_like(base)
        y[1:]=base[past]
        yield "shuffled",run.SEED+i,y.reshape(x.shape)


def main(model):
    f, arrays, *_=run.inputs()
    x=arrays[model]
    forecasts=pd.read_parquet(run.OUT/"eval_predictions.parquet")
    loc=pd.MultiIndex.from_frame(f[run.KEY])
    records=[]
    targets={}
    for target in run.frozen.CHOICES:
        p=run.panel(target)
        rows=loc.get_indexer(pd.MultiIndex.from_frame(p[run.KEY]))
        if (rows<0).any():raise ValueError("Incomplete grid")
        saved=forecasts.loc[forecasts.target==target].reset_index(drop=True)
        pd.testing.assert_frame_equal(p[run.frozen.KEY],saved[run.frozen.KEY])
        targets[target]=p,rows,saved
    for arm,i,inputs in variants(f[run.KEY],x):
        for target,(p,rows,saved) in targets.items():
            raw,_=run.walk(p,inputs[rows])
            z=p.benchmark_z+np.clip(.5*raw,-run.CAP,run.CAP)
            if arm=="aligned":
                np.testing.assert_allclose(saved[model],z,rtol=0,atol=1e-12)
            if model=="hybrid" and ((arm=="wrong" and i==1) or (arm=="shuffled" and i==run.SEED)):
                np.testing.assert_allclose(saved[arm],z,rtol=0,atol=1e-12)
            for scale,y,forecast,ref in [("z",p.actual_fisher_z,z,p.benchmark_z),
                    ("rho",p.actual_correlation,np.tanh(z),np.tanh(p.benchmark_z))]:
                loss=(forecast-y).pow(2)
                base=(ref-y).pow(2)
                for segment,use in [("all",np.ones(len(p),bool)),("jump",p.jump),("nonjump",~p.jump)]:
                    gain=100*(1-loss[use].sum()/base[use].sum())
                    records.append(dict(model=model,target=target,scale=scale,part=segment,arm=arm,index=i,gain=gain))
    d=pd.DataFrame(records)
    csv(run.ROOT/"placebos.csv",d)
    summary=[]
    for key,g in d.groupby(["target","scale","part"]):
        aligned=g.loc[g.arm.eq("aligned"),"gain"].item()
        for arm in ("wrong","shuffled"):
            vals=g.loc[g.arm.eq(arm),"gain"]
            summary.append(dict(target=key[0],scale=key[1],part=key[2],control=arm,model=model,
                                n=len(vals),aligned=aligned,mean=vals.mean(),minimum=vals.min(),
                                median=vals.median(),maximum=vals.max(),aligned_better=int((aligned>vals).sum())))
    csv(run.ROOT/"placebo_summary.csv",summary)
    print(pd.DataFrame(summary).query("part=='all' and scale=='z'").round(4).to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",default="hybrid")
    with threadpool_limits(limits=1):main(parser.parse_args().model)
