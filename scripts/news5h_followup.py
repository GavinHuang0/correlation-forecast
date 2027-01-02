"""Post-score checks on the two small apparent benefits in 5H. No new predictors."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import news5h_eval as e
from scripts.forecast_transfer import csv

MODELS = ["direct_industry_joint", "direct_industry_lag", "qwen_peer_joint","qwen_peer_lag"]


def shifted(index, by_stock, offset):
    """Keep dates intact, change stock within industry or rotate whole industries."""
    return np.roll(index,offset,axis=2 if by_stock else 1).ravel()


def assess(p,pred,arm):
    rows=[]
    for scale,y,transform in [("z",p.actual_fisher_z,lambda z:z),("rho",p.actual_correlation,np.tanh)]:
        losses=transform(pred).sub(y,axis=0).pow(2)
        for part,use in [("all",p.jump.notna()),("jump",p.jump),("ordinary",~p.jump&~p.protected)]:
            err=losses[use].sum()
            for model in MODELS:
                lag=model.replace("_joint","_lag")
                rows.append(dict(target=p.target.iat[0],model=model,scale=scale,part=part,
                                 screen=arm,rows=int(use.sum()),gain=100*(1-err[model]/err.v1),
                                 vs_lag=100*(1-err[model]/err[lag])))
    return rows


def main():
    x,sets=e.inputs()
    a=pd.read_parquet(e.OUT/"predictions.parquet")
    index=np.arange(len(x)).reshape(-1,5,6)
    rows=[]
    rotations=[]
    for target in e.g.frozen.CHOICES:
        p,pos,keep=e.target_grid(x,target)
        full=a[a.target==target].reset_index(drop=True)
        pd.testing.assert_frame_equal(p[e.KEY],full[e.KEY])
        saved=full[["v1",*MODELS]]
        rows+=assess(p,saved,"all")
        residual=(p.actual_fisher_z-p.benchmark_z).to_numpy()
        design={m:x[sets[m]].to_numpy() for m in MODELS}
        for sector in sorted(p.sector.unique()):
            retain=p.sector.ne(sector).to_numpy()
            # The same pre-open information remains available. Omit only this industry's outcomes.
            train,_=e.monthly_plan(p,keep&retain)
            pred=pd.DataFrame({"v1":p.benchmark_z})
            for m,values in design.items():
                pred[m]=pred.v1+e.correction(values[pos],residual,train)
            rows+=assess(p[retain],saved[retain],"score_without_"+sector)
            rows+=assess(p[retain],pred[retain],"refit_without_"+sector)
        plan,_=e.monthly_plan(p,keep)
        for model in MODELS:
            by_stock="_peer" in model
            values=design[model]
            for k in range(6 if by_stock else 5):
                loc=shifted(index,by_stock,k)
                delta=e.correction(values[loc[pos]],residual,plan)
                z=p.benchmark_z+delta
                if k==0:np.testing.assert_allclose(z,saved[model],rtol=0,atol=1e-12)
                for scale,y,t in [("z",p.actual_fisher_z,lambda a:a),("rho",p.actual_correlation,np.tanh)]:
                    base=(t(p.benchmark_z)-y).pow(2).sum()
                    rotations.append(dict(target=target,model=model,scale=scale,
                            rotated="stock" if by_stock else "sector",positions=k,
                            gain=100*(1-(t(z)-y).pow(2).sum()/base)))
    csv(e.ROOT/"omissions.csv",rows)
    csv(e.ROOT/"rotations.csv",rotations)
    print(len(rows),"omission comparisons and",len(rotations),"rotation checks")


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
