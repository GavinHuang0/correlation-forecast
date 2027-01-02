"""Separate the choice of weights from the calibration path used with those weights."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import industry_forecasts as ind, forecast_evidence as ev
from scripts.weight_fit import DEST, DATA, MODELS, GRID, csv

DIR = DEST/"uniform"


def main():
    summary,detail = [],[]
    for t in ind.TARGETS:
        history = pd.read_csv(DIR/f"choices/{t}.csv")
        q = pd.read_parquet(DATA/f"uniform/final/{t}.parquet")
        if not (history.last_label<history.first_test).all() or not history[list(GRID)].min(axis=1).sub(
                [r[getattr(r,"rule")] for _,r in history.iterrows()]).abs().le(1e-9).all():
            raise ValueError("Weight selected using invalid validation data")
        sizes = tuple(q.groupby("fold").forecast_date.nunique())
        draws = ev.weights(sizes)
        for m in MODELS:
            selection = history[history.model==m].set_index("fold").rule
            rule = q.fold.map(selection)
            if rule.isna().any():
                raise ValueError("Missing choice")
            def switch(prefix):
                return np.select([rule.eq(k).to_numpy() for k in GRID],
                                 [q[prefix+m+"_"+k] for k in GRID],default=np.nan)
            np.testing.assert_array_equal(switch("base_"),q["base_"+m+"_chosen"])
            z = pd.DataFrame(dict(control=q[m+"_w0"],adaptive=q[m+"_chosen"],switch=switch("")))
            if not z.loc[q.extended].eq(q.loc[q.extended,m+"_w0"],axis=0).all().all():
                raise ValueError("Earnings changed")
            for scale in ("z","rho"):
                loss = (z.sub(q.actual_fisher_z,axis=0) if scale=="z" else
                        np.tanh(z).sub(q.actual_correlation,axis=0))**2
                daily = loss.groupby([q.fold,q.forecast_date]).mean()
                sampled = draws@daily.to_numpy()
                for k,ref in [("adaptive","control"),("switch","control"),("adaptive","switch")]:
                    gain = 100*(1-daily[k].sum()/daily[ref].sum())
                    boot = 100*(1-sampled[:,daily.columns.get_loc(k)]/sampled[:,daily.columns.get_loc(ref)])
                    lo,hi = np.percentile(boot,[2.5,97.5])
                    lo4,hi4 = np.percentile(boot,[.625,99.375])
                    summary.append(dict(target=t,model=m,scale=scale,policy=k,reference=ref,
                                gain=gain,lo=lo,hi=hi,lo4=lo4,hi4=hi4))
                for fold,d in daily.groupby(level=0):
                    s = d.sum()
                    detail.append(dict(target=t,model=m,scale=scale,fold=fold,chosen=selection[fold],
                         adaptive=100*(1-s.adaptive/s.control),switch=100*(1-s.switch/s.control),
                         adaptive_vs_switch=100*(1-s.adaptive/s.switch)))
    csv(DIR/"evidence/calibration_paths.csv",summary)
    csv(DIR/"evidence/calibration_folds.csv",detail)
    print(pd.DataFrame(summary).query("model=='partial' and scale=='z'").round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
