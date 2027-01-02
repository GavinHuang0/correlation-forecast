"""Inspect 5G jump results by pre-existing episode boundaries. No outcome enters fitting."""
import numpy as np
import pandas as pd

from scripts import news5g_eval as run
from scripts.forecast_transfer import csv

EPISODES = run.ROOT.parent.parent/"selection/robustness/episodes.csv"
MODELS = ["timing","emb","qwen","hybrid","wrong","delay","shuffled"]


def main():
    episodes = pd.read_csv(EPISODES,parse_dates=["first","last_start","last_end"])
    cases = episodes.query("model=='registered' and scale=='z'")
    archive = pd.read_parquet(run.OUT/"eval_predictions.parquet")
    rows=[]
    summary=[]
    for target in run.frozen.CHOICES:
        p=run.panel(target)
        pred=archive[archive.target==target].reset_index(drop=True)
        pd.testing.assert_frame_equal(p[run.frozen.KEY],pred[run.frozen.KEY])
        selected=cases[cases.target==target]
        membership=np.zeros(len(p),int)
        for e in selected.itertuples():
            use=p.jump & p.forecast_date.between(e.first,e.last_start)
            if (use.sum()!=e.dates*30 or p.end_date[use].max()!=e.last_end or membership[use].any()):
                raise ValueError("Unexpected episode boundary")
            membership[use]=e.episode
        np.testing.assert_array_equal(membership>0,p.jump)
        for fit,mask in [("all",p.jump),("omit_spring",p.jump&~run.spring(p)),
                         ("refit_ex_spring",p.jump&~run.spring(p))]:
            cols=[("refit_ex_spring__" if fit=="refit_ex_spring" else "")+m for m in MODELS]
            z=pred.loc[mask,["v1",*cols]].set_axis(["v1",*MODELS],axis=1)
            if z.isna().any().any():raise ValueError("Incomplete jump inputs")
            for scale,forecast,y in [("z",z,p.actual_fisher_z),("rho",np.tanh(z),p.actual_correlation)]:
                loss=forecast.sub(y[mask],axis=0).pow(2)
                by_ep=loss.groupby(membership[mask]).sum()
                counts=loss.groupby(membership[mask]).size()
                base=by_ep["v1"]
                total=by_ep.sum()
                for model in MODELS:
                    gain=100*(1-by_ep[model]/base)
                    omit=100*(1-(total[model]-by_ep[model])/(total.v1-base))
                    tag=dict(target=target,scale=scale,model=model,fit=fit)
                    for key in gain.index:
                        info=selected[selected.episode==key].iloc[0]
                        rows.append(dict(**tag,episode=key,first=info["first"],last_end=info.last_end,
                            starts=int(counts[key]/30),gain=gain[key],other_jumps=omit[key],
                            contribution_pp=100*(base[key]-by_ep.loc[key,model])/total.v1))
                    summary.append(dict(**tag,episodes=len(gain),starts=int(mask.sum()/30),
                        wins=int((gain>1.e-9).sum()),unchanged=int((gain.abs()<=1.e-9).sum()),
                        gain=100*(1-total[model]/total.v1),
                        equal_episode_gain=100*(1-(by_ep[model]/counts).sum()/(base/counts).sum()),
                        worst_omission=omit.min(),best_omission=omit.max()))
    csv(run.ROOT/"episodes.csv",rows)
    csv(run.ROOT/"episode_summary.csv",summary)
    print(pd.DataFrame(summary).query("scale=='z' and model=='hybrid'").round(4).to_string(index=False))


if __name__=="__main__":
    main()
