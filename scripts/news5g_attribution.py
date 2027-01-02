"""Diagnose where the 5G corrections add or lose value without changing a fit."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import news5g_eval as run
from scripts.forecast_transfer import csv


def split(p, delta):
    """Orthogonal projections on eligible rows within each day, zeros elsewhere."""
    if delta.loc[p.protected].ne(0.).any().any():
        raise ValueError("Changed protected predictions")
    valid = delta.mask(p.protected, axis=0)
    daily = valid.groupby(p.forecast_date).transform("mean").mask(p.protected, 0., axis=0)
    sector = valid.groupby([p.forecast_date, p.sector]).transform("mean").mask(p.protected, 0., axis=0)
    return {"market": daily, "industry": sector-daily, "stock": delta-sector}


def breakdown(p, forecasts, models, reference, scale):
    """Contributions are percentage points of reference loss on each reported slice."""
    y = p.actual_fisher_z if scale=="z" else p.actual_correlation
    pred = forecasts if scale=="z" else np.tanh(forecasts)
    residual = y - pred[reference]
    delta = pred[models].sub(pred[reference], axis=0)
    parts = split(p, delta)
    keys = [p.fold, p.forecast_date]
    loss = residual.pow(2).groupby(keys).sum()
    sums, cost = {}, {}
    for label, part in parts.items():
        cost[label] = part.pow(2).groupby(keys).sum()
        sums[label] = 2 * part.mul(residual,axis=0).groupby(keys).sum() - cost[label]
    joint = (2*delta.mul(residual,axis=0) - delta.pow(2)).groupby(keys).sum()
    np.testing.assert_allclose(sum(sums.values()), joint, atol=1e-12)
    np.testing.assert_allclose(sum(cost.values()), delta.pow(2).groupby(keys).sum(), atol=1e-12)
    jump = p.groupby(keys).jump.first().to_numpy()
    spring = run.spring(p).groupby(keys).any().to_numpy()
    base = {"all":np.ones(len(loss),dtype=bool),"jump":jump,"nonjump":~jump,"no_spring":~spring}
    boot = run.evidence.weights(tuple(p.groupby("fold").forecast_date.nunique()))
    draws = boot @ loss.to_numpy()
    result = []
    for name, net in sums.items():
        lo, hi = np.quantile(100*(boot @ net.to_numpy())/draws[:,None], [.025,.975], axis=0)
        for period, mask in base.items():
            denom = loss[mask].sum()
            gain = 100*net.loc[mask].sum().to_numpy()/denom
            penalty = 100*cost[name].loc[mask].sum().to_numpy()/denom
            result.append(pd.DataFrame(dict(target=p.target.iloc[0],model=models,reference=reference,
                scale=scale,period=period,level=name,dates=mask.sum(),gain_pp=gain,
                alignment_pp=gain+penalty,size_cost_pp=penalty,
                lo=lo if period=="all" else np.nan,hi=hi if period=="all" else np.nan)))
    return pd.concat(result,ignore_index=True)


def main():
    predictions = pd.read_parquet(run.OUT/"eval_predictions.parquet")
    pairs = [("v1",["raw","issuer","peer","market","legacy_w17","timing","timing_all","w17_event",
                    "words","emb","qwen","relevance","event_all","hybrid","wrong","delay","shuffled",
                    "filing_broad","filing_overnight"]),
             ("timing",["words","emb","qwen","relevance","event_all","hybrid"]),
             ("w17_event",["qwen_event","emb_event","words_event"])]
    records = []
    for target in run.frozen.CHOICES:
        p = run.panel(target)
        pred = predictions[predictions.target.eq(target)].reset_index(drop=True)
        pd.testing.assert_frame_equal(p[run.frozen.KEY],pred[run.frozen.KEY])
        for ref, names in pairs:
            models = [k for k in names if k in pred]
            if not models or ref not in pred:
                continue
            for scale in ("z","rho"):
                records.append(breakdown(p,pred[[ref,*models]],models,ref,scale))
    d = pd.concat(records,ignore_index=True)
    csv(run.ROOT/"attribution.csv",d)
    print("Attributed",len(d),"component comparisons")


if __name__=="__main__":
    with threadpool_limits(limits=1):main()
