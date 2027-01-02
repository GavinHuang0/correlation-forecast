"""Matched forecast errors and temporal diagnostics for 1D."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scripts import forecast_evidence as ev, industry_evidence as ie
from scripts.adapt_fit import ind,ft,ROOT,OUT,MODELS,HISTORY,STATE,INDEX,csv,common
from scripts.adapt_replay import STATIC,ONLINE,CROSS,COMBINE,MORE,BASE


def groups(stage):
    def vs(keys,ref="tuned"):
        return [(k,ref) for k in keys]
    results={"training":vs(HISTORY[1:],"full"), "regime":vs(STATE,"full"),
             "incumbent":vs(MODELS)}
    if stage=="final":
        results.update(memory=vs(STATIC),updating=vs(ONLINE),sensitivity=vs(MORE),
            mechanism=[("online63","frozen63"),("online252","frozen252"),("online63","online_equal"),
                       ("online252","online_equal"),("split","online252"),("accelerate","online252")],
            crossed=vs([k+"_"+m for k in CROSS for m in ("m126","split")]),
            joint=vs([k+"_"+m for k in COMBINE for m in ("online63","online252")]),
            increment=[(k+"_"+m,k) for k in COMBINE for m in ("online63","online252")],
            conditional=[(k+"_"+m,m) for k in COMBINE for m in ("online63","online252")])
    return results


def evaluate(t):
    path=OUT/f"final/{t}.parquet"
    data=pd.read_parquet(path)
    if data.duplicated(INDEX).any() or not data.groupby("forecast_date").stock.nunique().eq(30).all():
        raise ValueError("Test universe changed")
    for stage in ("base","final"):
        g=groups(stage)
        pairs=list(dict.fromkeys(pair for family in g.values() for pair in family))
        keys=sorted({k for pair in pairs for k in pair})
        q=data.copy()
        if stage=="base":
            q[keys]=data[["base_"+name for name in keys]].to_numpy()
        elif not q.loc[q.extended,keys].eq(q.tuned[q.extended],axis=0).all().all():
            raise ValueError("Earnings protection violated")
        scores,summary=ev.evaluate(q,g,stage)
        summary["mse"]=summary.rmse.pow(2)
        seg=ie.subgroup(q,pairs).assign(sample=stage)
        check=seg[seg.group=="all"]
        joined=scores.merge(check,on=["sample","model","reference","scale"],validate="m:1")
        np.testing.assert_allclose(joined.gain_x,joined.gain_y,atol=1e-9,rtol=0)
        scores=scores.merge(check[["model","reference","scale","stocks_better"]],on=["model","reference","scale"],validate="m:1")
        yield scores,summary,seg


def main():
    records=[stage for t in ind.TARGETS for stage in evaluate(t)]
    paths=[OUT/f"final/{t}.parquet" for t in ind.TARGETS]
    for name,tables in zip(("scores","metrics","segments"),zip(*records)):
        table=pd.concat(tables,ignore_index=True)
        path=ROOT/f"evidence/{name}.csv"
        csv(path,table)
        paths.append(path)
        if name=="scores":
            main=table.query("sample=='final' and scale=='z' and reference=='tuned'")
            print(main.pivot(index="model",columns="target",values="gain").round(3).to_string())
    common.atomic_json(ROOT/"evidence/audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in paths}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
