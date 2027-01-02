"""Secondary check: include the additions in only one part of the 75/25 blend."""
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import weight_replay as replay, forecast_evidence as ev, industry_forecasts as ind
from scripts.weight_fit import DATA, DEST, ex, GRID, common, csv


def run():
    tags = list(GRID)[1:]
    paths = []
    for t in ind.TARGETS:
        path = DATA/f"uniform/base/{t}.parquet"
        d = pd.read_parquet(path)
        out = d[[*ex.ft.INDEX,"target",*ex.ft.LABELS]].copy()
        for tag in tags:
            out["partial_local_"+tag] = .75*d.pooled_w0+.25*d["separate_"+tag]
            out["partial_pool_"+tag] = .75*d["pooled_"+tag]+.25*d.separate_w0
        base = DATA/f"branch/base/{t}.parquet"
        common.atomic_parquet(base,out)
        paths.extend([path,base])
    replay.run("branch")
    scores,metrics = [],[]
    for t in ind.TARGETS:
        origins = [DATA/mode/f"final/{t}.parquet" for mode in ("branch","uniform")]
        paths.extend(origins)
        d,previous = [pd.read_parquet(path) for path in origins]
        pd.testing.assert_frame_equal(d[ind.META],previous[ind.META])
        d["control"] = previous.partial_w0
        groups = {}
        for branch in ("local","pool"):
            for tag in tags:
                d["both_"+tag] = previous["partial_"+tag]
            names = ["partial_"+branch+"_"+tag for tag in tags]
            groups[branch] = [(m,"control") for m in names]
            groups[branch+"_vs_both"] = list(zip(names,["both_"+tag for tag in tags]))
        evidence,summary = ev.evaluate(d,groups)
        metrics.append(summary)
        scores.append(evidence)
    csv(DEST/"branch/metrics.csv",pd.concat(metrics,ignore_index=True))
    csv(DEST/"branch/scores.csv",pd.concat(scores,ignore_index=True))
    common.atomic_json(DEST/"branch/audit.json",dict(files={p.as_posix():common.sha256_file(p) for p in paths}))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
