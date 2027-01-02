"""5H.4. Test one filing and premarket price interaction against matched controls."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.news5i_eval import ROOT, OUT, KEY, e, stress, common, csv
from scripts import news5h_check as check


def build(d, sets, prices):
    base = d[KEY+["direct_level_issuer"]].copy()
    predictors = ["x_peer","s_disp","m_abs"]
    if prices.m_abs.isna().any() or not d[KEY].equals(prices[KEY]):
        raise ValueError("Unmatched overnight data")
    for field in predictors:
        base[field] = prices[field].fillna(0.)
    for field in ("x_peer","s_disp"):
        base[field+"_missing"] = prices[field].isna().astype(float)
    predictors += ["x_peer_missing","s_disp_missing"]
    models = {"prices":predictors}
    pairs = {"interaction":[],"controls":[],"alignment":[]}
    for delay in (30,60):
        prefix = f"m{delay}_"
        key = prefix+"filing_same_date"
        current, lag = sets[key+"_joint"]
        base[current] = d[current]
        base[lag] = d[lag]
        common_cols = predictors + [current, lag]
        models[prefix+"filings"] = [current,lag]
        models[prefix+"additive"] = common_cols
        name = prefix+"interaction"
        for k in range(6):
            col = prefix+"peer_"+str(k)
            flag = np.roll(d[current].to_numpy().reshape(-1,5,6),k,axis=2).ravel()
            base[col] = flag*base.x_peer
            model = name if k == 0 else prefix+"rotation"+str(k)
            models[model] = common_cols+[col]
            if k:
                pairs["alignment"].append((name,model))
        base[prefix+"late"] = base[lag]*base.x_peer
        models[prefix+"delayed"] = common_cols+[prefix+"late"]
        pairs["interaction"].append((name,prefix+"additive"))
        for alt in ["prices",prefix+"filings",prefix+"delayed"]:
            pairs["controls"].append((name,alt))
    pairs["v1"] = [(m,"v1") for m in models]
    return base,models,pairs


def main():
    prior = ROOT/"evaluation.json"
    expected = json.loads(prior.read_bytes())["files"]
    inputs = OUT.parents[1]/"shocks/features"
    audit = ROOT.parents[1]/"shocks/features/audit.json"
    expected.update(json.loads(audit.read_bytes())["files"])
    paths = [inputs/"market.parquet",inputs/"stocks.parquet",OUT/"timing.parquet",
             OUT/"designs.json",OUT/"predictions.parquet"]
    for path in paths:
        if common.sha256_file(path) != expected[path.as_posix()]:
            raise ValueError("Changed data "+str(path))
    x = pd.read_parquet(OUT/"timing.parquet")
    cfg = json.loads((OUT/"designs.json").read_bytes())
    anchor = pd.read_parquet(OUT/"predictions.parquet")
    quotes = pd.read_parquet(inputs/"stocks.parquet",columns=KEY+["x_peer","s_disp"])
    market = pd.read_parquet(inputs/"market.parquet",columns=["forecast_date","m_abs"])
    price = x[KEY].merge(quotes,on=KEY,how="left",validate="1:1",indicator=True)
    if not price._merge.eq("both").all():
        raise ValueError("Missing price row")
    price = price.merge(market,on="forecast_date",how="left",validate="m:1")
    panel, models, groups = build(x,cfg,price)
    records, preds = [], []
    tables = {"price_scores":[],"price_segments":[]}
    for target in e.g.frozen.CHOICES:
        pred,output = e.run_target(target,panel,models,groups)
        p, pos, keep = e.target_grid(x,target)
        stress.validate(p,pred,list(models))
        previous = anchor[anchor.target.eq(target)].reset_index(drop=True)
        first = output["fits"].query("ready and not refit").first_test.min()
        eligible = p.forecast_date.ge(first) & ~p.protected
        for delay in (30,60):
            name = f"m{delay}_"
            flag = name+"filing_same_date"
            for prefix in ("",stress.REFIT):
                np.testing.assert_allclose(pred[prefix+name+"filings"],previous[prefix+flag+"_joint"],
                                          equal_nan=True,atol=1.e-12,rtol=0)
            news = x[cfg[flag][0]].to_numpy()[pos]>0
            use = eligible & news & price.x_peer.notna().to_numpy()[pos]
            records.append(dict(target=target,minutes=delay,active_exposed=int((eligible&news).sum()),
                                valid_price=int(use.sum()),dates=p.forecast_date[use].nunique()))
        data = pd.concat([pred,p[["actual_fisher_z","actual_correlation"]]],axis=1)
        for sample,scores in output["scores"].groupby("sample"):
            mask = {"all":p.jump.notna(),"refit_ex_spring":~e.g.spring(p),
                    "active":p.forecast_date.ge(first),"after_march":p.forecast_date.ge("2026-04-01")}[sample]
            check.loss_check(data,scores,list(models),mask,stress.REFIT if sample=="refit_ex_spring" else "")
        for name in tables:
            tables[name].append(output[name.removeprefix("price_")])
        preds.append(pred)
    common.atomic_parquet(OUT/"prices.parquet",pd.concat(preds,ignore_index=True))
    csv(ROOT/"price_coverage.csv",records)
    for name,parts in tables.items():
        csv(ROOT/(name+".csv"),pd.concat(parts,ignore_index=True))
    paths += [prior,audit,OUT/"prices.parquet",ROOT/"price_coverage.csv",ROOT/"PRICE_PLAN.md",
              Path("scripts/news5i_prices.py"),ROOT/"price_scores.csv",ROOT/"price_segments.csv"]
    common.atomic_json(ROOT/"price.json",dict(files={p.as_posix():common.sha256_file(p) for p in paths}))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
