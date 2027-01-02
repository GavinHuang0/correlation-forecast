"""Verify timing study dependencies and reconcile both the source and score tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.news5i_eval import OUT, ROOT, common, e


def scores(prefix, data, n):
    table = pd.read_csv(ROOT/(prefix+"scores.csv"))
    segments = pd.read_csv(ROOT/(prefix+"segments.csv"))
    forecasts = pd.read_parquet(OUT/(data+".parquet"))
    if (len(forecasts)!=59160 or forecasts.protected.sum()!=8744 or forecasts.duplicated(e.g.frozen.KEY).any()
            or table.duplicated(["target","sample","scale","family","model","reference"]).any()):
        raise ValueError("Unexpected forecast grid")
    subset = table.query("family=='v1' and sample=='all'")
    if len(subset)!=n*8 or set(subset.target)!=set(e.g.frozen.CHOICES):
        raise ValueError("Incomplete experiment")
    index = ["target","model","scale"]
    reference = segments.query("part=='all'").set_index(index)
    selected = subset.set_index(index)
    np.testing.assert_allclose(selected.gain,reference.loc[selected.index,"gain"],atol=1.e-8,rtol=0)
    for target in e.g.frozen.CHOICES:
        panel = e.g.panel(target)
        f = forecasts.loc[forecasts.target.eq(target)].reset_index(drop=True)
        np.testing.assert_array_equal(f.v1,panel.benchmark_z)
        pd.testing.assert_frame_equal(f[e.g.frozen.KEY],panel[e.g.frozen.KEY])
        keys = subset.model.unique()
        if not f.loc[f.protected,keys].eq(f.v1[f.protected],axis=0).all().all():
            raise ValueError("Changed earnings forecast")
    return len(table)


def main():
    checks = {"timing":scores("","predictions",90),"regimes":scores("regime_","regimes",78),
              "interactions":scores("price_","prices",19)}
    for name in ["pages","evaluation","price","regime","vendors/audit","disclosures/audit"]:
        files = json.loads((ROOT/(name+".json")).read_bytes())["files"]
        for path, sig in files.items():
            if common.sha256_file(Path(path))!=sig:
                raise ValueError("Changed input "+path)
    snaps = pd.concat([pd.read_csv(ROOT/"snapshots"/(p+"replay.csv")) for p in ("","random_","near_")])
    exact = snaps[snaps.exact.eq(1)]
    combined = pd.read_csv(ROOT/"clocks.csv").sum(numeric_only=True)
    if (len(exact),exact.headline.sum(),(exact.headline*exact.description).sum())!=(21,18,1):
        raise ValueError("Changed snapshot evidence")
    if (combined.queries,combined.matched,combined.post_cutoff_update)!=(64,52,3):
        raise ValueError("Changed publisher checks")
    paths = [p for p in ROOT.rglob("*") if p.is_file() and p.name!="verification.json"]
    paths += list(Path("scripts").glob("news5i*.py"))+list(Path("tests").glob("test_news5i*.py"))
    paths += [Path("scripts/news5h_check.py"),Path("scripts/news5_filing_fetch.py"),
              Path("scripts/news5g_episodes.py"),Path("scripts/news5g_attribution.py")]
    common.atomic_json(ROOT/"verification.json",dict(comparisons=checks,
                       files={p.as_posix():common.sha256_file(p) for p in sorted(paths)}))
    print(sum(checks.values()),"paired comparisons,",len(paths),"hashed files")


if __name__=="__main__":
    main()
