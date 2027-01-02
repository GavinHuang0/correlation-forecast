"""Reconcile the 5H score, stress, control and follow-up tables and record their inputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import news5h_check as check, news5h_eval as run
from scripts.forecast_transfer import common
from scripts.news5h_stress import EPISODES


def table(name):
    return pd.read_csv(run.ROOT / (name + ".csv"))


def reconcile(data, ref, cols, left="gain", right="gain"):
    if data.empty or set(data.target) != set(run.g.frozen.CHOICES):
        raise ValueError("Incomplete target coverage")
    expected = ref.set_index(cols)[right]
    if not expected.index.is_unique:
        raise ValueError("Ambiguous reference")
    values = expected.reindex(data.set_index(cols).index)
    np.testing.assert_allclose(data[left], values, atol=1.e-8, rtol=0, equal_nan=False)


def cross_checks():
    keys = ["target", "model", "scale"]
    scores = table("scores").query("family == 'v1' and sample == 'all'")
    parts = table("segments")
    reconcile(scores, parts[parts.part == "all"], keys)
    episodes = table("episode_summary")
    for fit, part in (("all", "jump"), ("omit_spring", "jump_ex_spring")):
        results = episodes[episodes.fit == fit]
        segments = parts[parts.part == part]
        reconcile(results, segments, keys)
        reconcile(results, segments, keys, "starts", "dates")
    controls = table("placebo_summary")
    controls["model"] = controls.tag + "_" + controls.model
    reconcile(controls, parts, keys + ["part"], "aligned")
    if not controls.n.eq(np.where(controls.control == "past", 50, 5)).all():
        raise ValueError("Unexpected placebo count")
    reconcile(table("rotations").query("positions == 0"), scores, keys)
    reconcile(table("omissions").query("screen == 'all'"), parts, keys + ["part"])
    attribution = table("attribution").query("reference == 'v1'").copy()
    attribution["part"] = attribution.period.replace({"no_spring": "ex_spring"})
    group = keys + ["part"]
    sums = attribution.groupby(group, as_index=False).gain_pp.sum()
    reconcile(sums, parts, group, "gain_pp")


def main():
    _, sets = run.inputs()
    checks = check.main()
    expected = sum(map(len, run.comparisons(sets).values())) * 4 * 2
    if (sum(t["rows"] for t in checks) != 59160 or sum(t["protected"] for t in checks) != 8744
            or any(t["scores"] != expected for t in checks)):
        raise ValueError("Unexpected experiment size")
    cross_checks()
    inputs = run.ROOT / "inputs.json"
    paths = {Path(p) for p in json.loads(inputs.read_bytes())["files"]}
    paths.update([inputs, run.OUT / "predictions.parquet", run.g.SELECTION, run.g.frozen.MANIFEST,
                  EPISODES, EPISODES.parent / "audit.json"])
    for target in run.g.frozen.CHOICES:
        run.g.panel(target)
        paths.update([run.g.LABELS / f"{target}.parquet", run.g.frozen.DATA / f"{target}.csv"])
    paths.update(Path("scripts") / f"{name}.py" for name in [
        "news5g_eval", "forecast_evidence", "selection_benchmark", "earnings_persistence_analysis",
        "news5g_attribution", "news5g_episodes", "forecast_transfer"])
    paths.update(Path("scripts").glob("news5h*.py"))
    paths.update(Path("tests").glob("test_news5h*.py"))
    paths.update(run.ROOT.glob("*.md"))
    paths.update(run.ROOT.glob("*.csv"))
    files = {p.as_posix(): common.sha256_file(p) for p in sorted(paths)}
    common.atomic_json(run.ROOT / "verification.json", dict(checks=checks, files=files))
    print("Reconciled score and diagnostic tables. Recorded", len(files), "file hashes.")


if __name__ == "__main__":
    main()
