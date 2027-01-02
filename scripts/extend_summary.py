"""Final 1F.2 comparisons with the six semiconductor forecasts held constant in each pair."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.extend_replay import OUT, ROOT, SEMI, csv, ind, primary
from scripts.extend_evidence import score_table


def summarize(t, full):
    wide = "fixed" if t.startswith("t1") else "wide"
    original = primary(t)
    # These are combinations of completed forecasts. No further fitting or cross-sector adjustment.
    arms = {"unchanged": "control_" + original, "full_original": "control_" + wide,
            "full_extended": "hold_" + wide, "current_extended": "hold_" + original}
    cases = [("full_extended", "full_original"), ("full_extended", "unchanged"),
             ("current_extended", "unchanged")]
    frame = full.copy()
    semi = frame.sector.eq(SEMI)
    for name, col in arms.items():
        frame[name] = frame[col].where(~semi, frame[arms["unchanged"]])
        np.testing.assert_array_equal(frame.loc[semi, name], frame.loc[semi, "unchanged"])
        np.testing.assert_array_equal(frame.loc[frame.extended, name], frame.loc[frame.extended, "unchanged"])
    for scope, subset in (("all", frame), ("other4", frame.loc[~semi])):
        scores, metrics = score_table(subset, {"policies": cases}, "final")
        mse = metrics.set_index(["scale", "model"]).rmse.pow(2)
        for key in ("model", "reference"):
            scores[key + "_mse"] = mse.loc[list(zip(scores.scale, scores[key]))].to_numpy()
        np.testing.assert_allclose(scores.gain, 100*(1-scores.model_mse/scores.reference_mse), atol=1e-9)
        yield scores.assign(scope=scope)


def main():
    tables = []
    for t in ind.TARGETS:
        data = pd.read_parquet(OUT / f"final/{t}.parquet")
        tables.extend(summarize(t, data))
    result = pd.concat(tables, ignore_index=True)
    csv(ROOT / "evidence/policies.csv", result)
    show = result.loc[(result.scale == "z") & (result.scope == "all")]
    print(show[["target","model","reference","gain","lo","hi","wins"]].round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
