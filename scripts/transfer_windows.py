"""Separate lag-by-lag diagnostics with identical earnings and intercept controls."""
from threadpoolctl import threadpool_limits
import pandas as pd

from scripts.forecast_transfer import TARGETS, ROOT, KEYS, csv, hist, core
from scripts.forecast_evidence import cal, evaluate


def main():
    history = pd.read_parquet(hist.OUTPUT)
    results = []
    for t in TARGETS:
        df, x = cal.features(t)
        reference = t.split("_")[1]
        reg = hist.rth_names(reference)
        night = hist.overnight_names(reference)[:-2]
        frame = df[KEYS].merge(history, on=KEYS, how="left", validate="1:1")
        if frame[reg+night].isna().any().any():
            raise ValueError("Incomplete lag histories on the calibration period")
        _, variants = cal._design(cal.HORIZONS[t])
        arms = {"offset": variants["level"]}
        for col in reg + night:
            x[col] = core.correlation_to_fisher(frame[col]) - df.active
            arms[col] = arms["offset"] + [col]
        arms["all_regular"] = arms["offset"] + reg
        arms["all_night"] = arms["offset"] + night
        pred = cal._fit(df, x, df[["active"]], arms)
        p = pd.concat([df.loc[pred.index, [*cal.KEYS, "target", *cal.LABELS]], pred], axis=1)
        pairs = [("active_"+k, "active_offset") for k in arms if k != "offset"]
        results.append(evaluate(p, {"gap": pairs})[0])
    csv(ROOT/"transfer/windows.csv", pd.concat(results, ignore_index=True))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
