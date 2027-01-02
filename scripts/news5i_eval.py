"""5I. Reassign publication and filing proxies to cutoffs, preserving the 5H grids."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import news5h_eval as e, news5h_features as h, news5h_stress as stress
from scripts import news5_filings as filings, news5_coverage as cov
from scripts.forecast_transfer import common, csv
from scripts.news5i_pages import ROOT, OUT

DAY, KEY = h.DAY, h.KEY
CITI = "0001104659-24-079431"


def roll(a, links, dates, minutes):
    """Constant delay preserves the 72-hour duplicate order. Reassign surviving links by ID."""
    if minutes < 0 or a.article_id.duplicated().any():
        raise ValueError("Invalid scenario")
    d = a.copy()
    when = d.publication + pd.Timedelta(minutes=minutes)
    d[DAY] = cov.dates_for(when, dates)
    if (d[DAY] < a[DAY]).any():
        raise ValueError("Earlier assignment")
    moved = d[DAY].ne(a[DAY])
    end = d[DAY].isna()
    shifted = dict(excerpts=d.extract_id.nunique(), shifted=d.loc[moved,"extract_id"].nunique(),
                   beyond=d.loc[end,"extract_id"].nunique())
    d = d.loc[~end].copy()
    x = links.loc[links.article_id.isin(d.article_id)].copy()
    x[DAY] = x.article_id.map(d.set_index("article_id")[DAY])
    return d, x, shifted


def sec_series(grid):
    """Acceptance plus processing allowance, only non-results originals with stated offsets."""
    raw, _ = filings.load()
    # The filing body itself lists Item 2.02 although this accession's header omits it.
    fix = raw.accession_no.eq(CITI)
    if fix.sum() != 1 or raw.loc[fix,"items_raw"].iat[0] != "9.01":
        raise ValueError("Revisit Citi filing")
    raw.loc[fix, "items_raw"] = "2.02,9.01"
    dates, closes = filings.calendar()
    flags = pd.read_parquet(h.g.FILINGS, columns=[DAY, "stock", "scheduled"])
    observations = []
    for delay in (30, 60):
        events = filings.assign(raw, dates, closes, delay=delay, exact=True)
        panel = filings.add_flags(flags, events)
        f = h.g.filings(grid, panel)
        # Report date is available on the filing, not a proxy for the time the event became public.
        current = events.loc[events.other & events.report_lag.eq(0), [DAY,"stock"]]
        recent = pd.MultiIndex.from_frame(grid[[DAY,"stock"]]).isin(pd.MultiIndex.from_frame(current))
        f["filing_same_date"] = f.filing_broad * recent
        observations.append(dict(minutes=delay, records=len(events), **f.sum().astype(int).to_dict()))
        yield delay, f
    csv(ROOT/"filing_counts.csv",observations)


def build():
    reference, spec = e.inputs()
    grid, raw, x, exclude, info, paths = h.sources()
    pd.testing.assert_frame_equal(grid[KEY], reference[KEY])
    a = h.screen(raw, exclude)
    dates = pd.DatetimeIndex(grid[DAY].unique())
    # Keep the original issuer mask fixed for matched descriptive segments.
    logs, values, designs, original = [], [grid, reference[["direct_level_issuer"]]], {}, {}
    primary = ["combined", "industry"]
    before = None
    for delay in (0, 60, 120):
        articles, links, shifted = roll(a, x, dates, delay)
        for tag in h.PRIMARY:
            d, summary = h.design(grid, articles, links, tag, info)
            if tag == "direct":
                visible = d.level_issuer.gt(0)
                if before is None:
                    before = visible
                logs.append(dict(minutes=delay, **shifted, issuer_days=summary["issuer_days"],
                       lost=int((before & ~visible).sum()), gained=int((~before & visible).sum())))
            for name in primary:
                src = tag + "_" + name
                cols = [k.removeprefix(tag + "_") for k in spec[src]]
                label = f"m{delay}_{src}"
                designs[label] = d[cols]
                if delay == 0:
                    original[label] = src
                    np.testing.assert_allclose(d[cols], reference[spec[src]], rtol=0, atol=1e-12)
    for delay, blocks in sec_series(grid):
        for col in blocks:
            designs[f"m{delay}_{col}"] = blocks[[col]]
    sets, pairs = {}, {"v1": [], "timing": [], "alignment": []}
    first = {}
    for name, data in designs.items():
        current = data.add_prefix(name + "_")
        lag = current.shift(30, fill_value=0.).add_prefix("lag_")
        order = np.arange(len(grid)).reshape(-1,5,6)
        axis = 1 if name.endswith("_industry") else 2
        rotated = current.iloc[np.roll(order, 1, axis=axis).ravel()].reset_index(drop=True).add_prefix("rotate_")
        values.extend([current, lag, rotated])
        sets[name] = list(current)
        sets[name+"_lag"] = list(lag)
        sets[name+"_joint"] = list(current)+list(lag)
        sets[name+"_wrong"] = list(rotated)
        sets[name+"_joint_wrong"] = list(rotated)+list(lag)
        pairs["timing"] += [(name,name+"_lag"),(name+"_joint",name+"_lag")]
        pairs["alignment"] += [(name,name+"_wrong"),(name+"_joint",name+"_joint_wrong")]
        if name in original:
            base = original[name]
            first[name] = base
            for ext in ["_lag","_joint"]:
                first[name+ext] = base.removesuffix("_combined")+ext
    pairs["v1"] = [(k,"v1") for k in sets]
    panel = pd.concat(values, axis=1)
    if not panel.columns.is_unique or not np.isfinite(panel.drop(columns=KEY).to_numpy()).all():
        raise ValueError("Invalid feature panel")
    csv(ROOT/"rolls.csv", logs)
    common.atomic_parquet(OUT/"timing.parquet",panel)
    common.atomic_json(OUT/"designs.json",sets)
    return panel,sets,pairs,first,paths


def evaluate():
    x, sets, pairs, first, paths = build()
    anchors = pd.read_parquet(e.OUT/"predictions.parquet",columns=e.g.frozen.KEY + list(first.values()))
    episode_source = stress.EPISODES
    if common.sha256_file(episode_source) != json.loads((episode_source.parent/"audit.json").read_bytes())["files"][episode_source.as_posix()]:
        raise ValueError("Changed jump markers")
    events = pd.read_csv(episode_source,parse_dates=["first","last_start","last_end"])
    events = events.query("model == 'registered' and scale == 'z'")
    blocks, panel = {}, []
    for target in e.g.frozen.CHOICES:
        pred, tables = e.run_target(target,x,sets,pairs)
        truth = anchors.loc[anchors.target.eq(target)].reset_index(drop=True)
        pd.testing.assert_frame_equal(truth[e.g.frozen.KEY],pred[e.g.frozen.KEY])
        np.testing.assert_allclose(truth[list(first.values())],pred[list(first)],atol=1.e-12,rtol=0)
        p = e.g.panel(target)
        stress.validate(p,pred,list(sets))
        _, tables["jumps"] = stress.episode_scores(p,pred,events[events.target==target],list(sets))
        for name, d in tables.items():
            blocks.setdefault(name, []).append(d)
        panel.append(pred)
    result = pd.concat(panel, ignore_index=True)
    if len(result) != 59160 or result.protected.sum() != 8744 or result.duplicated(e.g.frozen.KEY).any():
        raise ValueError("Timing grid changed")
    common.atomic_parquet(OUT/"predictions.parquet",result)
    for name,data in blocks.items():
        csv(ROOT/(name+".csv"),pd.concat(data,ignore_index=True))
    paths += [e.OUT/"predictions.parquet", e.ROOT/"inputs.json",e.g.SELECTION, episode_source,
              filings.cal.CAL, ROOT/"PLAN.md"] + filings.fetch.obtain()
    paths += [e.g.LABELS/(target+".parquet") for target in e.g.frozen.CHOICES]
    paths += [e.g.frozen.DATA/(target+".csv") for target in e.g.frozen.CHOICES]
    paths += [OUT/file for file in ("timing.parquet","predictions.parquet","designs.json")]
    paths += [Path("scripts")/(name+".py") for name in ("news5i_eval","news5h_eval","news5h_features",
              "news5h_stress","news5h_breadth","news5g_eval","news5g_features","news5_filings",
              "news5_coverage","forecast_evidence","selection_benchmark","earnings_persistence_analysis")]
    paths += [ROOT/(name+".csv") for name in [*blocks,"rolls","filing_counts"]]
    common.atomic_json(ROOT/"evaluation.json",dict(files={p.as_posix():common.sha256_file(p) for p in paths},
                       reproduced=first,models=len(sets)))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
