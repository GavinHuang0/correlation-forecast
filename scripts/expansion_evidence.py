"""Score the training-only expansion on the fixed 30-stock forecast dates."""
from __future__ import annotations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import forecast_evidence as ev, industry_forecasts as ind
from scripts.forecast_transfer import INDEX, ROOT, OUT, common, csv
from scripts.industry_evidence import segments as industry_segments

DEST = ROOT / "expansion/evidence"
DATA = OUT / "expansion/final"
MODELS = ("pooled", "partial", "separate")
FITTED = ("6", "8a", "8b", "10", "10fixed")
WIDTHS = ("6", "8", "8a", "8b", "10")
NAMES = [m+"_"+w for m in MODELS for w in FITTED]


def attach_references(d, prior, control, target):
    """Verify original labels, dates, membership, protected outputs and width-six controls."""
    dates = 501 if target.startswith("t1") else 485
    if (not d.target.eq(target).all() or d.duplicated(INDEX).any()
            or len(d) != 30*dates or not d.groupby("forecast_date").stock.nunique().eq(30).all()
            or tuple(d.fold.unique()) != tuple(ind.WINDOWS)
            or d.end_date.max() > pd.Timestamp("2026-06-30")):
        raise ValueError("Changed forecast sample")
    keys = ind.META + ["jump", "session"]
    for ref in (prior, control):
        pd.testing.assert_frame_equal(d[keys], ref[keys], check_dtype=False,
                                      check_exact=False, atol=1e-12, rtol=0)
    for prefix in ("base_", ""):
        np.testing.assert_allclose(d[[prefix+m+"_6" for m in MODELS]],
                                   control[[prefix+m+"_all" for m in MODELS]], rtol=0, atol=1e-10)
    for w in FITTED:
        blend = .75*d["base_pooled_"+w] + .25*d["base_separate_"+w]
        np.testing.assert_allclose(d["base_partial_"+w], blend, rtol=0, atol=1e-10)
    p = d.copy()
    for prefix, raw in (("base_", "raw_"), ("", "")):
        local = "partial_local" if target.startswith("t1") else "partial"
        p[prefix+"industry_tuned"] = prior[raw+local]
    protected = p.loc[p.extended, [*NAMES, "industry_tuned"]]
    if not protected.eq(prior.loc[p.extended, "pooled"], axis=0).all().all():
        raise ValueError("Changed earnings protection")
    return p


def comparisons():
    for m in MODELS:
        yield "fixed", m+"_10fixed", m+"_6"
        yield "tuning", m+"_10", m+"_10fixed"
        for w in WIDTHS:
            model = m+"_"+w
            if w != "6":
                family = "width" if w in ("8", "10") else "composition"
                yield family, model, m+"_6"
            if w == "10":
                yield "increment", model, m+"_8"
            if m != "partial" and w in ("8","10"):
                yield "vs_blend", model, "partial_6"
            yield "prior", model, "industry_tuned"
    for w in WIDTHS:
        for m, r in (("partial", "pooled"), ("separate", "pooled"), ("partial", "separate")):
            yield "pooling", m+"_"+w, r+"_"+w


def metrics(d, stage, scale):
    """Compute losses row by row before averaging the complementary eight-stock designs."""
    prefix = "base_" if stage == "base" else ""
    names = [*NAMES, "industry_tuned"]
    pred = d[[prefix+n for n in names]].set_axis(names, axis=1)
    err = (pred.sub(d.actual_fisher_z, axis=0) if scale == "z"
           else np.tanh(pred).sub(d.actual_correlation, axis=0))
    if not np.isfinite(pred).all().all() or not np.isfinite(err).all().all():
        raise ValueError("Missing or nonfinite prediction or label")
    bias, mae, mse = err.copy(), err.abs(), err.pow(2)
    for frame in (bias, mae, mse):
        for m in MODELS:
            frame[m+"_8"] = (frame[m+"_8a"] + frame[m+"_8b"])*.5
    summary = pd.DataFrame(dict(model=mse.columns, mse=mse.mean().values,
                                rmse=np.sqrt(mse.mean().values), bias=bias.mean().values,
                                mae=mae.mean().values))
    return mse, summary


def segments(d):
    yield from industry_segments(d)
    yield "earnings", "event", d.event
    yield "earnings", "post", d.post
    for stock in sorted(d.stock.unique()):
        yield "stock", stock, d.stock.eq(stock)


def evidence(d, loss):
    """Resample consecutive forecast origins jointly for every stock and candidate."""
    family, model, ref = zip(*comparisons())
    a, b = loss.columns.get_indexer(model), loss.columns.get_indexer(ref)
    if min(a.min(), b.min()) < 0:
        raise ValueError("Missing comparison column")

    def gain(v):
        return 100*(1-v[..., a]/v[..., b])

    daily = loss.groupby([d.fold, d.forecast_date]).sum()
    sizes = tuple(daily.groupby(level=0).size())
    x = daily.to_numpy()
    draws = gain(ev.weights(sizes) @ x)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    lo20, hi20 = np.quantile(gain(ev.weights(sizes, 20) @ x), [.025, .975], axis=0)
    halves = daily.groupby(level=0).sum()
    fg = gain(halves.to_numpy())
    means = loss.mean().to_numpy()
    scores = pd.DataFrame(dict(family=family, model=model, reference=ref,
        gain=gain(means), mse=means[a], ref_mse=means[b], lo=lo, hi=hi, lo20=lo20, hi20=hi20,
        wins=(fg > 1e-9).sum(0),
        stocks_better=(gain(loss.groupby(d.stock).sum().to_numpy()) > 1e-9).sum(0),
        sectors_better=(gain(loss.groupby(d.sector).sum().to_numpy()) > 1e-9).sum(0),
        **dict(zip(halves.index, fg))))
    # Compare 8 and 10 versus 6 together within the same estimator, target, stage and scale.
    scores["sim_lo"], scores["sim_hi"] = np.nan, np.nan
    for _, idx in scores[scores.family.eq("width")].groupby("reference").groups.items():
        left, right = ev.simultaneous(scores.loc[idx, "gain"].to_numpy(), draws[:, idx])
        scores.loc[idx, "sim_lo"] = left
        scores.loc[idx, "sim_hi"] = right
    # Bonferroni interval across four forecasts for each fixed comparison, stage and scale.
    # Resampling calendars need not coincide between the two forecast horizons.
    tail = .025 / len(ind.TARGETS)
    scores["four_lo"], scores["four_hi"] = np.quantile(draws, [tail, 1-tail], axis=0)
    detail = []
    for group, value, mask in segments(d):
        if not mask.any():
            continue
        avg = loss.loc[mask].mean().to_numpy()
        detail.append(pd.DataFrame(dict(group=group, value=value, rows=int(mask.sum()),
            dates=d.forecast_date[mask].nunique(), family=family, model=model, reference=ref,
            gain=gain(avg), mse=avg[a], ref_mse=avg[b])))
    return scores, pd.concat(detail, ignore_index=True)


def run():
    files, checks = {}, {}
    output = {"metrics": [], "scores": [], "segments": []}
    for t in ind.TARGETS:
        paths = (DATA/f"{t}.parquet", ind.DATA/f"{t}.parquet", OUT/f"learning/final/{t}.parquet")
        for path in paths:
            files[path.as_posix()] = common.sha256_file(path)
        frames = [pd.read_parquet(path).sort_values(INDEX).reset_index(drop=True) for path in paths]
        d = attach_references(*frames, t)
        checks[t] = dict(rows=len(d), dates=d.forecast_date.nunique(), protected=int(d.extended.sum()))
        for stage in ("base", "final"):
            for scale in ("z", "rho"):
                loss, stats = metrics(d, stage, scale)
                scores, detail = evidence(d, loss)
                np.testing.assert_allclose(detail.loc[detail.group.eq("all"), "gain"], scores.gain)
                for name, frame in (("metrics", stats), ("scores", scores), ("segments", detail)):
                    output[name].append(frame.assign(target=t, stage=stage, scale=scale))
    for name, tables in output.items():
        table = pd.concat(tables, ignore_index=True)
        csv(DEST/(name+".csv"), table)
        if name == "scores":
            main = table[table.family.eq("width") & table.scale.eq("z") & table.model.str.endswith("_10")]
            print(main[["target", "stage", "model", "gain", "lo", "hi", "wins", "stocks_better"]]
                  .round(3).to_string(index=False))
    common.atomic_json(DEST/"audit.json", dict(files=files, checks=checks))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
