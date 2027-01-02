"""5G. Compare news residual corrections on the four frozen forecast grids."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts import selection_benchmark as frozen
from scripts import forecast_evidence as evidence
from scripts.forecast_transfer import ROOT as RESEARCH, OUT as CACHE, common, csv


ROOT = RESEARCH / "news/forecast"
OUT = CACHE / "news/forecast"
SELECTION = RESEARCH / "selection/panel.json"
LABELS = CACHE / "selection/panel"
DATE = "forecast_date"
KEY = [DATE, "sector", "stock"]
SPRING = ("2025-03-24", "2025-04-11")
WARMUP = 63
CAP = .10
SEED = 5107
CONTROLS = ("delay", "shuffled", "wrong")


def panel(target):
    """Retrieve only outcomes, segment flags and the required benchmark series."""
    source = LABELS / f"{target}.parquet"
    sig = json.loads(SELECTION.read_bytes())["files"][source.as_posix()]
    if common.sha256_file(source) != sig:
        raise ValueError("Changed selection outcomes")
    cols = frozen.KEY + ["end_date", "actual_fisher_z", "actual_correlation", "session",
                         "event", "post", "jump", "extended", "current", "path_lag", frozen.CHOICES[target]]
    p = frozen.attach(pd.read_parquet(source, columns=cols), target)
    p = p.sort_values(KEY).reset_index(drop=True)
    np.testing.assert_array_equal(p.benchmark_z, p[frozen.CHOICES[target]])
    np.testing.assert_array_equal(p.previous_2c_z, p.current)
    np.testing.assert_allclose(np.tanh(p.actual_fisher_z), p.actual_correlation, rtol=0, atol=1.e-12)
    if (p.isna().any().any() or p.duplicated(KEY).any() or not p.groupby(DATE).size().eq(30).all()
            or not p.loc[p.event | p.post, "protected"].all()
            or not p.loc[p.protected, "path_lag"].eq(p.loc[p.protected, "benchmark_z"]).all()):
        raise ValueError("Selection grid or protection mismatch")
    return p


def spring(p):
    """All forecast windows touching the spring 2025 episode."""
    return p[DATE].le(SPRING[1]) & p.end_date.ge(SPRING[0])


def shift(x, y, new):
    """Ridge with no residual intercept. Only training rows determine scaling."""
    mean, sd = x.mean(axis=0), x.std(axis=0)

    def standardize(a):
        scaled = np.divide(a - mean, sd, out=np.zeros_like(a, dtype=float), where=sd > 1.e-9)
        return np.clip(scaled, -5., 5.)

    a, b = standardize(x), standardize(new)
    center = a.mean(axis=0)
    a -= center
    coef = np.linalg.solve(a.T @ a + len(a) * np.eye(a.shape[1]), a.T @ (y - y.mean(axis=0)))
    return (b - center) @ coef


def walk(p, x, *, forecast_x=None, exclude_spring=False, baseline="benchmark_z"):
    """Return unscaled Fisher-z shifts and fit dates. Zero during warmup or protection.

    forecast_x replaces only the predictions' inputs, e.g. a matched source pilot.
    For the spring sensitivity, the caller must also drop spring rows when scoring.
    """
    effects, log = _walk_many(p, x, forecast_x, exclude_spring, [baseline])
    return effects[:, 0], log


def _walk_many(p, x, forecast_x, exclude_spring, baselines):
    """Fit the same design to each benchmark's own residuals."""
    x = np.asarray(x, dtype=float)
    z = x if forecast_x is None else np.asarray(forecast_x, dtype=float)
    if (x.ndim != 2 or not x.shape[1] or len(x) != len(p) or z.shape != x.shape
            or not np.isfinite(x).all() or not np.isfinite(z).all()):
        raise ValueError("Incomplete or mismatched feature panel")
    if (p[[DATE, "end_date", "protected", *baselines, "actual_fisher_z"]].isna().any().any()
            or not p[DATE].is_monotonic_increasing or (p.end_date < p[DATE]).any()):
        raise ValueError("Invalid labels or time order")
    active = ~p.protected.to_numpy()
    trainable = active & (~spring(p).to_numpy() if exclude_spring else True)
    residual = p.actual_fisher_z.to_numpy()[:, None] - p[baselines].to_numpy()
    months = p[DATE].dt.to_period("M")
    dates = p[DATE].to_numpy()
    ends = p.end_date.to_numpy()
    raw = np.zeros_like(residual, dtype=float)
    logs = []
    for period in months.unique():
        use = months.eq(period).to_numpy()
        first = dates[use].min()
        tr = (ends < first) & trainable
        te = use & active
        days = len(np.unique(dates[tr]))
        ready = days >= WARMUP
        if ready and te.any():
            raw[te] = shift(x[tr], residual[tr], z[te])
        logs.append(dict(month=str(period), first_test=pd.Timestamp(first), last_test=pd.Timestamp(dates[use].max()),
                         last_label=pd.Timestamp(ends[tr].max()) if tr.any() else pd.NaT,
                         train_dates=days, train_rows=tr.sum(), eligible=te.sum(), rows=use.sum(),
                         ready=ready, scored=te.sum() if ready else 0))
    if not np.isfinite(raw).all() or np.any(raw[~active]):
        raise ValueError("Invalid or unprotected adjustment")
    return raw, pd.DataFrame(logs)


def placebos(keys, hybrid):
    """Build controls on every t1 date before projecting onto the five-session grid.

    A permutation of all dates could use future articles. Draw one common past
    date with replacement for each morning instead. Both lagged variants have
    an all-zero first morning. Rotate stock identity within each sector for the
    third variant, preserving the shared timing and market-wide inputs.
    """
    keys = keys.reset_index(drop=True)
    if (keys.empty or not keys.sort_values(KEY).equals(keys) or keys.duplicated(KEY).any()
            or len(hybrid) != len(keys)):
        raise ValueError("Expected a sorted and complete panel for placebos")
    n = keys[DATE].nunique()
    size = len(keys) // n
    if len(keys) != n * size or keys[["sector", "stock"]].drop_duplicates().shape[0] != size:
        raise ValueError("Placebo membership differs over time")
    x = np.asarray(hybrid, dtype=float)
    by_date = x.reshape(n, size, x.shape[1])
    delayed = np.zeros_like(by_date)
    shuffled = np.zeros_like(by_date)
    delayed[1:] = by_date[:-1]
    prior = np.random.default_rng(SEED).integers(0, np.arange(1, n))
    shuffled[1:] = by_date[prior]
    rotate = np.arange(len(x))
    for indices in keys.groupby([DATE, "sector"]).indices.values():
        if len(indices) < 2:
            raise ValueError("Cannot rotate a singleton")
        rotate[indices] = np.roll(indices, 1)
    return dict(delay=delayed.reshape(x.shape), shuffled=shuffled.reshape(x.shape), wrong=x[rotate])


def inputs():
    """Check the common 501-date input grid before reading any outcomes."""
    files = [OUT / "features.parquet", OUT / "sets.json"]
    features = pd.read_parquet(files[0]).sort_values(KEY).reset_index(drop=True)
    reference = frozen.load("t1_etf")[KEY].sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(features[KEY], reference, check_dtype=False)
    sets = json.loads(files[1].read_bytes())
    reserved = set(CONTROLS) | {"v1", "path_lag", "previous_2c", *frozen.FIELDS,
                                "jump", "actual_fisher_z", "actual_correlation", "session"}
    if not sets or (set(sets) & reserved) or not features.columns.is_unique:
        raise ValueError("Invalid model name or duplicate column")
    arrays = {}
    for name, cols in sets.items():
        if (not isinstance(cols, list) or not cols or len(set(cols)) != len(cols)
                or set(cols) & reserved):
            raise ValueError("Bad feature list for " + name)
        x = features[cols].to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Incomplete features for " + name)
        arrays[name] = x
    pairs = []
    if (OUT / "pairs.json").exists():
        files.append(OUT / "pairs.json")
        pairs = [tuple(x) for x in json.loads(files[-1].read_bytes())]
        if len(set(pairs)) != len(pairs) or any(a not in sets or b not in sets or a == b for a, b in pairs):
            raise ValueError("Invalid model contrast")
    if "hybrid" in arrays:
        arrays.update(placebos(features[KEY], arrays["hybrid"]))
    return features, arrays, sets, pairs, files


def fit_all(p, arrays):
    """Keep per-model residual fits fixed across the half- and full-size checks."""
    references = {"v1": "benchmark_z", "previous": "previous_2c_z"}
    if p.target.iat[0] == "t2_loo":
        references["path"] = "path_lag"
    results = {k: {} for k in [*references, "full", "refit_ex_spring"]}
    diagnostics = []
    schedules = {}
    for name, x in arrays.items():
        raw, normal = _walk_many(p, x, None, False, list(references.values()))
        omit, refit = walk(p, x, exclude_spring=True)
        for key, log in [("regular", normal), ("refit_ex_spring", refit)]:
            if key in schedules:
                pd.testing.assert_frame_equal(log, schedules[key])
            else:
                schedules[key] = log
        for k, value in [*zip(references, raw.T), ("full", raw[:, 0]), ("refit_ex_spring", omit)]:
            baseline = p[references.get(k, "benchmark_z")].to_numpy()
            change = value if k == "full" else .5 * value
            delta = np.clip(change, -CAP, CAP)
            pred = baseline + delta
            if (not np.isfinite(pred).all()
                    or not np.array_equal(pred[p.protected], p.benchmark_z[p.protected])):
                raise ValueError("Invalid prediction or protection failure")
            results[k][name] = pred
            diagnostics.append(dict(family=k, model=name, columns=x.shape[1],
                                    changed=int((delta != 0).sum()), capped=int((np.abs(change) > CAP).sum()),
                                    mean_abs=np.abs(delta).mean(), maximum_abs=np.abs(delta).max()))
    log = pd.concat([g.assign(scheme=k) for k, g in schedules.items()], ignore_index=True)
    return {k: pd.DataFrame(v) for k, v in results.items()}, log, pd.DataFrame(diagnostics)


def cohorts(p, no_news, ready):
    """Descriptive slices of the same predictions. All masks are scoring-only."""
    overlap = spring(p)
    masks = {"all": pd.Series(True, index=p.index), "active": ready,
             "ordinary": ~p.jump & ~p.protected, "nonjump": ~p.jump, "jump": p.jump,
             "jump_ex_spring": p.jump & ~overlap, "spring": overlap, "ex_spring": ~overlap,
             "outside": ~p.protected, "protected": p.protected, "earnings": p.event, "post": p.post,
             "after_march": p[DATE].ge("2026-04-01"), "before_2026": p[DATE].lt("2026-01-01")}
    if no_news is not None:
        masks.update(no_news=no_news, with_news=~no_news)
    for field in ("sector", "fold"):
        for key in sorted(p[field].unique()):
            masks[str(key)] = p[field].eq(key)
    if p.target.iat[0].startswith("t2"):
        for offset in range(5):
            masks["offset_" + str(offset)] = p.session.mod(5).eq(offset)
    return {k: np.asarray(v, dtype=bool) for k, v in masks.items() if v.any()}


def segments(p, pred, masks):
    rows = []
    for scale, err in [("z", pred.sub(p.actual_fisher_z, axis=0)),
                       ("rho", np.tanh(pred).sub(p.actual_correlation, axis=0))]:
        for part, use in masks.items():
            e = err.loc[use]
            mse = e.pow(2).mean()
            bias = e.mean()
            rows.append(pd.DataFrame(dict(target=p.target.iat[0], scale=scale, part=part,
                                          rows=len(e), dates=p.loc[use, DATE].nunique(), model=pred.columns,
                                          mse=mse.to_numpy(), ref_mse=mse.v1, bias=bias.to_numpy(),
                                          ref_bias=bias.v1, gain=100 * (1 - mse.to_numpy() / mse.v1))))
    return pd.concat(rows, ignore_index=True)


def compare(p, pred, groups, sample):
    """Use the same date draws as quantitative selection, preserving the spring gap."""
    source = p[["target", "fold", *KEY, "actual_fisher_z", "actual_correlation"]]
    frame = pd.concat([source, pred], axis=1)
    if sample != "refit_ex_spring":
        return evidence.evaluate(frame, groups, sample)
    # Stratify surviving 2025 H1 dates before and after the omitted episode
    # separately, so a 10- or 20-session block never jumps over this period.
    half = frame.fold.eq("fold_11")
    if not half.any() or spring(p).any():
        raise ValueError("Incorrect spring refit dates")
    frame.loc[half & frame[DATE].gt(SPRING[1]), "fold"] = "fold_11_after"
    scores, metrics = evidence.evaluate(frame, groups, sample)
    # Fold gains and wins still use the four half-years from the original grid.
    for scale, part in scores.groupby("scale"):
        subset = pred.loc[half]
        loss = ((subset.sub(p.loc[half, "actual_fisher_z"], axis=0) if scale == "z"
                 else np.tanh(subset).sub(p.loc[half, "actual_correlation"], axis=0)) ** 2).sum()
        scores.loc[part.index, "fold_11"] = 100 * (1 - part.model.map(loss) / part.reference.map(loss))
    scores.drop(columns="fold_11_after", inplace=True)
    scores["wins"] = (scores.filter(regex="^fold_") > 1.e-9).sum(axis=1)
    return scores, metrics


def evaluate(p, arrays, pairs, no_news):
    fits, log, diag = fit_all(p, arrays)
    target = p.target.iat[0]
    first = log.loc[(log.scheme == "regular") & log.ready, "first_test"].min()
    if pd.isna(first) or not log.loc[log.ready, "last_label"].lt(log.loc[log.ready, "first_test"]).all():
        raise ValueError("Failed historical label check")
    masks = cohorts(p, no_news, p[DATE].ge(first))
    controls = [(k, "v1") for k in arrays]
    groups = {"v1": controls}
    if pairs:
        groups["contrasts"] = pairs
    if "hybrid" in arrays:
        groups["placebo"] = [("hybrid", k) for k in CONTROLS]
    primary = fits["v1"].assign(v1=p.benchmark_z)
    slices = segments(p, primary, masks)
    scores, metrics = [], []

    def append(sample, use, data, comparisons, fit):
        sc, met = compare(p.loc[use], data.loc[use], comparisons, sample)
        scores.append(sc)
        metrics.append(met.assign(fit=fit))

    for sample in ("all", "active", "after_march"):
        append(sample, masks[sample], primary, groups, "v1")
    append("refit_ex_spring", masks["ex_spring"], fits["refit_ex_spring"].assign(v1=p.benchmark_z),
           groups, "refit_ex_spring")
    for kind, ref, base in [("full", "v1", "benchmark_z"), ("previous", "previous_2c", "previous_2c_z"),
                            ("path", "path_lag", "path_lag")]:
        if kind in fits:
            trial = fits[kind].assign(**{ref: p[base]})
            append("all", masks["all"], trial, {kind: [(k, ref) for k in arrays]}, kind)
    sc = pd.concat(scores, ignore_index=True)
    met = pd.concat(metrics, ignore_index=True)
    met["mse"] = met.rmse ** 2
    # Independently check direct loss ratios against the blocked comparison.
    matched = sc[sc["sample"].eq("all") & sc.family.eq("v1")]
    detail = slices[slices.part.eq("all")].set_index(["scale", "model"])
    cross = detail.reindex(pd.MultiIndex.from_frame(matched[["scale", "model"]]))
    np.testing.assert_allclose(cross.gain, matched.gain, atol=1.e-9, rtol=0)
    if (not np.isfinite(sc[["gain", "lo", "hi", "sim_lo", "sim_hi", "lo20", "hi20"]]).all().all()
            or slices[slices.part.eq("protected")].gain.abs().max() > 1.e-9):
        raise ValueError("Invalid or unprotected scores")
    info = dict(rows=len(p), dates=p[DATE].nunique(), protected=int(p.protected.sum()),
                first_active=str(first.date()), active_dates=p.loc[masks["active"], DATE].nunique(),
                spring_dates=p.loc[masks["spring"], DATE].nunique(), jump_dates=p.loc[p.jump, DATE].nunique())
    out = dict(scores=sc, metrics=met, segments=slices, fits=log.assign(target=target), shifts=diag.assign(target=target))
    # All local forecasts in Fisher z. Omit conditional predictions on omitted dates.
    ids = p[[*frozen.KEY, "end_date", "protected", "previous_2c_z", "path_lag"]]
    archive = [ids, primary]
    for family, frame in fits.items():
        if family == "v1":
            continue
        if family == "refit_ex_spring":
            frame = frame.where(~spring(p), axis=0)
        archive.append(frame.add_prefix(family + "__"))
    return out, pd.concat(archive, axis=1), info


def main():
    features, arrays, sets, pairs, files = inputs()
    files += [SELECTION, frozen.MANIFEST, Path("scripts/news5g_eval.py"),
              Path("scripts/forecast_evidence.py"), Path("scripts/selection_benchmark.py"),
              Path("scripts/earnings_persistence_analysis.py"), ROOT / "PLAN.md"]
    tables, predictions, summary = {}, [], {}
    grid = pd.MultiIndex.from_frame(features[KEY])
    for target in frozen.CHOICES:
        p = panel(target)
        loc = grid.get_indexer(pd.MultiIndex.from_frame(p[KEY]))
        if (loc < 0).any() or len(np.unique(loc)) != len(p):
            raise ValueError("Incomplete news and forecast pairing")
        no_news = features.n_raw.to_numpy()[loc] == 0 if "n_raw" in features else None
        by_target = {k: x[loc] for k, x in arrays.items()}
        out, pred, info = evaluate(p, by_target, pairs, no_news)
        for k, block in out.items():
            tables.setdefault(k, []).append(block)
        predictions.append(pred)
        summary[target] = info
        files += [LABELS / f"{target}.parquet", frozen.DATA / f"{target}.csv"]
        print(target, info, flush=True)
    pred = pd.concat(predictions, ignore_index=True)
    if len(pred) != 59160 or pred.protected.sum() != 8744 or pred.duplicated(frozen.KEY).any():
        raise ValueError("Wrong combined grid size")
    local = OUT / "eval_predictions.parquet"
    common.atomic_parquet(local, pred)
    files.append(local)
    for k, blocks in tables.items():
        path = ROOT / f"eval_{k}.csv"
        csv(path, pd.concat(blocks, ignore_index=True))
        files.append(path)
    common.atomic_json(ROOT / "eval_audit.json",
                       dict(coverage=summary, sets=sets, placebo_seed=SEED, cap=CAP, warmup=WARMUP,
                            blocks=[10, 20], replicates=2000, bootstrap_seed=1729,
                            files={p.as_posix(): common.sha256_file(p) for p in files}))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
