"""Compare whole extraction pipelines and their four-way event scores on matched text."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.forecast_qwen_extract import (
    ROOT, OUT, CORPUS, SCHEMA, GROUPS, FIELDS, BENCH, REVISION, rows,
)

REPORT = ROOT / "experiments/forecast_review/qwen"
SILVER = ROOT / "annotations/news_provider_fulltext/v1_0/gpt_5_6_sol_silver.jsonl"
SAVED = ROOT / "outputs/news_provider_fulltext/v1_0"
INCUMBENTS = ("flan_t5_xl", "llama_3_1")
GROUP_OF = {
    "earnings_guidance": 0, "product_demand": 0, "supply_capacity": 0,
    "regulation_legal": 1, "corporate_analyst": 1, "macro_market": 2, "other_or_unclear": 3,
}
SEED = 4385
N_BOOT = 2000


def digest(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf8") as file:
        yield from map(json.loads, file)


def indexed(records):
    result = {}
    for row in records:
        if row["article_id"] in result:
            raise ValueError("Duplicate article")
        result[row["article_id"]] = row
    return result


def read_qwen(which, keys):
    result = defaultdict(dict)
    fields = {"group": GROUPS}
    if which == "benchmark":
        fields.update(FIELDS)
    for row in read(OUT / f"{which}_qwen.jsonl"):
        key, field = row["article_id"], row["field"]
        p = np.array(row["scores"])
        if (field not in fields or key in result[field] or row["labels"] != list(fields[field])
                or p.shape != (2, len(fields[field])) or not np.allclose(p.sum(axis=1), 1)
                or (p < 0).any() or max(row["tokens"]) > 1024):
            raise ValueError("Invalid Qwen output")
        result[field][key] = p
    if set(result) != set(fields) or any(set(res) != set(keys) for res in result.values()):
        raise ValueError("Incomplete Qwen output")
    return result


def read_flan(articles):
    result = {}
    for r in read(CORPUS / "predictions.jsonl"):
        key = r["article_id"]
        if key not in articles:
            continue
        if (key in result or r["article_input_sha256"] != articles[key]["article_input_sha256"]
                or not r["no_input_truncation"]):
            raise ValueError("Mismatched FLAN input")
        s = r["event_group"]
        logits = np.array([[s[order + "_candidate_mean_log_probabilities"][label]
                            for label in GROUPS] for order in ("canonical", "reversed")])
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        result[key] = exp / exp.sum(axis=1, keepdims=True)
    if result.keys() != articles.keys():
        raise ValueError("Incomplete FLAN scores")
    return result


def score(y, pred, n_classes, draws):
    """Macro-F1 over supported reference labels. Invalid outputs are always errors."""
    y, pred = np.asarray(y)[draws], np.asarray(pred)[draws]
    f1 = []
    for c in range(n_classes):
        support = (y == c).sum(axis=1)
        tp = ((y == c) & (pred == c)).sum(axis=1)
        denom = support + (pred == c).sum(axis=1)
        f1.append(np.where(support, 2 * tp / np.maximum(denom, 1), np.nan))
    return np.nanmean(f1, axis=0), (y == pred).mean(axis=1)


def metrics(split, fields, y, predictions, agreement, reference="qwen"):
    n = len(next(iter(y.values())))
    draws = np.vstack([np.arange(n), np.random.default_rng(SEED).integers(n, size=(N_BOOT, n))])
    results = {}
    for model, pred in predictions.items():
        pairs = {f: score(y[f], pred[f], len(labels), draws) for f, labels in fields.items()}
        if len(fields) > 1:
            pairs["mean"] = np.mean(list(pairs.values()), axis=0)
        results[model] = pairs
    for model, pairs in results.items():
        for f, (f1, acc) in pairs.items():
            gap = results[reference][f][0] - f1
            lower, upper = np.quantile(gap[1:], [.025, .975])
            yield dict(split=split, n=n, model=model, field=f, macro_f1=f1[0], accuracy=acc[0],
                       order_agreement=agreement.get((model, f)), reference=reference, reference_minus_model_f1=gap[0],
                       lower95=lower, upper95=upper)


def followup(bench, silver, qwen, saved, matched):
    """Post hoc: can 72 development examples recover signal in the soft scores?

    Classification only. These labels and fitted models never go to the forecast pilot.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    train = [k for k, b in bench.items() if b["benchmark_split"] == "development"]
    test = [k for k, b in bench.items() if b["benchmark_split"] == "evaluation"]
    if set(train).intersection(test) or (len(train), len(test)) != (72, 228):
        raise ValueError("Overlapping or unexpected article splits")
    keys = train + test
    # Log relative scores retain margins even when probabilities are nearly one.
    parts = []
    for f in ("group", *FIELDS):
        values = np.array([qwen[f][k] for k in keys])
        logs = np.log(np.clip(values, 1e-8, 1))
        parts.append(logs.mean(axis=1))
    x = np.column_stack(parts)
    x = StandardScaler().fit(x[:len(train)]).transform(x)
    docs = [bench[k]["headline"] + " " + bench[k]["article_text"] for k in keys]
    bow = TfidfVectorizer(sublinear_tf=True).fit(docs[:len(train)]).transform(docs)
    pred = {m: {} for m in ("qwen", "qwen_logistic", "tfidf_logistic", *INCUMBENTS)}
    ref = {}
    for f, labels in FIELDS.items():
        code = {key: i for i, key in enumerate(labels)}
        y = np.array([code[silver[k]["labels"][f]] for k in keys])
        ref[f] = y[len(train):]
        pred["qwen"][f] = np.array([qwen[f][k].mean(axis=0).argmax() for k in test])
        for name, design in (("qwen_logistic", x), ("tfidf_logistic", bow)):
            fit = LogisticRegression(C=1, class_weight="balanced", max_iter=1000)
            fit.fit(design[:len(train)], y[:len(train)])
            pred[name][f] = fit.predict(design[len(train):])
        for name in INCUMBENTS:
            pred[name][f] = [code.get(saved[name][k]["labels"][f], -1) for k in test]
    result = list(metrics("followup", FIELDS, ref, pred, {}, reference="qwen_logistic"))
    # Recode the general-purpose seven-class predictions to the four forecast groups.
    # This comparison matches article IDs but the systems have different input prompts.
    ids = [i for i, k in enumerate(test) if k in matched]
    mapping = np.array([GROUP_OF[label] for label in FIELDS["event_family"]] + [-1])
    groups = {model: {"group": mapping[np.asarray(values["event_family"])[ids]]}
              for model, values in pred.items()}
    groups["qwen_7way"] = groups.pop("qwen")
    groups["qwen"] = {"group": [qwen["group"][test[i]].mean(axis=0).argmax() for i in ids]}
    result.extend(metrics("followup", {"group": GROUPS},
                          {"group": mapping[ref["event_family"][ids]]}, groups, {}, reference="qwen_logistic"))
    return pd.DataFrame(result)


def main():
    bench, silver = indexed(rows("benchmark")), indexed(read(SILVER))
    files = {model: SAVED / model / "massive_description.jsonl" for model in INCUMBENTS}
    saved = {model: indexed(read(path)) for model, path in files.items()}
    for source in (silver, *saved.values()):
        if source.keys() != bench.keys() or any(
            source[k]["target_ticker"] != b["target"]["ticker"] for k, b in bench.items()
        ):
            raise ValueError("Reference key or target mismatch")
    if any(silver[k]["benchmark_split"] != b["benchmark_split"] for k, b in bench.items()):
        raise ValueError("Reference split mismatch")
    qwen = read_qwen("benchmark", bench)
    articles = indexed(rows("forecast"))
    flan = read_flan(articles)
    by_text = defaultdict(list)
    for key, row in articles.items():
        by_text[row["headline"], row["description"] or ""].append(key)
    tables = []
    diagnostics = {}
    for split, count in [("development", 72), ("evaluation", 228)]:
        keys = [k for k in bench if bench[k]["benchmark_split"] == split]
        if len(keys) != count:
            raise ValueError("Benchmark split size changed")
        ref, pred, agreement = {}, {m: {} for m in (*INCUMBENTS, "qwen")}, {}
        for f, labels in FIELDS.items():
            codes = {label: i for i, label in enumerate(labels)}
            ref[f] = [codes[silver[k]["labels"][f]] for k in keys]
            for model in INCUMBENTS:
                pred[model][f] = [codes.get(saved[model][k]["labels"][f], -1) for k in keys]
            scores = np.array([qwen[f][k] for k in keys])
            pred["qwen"][f] = scores.mean(axis=1).argmax(axis=1)
            agreement["qwen", f] = np.mean(scores[:, 0].argmax(1) == scores[:, 1].argmax(1))
        tables.extend(metrics(split, FIELDS, ref, pred, agreement))
        # ID namespaces differ. Compare the exact headline and bounded excerpt only.
        pairs = {}
        for k in keys:
            ids = by_text.get((bench[k]["headline"], bench[k]["article_text"][:512]), [])
            if len(ids) == 1:
                pairs[k] = ids[0]
        y = [GROUP_OF[silver[k]["labels"]["event_family"]] for k in pairs]
        predictions = {}
        diagnostics[split] = {"group_support": np.bincount(y, minlength=4).tolist()}
        for model, scores in (("qwen", [qwen["group"][k] for k in pairs]),
                              ("flan_w17", [flan[k] for k in pairs.values()])):
            p = np.array(scores)
            prob = p.mean(axis=1)
            agreement[model, "group"] = np.mean(p[:, 0].argmax(1) == p[:, 1].argmax(1))
            predictions[model] = {"group": prob.argmax(axis=1)}
            diagnostics[split][model] = {
                "brier": float(np.square(prob - np.eye(4)[y]).sum(axis=1).mean()),
                "confusion_actual_rows": (np.eye(4, dtype=int)[y].T @ np.eye(4, dtype=int)[prob.argmax(1)]).tolist(),
            }
        tables.extend(metrics(split, {"group": GROUPS}, {"group": y}, predictions, agreement))
        if split == "evaluation":
            post = followup(bench, silver, qwen, saved, pairs)
    df = pd.DataFrame(tables)
    for model in INCUMBENTS:
        orig = json.loads((SAVED / model / "evaluation_primary.json").read_text("utf8"))
        expected = orig["variants"]["massive_description"]["mean_field_macro_f1"]
        value = df.query("model == @model and split == 'evaluation' and field == 'mean'").macro_f1.item()
        if abs(value - expected) > 1e-10:
            raise ValueError(f"Did not reproduce {model} benchmark")
    diagnostics.update(revision=REVISION, labels=list(GROUPS), seed=SEED, resamples=N_BOOT)
    sources = [BENCH, SILVER, SCHEMA, *files.values(), CORPUS / "predictions.jsonl",
               CORPUS / "selected_articles.jsonl.gz", OUT / "benchmark_qwen.jsonl",
               ROOT / "scripts/forecast_qwen_extract.py"]
    diagnostics["sha256"] = {path.relative_to(ROOT).as_posix(): digest(path) for path in sources}
    (REPORT / "benchmark.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf8")
    df.to_csv(REPORT / "benchmark.csv", index=False, float_format="%.9f")
    post.to_csv(REPORT / "followup.csv", index=False, float_format="%.9f")
    print(df.query("split == 'evaluation'").to_string(index=False))
    print(post.query("field in ['group', 'mean']").to_string(index=False))


if __name__ == "__main__":
    main()
