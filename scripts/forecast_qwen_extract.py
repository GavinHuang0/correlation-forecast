"""Local-only paired-order Qwen classification. No labels or prices enter this script."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/forecast_review"
WEIGHTS = OUT / "Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
CORPUS = ROOT / "data/features/news_semantic/massive_v3/flan_w17_lite_k16"
BENCH = ROOT / "data/benchmarks/news_text_ablation_300/v1/massive_description.jsonl"
SCHEMA = ROOT / "config/news_feature_schema_coarse.json"
FIELDS = json.loads(SCHEMA.read_text("utf8"))["field_definitions"]
GROUPS = {
    "firm_operating_financial": "Earnings, guidance, products, technology, sales, demand, contracts, supply or capacity",
    "policy_corporate": "Regulation, trade policy, litigation, governance, analyst rating, financing, management or M&A",
    "macro_market": "Macroeconomy, monetary policy or broad market",
    "other_or_unclear": "Other or no clear event",
}
LETTERS = "ABCDEFG"


def rows(which):
    """Make the retrospective article queue independent of all outcomes."""
    if which == "benchmark":
        with BENCH.open(encoding="utf8") as file:
            for row in map(json.loads, file):
                if row["time_published_utc"][:10] < "2026-03-01":
                    raise ValueError("Wrong article benchmark")
                yield row
    else:
        with gzip.open(CORPUS / "selected_articles.jsonl.gz", "rt", encoding="utf8") as file:
            for row in map(json.loads, file):
                if "2025-10-01" <= row["forecast_date"] <= "2026-06-30":
                    if not "2025-09-17" < row["published_at_utc"][:10] or row["published_at_utc"] > row["cutoff_utc"]:
                        raise ValueError("Ineligible timestamp")
                    yield row


def question(row, field, reverse):
    if field == "group":
        options = GROUPS
        context = "Classify the main event of this financial news item."
        description = row.get("description", row.get("article_text")) or ""
        description = description[:512]
    else:
        options = FIELDS[field]
        t = row["target"]
        context = (
            f"Classify {field.replace('_', ' ')} of the main financial story. "
            f"Target {t['company']} ({t['ticker']}), {t['sector']} peers "
            f"{', '.join(t['known_sector_peers'])}. Ticker tags {', '.join(row['vendor_tickers'])}. "
            "Use only explicit evidence. A story about one firm can be about a peer. "
            "Secondary mentions alone do not establish a common shock."
        )
        description = row["article_text"]
    values = list(options.values())
    if reverse:
        values.reverse()
    choices = "\n".join(f"{letter}. {value}" for letter, value in zip(LETTERS, values))
    return (f"{context} Return one option letter only.\n{choices}\n"
            f"News excerpt:\n{row['headline']}\n{description}")


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True, padding_side="left")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        WEIGHTS, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=quant, attn_implementation="sdpa",
    ).eval()
    return tokenizer, model


def extract(which, tokenizer, model, batch_size, smoke=False):
    import torch

    data = list(rows(which))
    if len(data) != (300 if which == "benchmark" else 8001) or len({r["article_id"] for r in data}) != len(data):
        raise ValueError("Incomplete or duplicate input")
    fields = {"group": GROUPS}
    if which == "benchmark":
        fields.update(FIELDS)
    name = which + ("_smoke" if smoke else "")
    if smoke:
        data = data[:32]
    path = OUT / f"{name}_qwen.jsonl"
    token_ids = [tokenizer.encode(s, add_special_tokens=False) for s in LETTERS]
    if not all(len(t) == 1 for t in token_ids):
        raise ValueError("Each answer must be one token")
    candidates = torch.tensor([t[0] for t in token_ids], device=model.device)
    start = perf_counter()
    with path.open("w", encoding="utf8") as out, torch.inference_mode():
        for field, labels in fields.items():
            # Sort by length within field to reduce padding. No decoding or truncation.
            prompts = []
            for row in data:
                pair = []
                for reverse in (False, True):
                    content = question(row, field, reverse)
                    ids = tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                                        tokenize=True, add_generation_prompt=True)
                    if len(ids) > 1024:
                        raise ValueError("Prompt too long")
                    pair.append(ids)
                prompts.append((row["article_id"], pair))
            prompts.sort(key=lambda p: len(p[1][0]))
            for i in range(0, len(prompts), batch_size):
                group = prompts[i:i + batch_size]
                inputs = tokenizer.pad({"input_ids": [item for _, pair in group for item in pair]},
                                       padding=True, return_tensors="pt").to(model.device)
                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                scores = logits.index_select(1, candidates[:len(labels)]).float().softmax(-1)
                scores = scores.reshape(len(group), 2, -1)
                scores[:, 1] = scores[:, 1].flip(-1)
                for (key, pair), values in zip(group, scores.tolist()):
                    out.write(json.dumps(dict(article_id=key, field=field, tokens=list(map(len, pair)),
                                              labels=list(labels), scores=values)) + "\n")
                out.flush()
                if i == 0 or (i + len(group)) % 400 < batch_size or i + len(group) == len(prompts):
                    print(name, field, i + len(group), round(perf_counter() - start, 1),
                          "seconds, peak MiB", round(torch.cuda.max_memory_allocated()/2**20), flush=True)
    print(name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queue", choices=("benchmark", "forecast", "both"))
    parser.add_argument("--batch-size", type=int, default=8, help="articles, each scored twice")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    tok, net = load_model()
    for queue in (["benchmark", "forecast"] if args.queue == "both" else [args.queue]):
        extract(queue, tok, net, args.batch_size, args.smoke)
