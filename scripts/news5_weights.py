"""Pinned OLMo 3 download and offline verification of both local model snapshots."""
import argparse
import hashlib
import json
from pathlib import Path
from scripts.news5_extract import MODELS

REPORT=Path("experiments/forecast_transfer/news/benchmark")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def verify():
    result={}
    for tag,(path,revision) in MODELS.items():
        records={}
        for f in sorted(path.iterdir()):
            if not f.is_file(): continue
            meta=(path/".cache/huggingface/download"/(f.name+".metadata")).read_text().splitlines()
            if meta[0]!=revision: raise ValueError("Unpinned "+f.name)
            records[f.name]=digest(f)
            if f.suffix==".safetensors" and records[f.name]!=meta[1]: raise ValueError("Bad weights "+f.name)
        if tag=="qwen":
            before=json.loads(Path("experiments/forecast_review/qwen/weights.json").read_bytes())
            if records!=before["sha256"]: raise ValueError("Changed Qwen snapshot")
        required=set(json.loads((path/"model.safetensors.index.json").read_bytes())["weight_map"].values())
        if not required.issubset(records): raise ValueError("Missing checkpoint shard")
        result[tag]=dict(revision=revision,sha256=records)
        print(tag,len(records),"verified",flush=True)
    REPORT.mkdir(parents=True,exist_ok=True)
    dest=REPORT/"weights.json"
    if dest.exists() and json.loads(dest.read_bytes())!=result: raise ValueError("Snapshot changed")
    dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--fetch",action="store_true")
    if parser.parse_args().fetch:
        from huggingface_hub import snapshot_download
        path,revision=MODELS["olmo"]
        snapshot_download("allenai/Olmo-3-7B-Instruct",revision=revision,local_dir=path,
                          allow_patterns=["*.safetensors","*.json","*.jinja","merges.txt","LICENSE*"],
                          token=False,max_workers=3)
    verify()
