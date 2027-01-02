"""Resume local 5E inference on the 5C queue without loading labels or forecasts."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scripts import news5e_infer as extract

LOCAL=Path("outputs/forecast_transfer/news/forecast")
PROMPTS=LOCAL/"prompts.jsonl"
BLOCK=1024


def chunks(docs,task):
    return sorted((d for d in docs if d["task"]==task),key=lambda x:(len(x["text"]),x["key"]))


def run(tag,batch):
    import torch
    t=perf_counter()
    docs=list(map(json.loads,PROMPTS.read_text(encoding="utf8").splitlines()))
    dest=LOCAL/"vectors"/tag
    dest.mkdir(parents=True,exist_ok=True)
    fingerprint=dict(input_hash=extract.digest(PROMPTS),code=extract.digest(Path(extract.__file__)),
                     runner=extract.digest(Path(__file__)),batch=batch)
    path=dest/"meta.json"
    tok,model,meta=extract.load(tag)
    meta.update(fingerprint,load_seconds=perf_counter()-t,blocks={})
    if path.exists():
        prev=json.loads(path.read_bytes())
        if any(prev[k]!=meta[k] for k in (*fingerprint,"revision")):
            raise ValueError("Changed setup for cached representations")
        meta["blocks"]=prev["blocks"]
    print(tag,meta["gpu"],round(meta["load_seconds"],1),"s load",flush=True)
    for task in ("article","firm"):
        rows=chunks(docs,task)
        for i in range(0,len(rows),BLOCK):
            name=f"{task}_{i:05d}"
            file=dest/(name+".npz")
            if name in meta["blocks"] and file.is_file() and extract.digest(file)==meta["blocks"][name]["sha256"]:
                continue
            start=perf_counter()
            chunk=rows[i:i+BLOCK]
            # Reduce the longest batches to avoid shared-memory fallback.
            size=batch if len(chunk[-1]["text"])<680 else max(4,batch//2)
            vectors,limit=extract.vectorize(tag,chunk,tok,model,size)
            np.savez(file,keys=vectors["keys"],x=vectors["x"])
            info=dict(n=len(chunk),seconds=perf_counter()-start,max_tokens=limit,
                      peak_mib=torch.cuda.max_memory_allocated()/2**20,sha256=extract.digest(file))
            meta["blocks"][name]=info
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta,indent=2),encoding="utf8")
            tmp.replace(path)
            print(tag,task,i+len(chunk),"/",len(rows),round(info["seconds"],2),
                  "s, MB",round(info["peak_mib"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=("emb","qwen"))
    p.add_argument("--batch",type=int,required=True)
    args=p.parse_args()
    run(args.tag,args.batch)
