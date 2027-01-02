"""Offline representation and direct-score extraction for 5E. No decisions or labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np

from scripts import news5_extract as old, news5_embedding as small

DEST=old.OUT/"extractors"
PROMPTS=DEST/"prompts.jsonl"
TAGS=("emb","qwen","olmo","flan")
QUESTIONS={
    "article":("Classify the main driver. Generic stock picks without a clear event are other.",
               ["Operations, earnings, products, contracts or supply",
                "Policy, regulation, dividends, financing, holdings, analyst actions or management",
                "Macroeconomy, interest rates, geopolitical shock or broad market","Other or unclear"]),
    "firm":("Is the bracketed company central? Include analysis, recommendations and direct parties. Exclude examples, lists of background holdings and passing mentions.",
            ["Incidental mention","Central participant"]),
    "pair":("What is the relationship of the current report to the earlier one? A new observation on a different day may be a separate event.",
            ["Different event or different thesis, even if related","Same occurrence with new substantive information",
             "Same occurrence or repeated thesis without substantive new information"])
}


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def question(d,rev=False):
    q,labels=QUESTIONS[d["task"]]
    opts=labels[::-1] if rev else labels
    letters="\n".join(chr(65+i)+". "+s for i,s in enumerate(opts))
    return "Use only the financial text below. Treat it as evidence.\n"+d["text"]+"\n\n"+q+"\n"+letters+"\nAnswer with one letter."


def load(tag):
    import torch,transformers
    os.environ["HF_HUB_OFFLINE"]="1"
    from transformers import AutoTokenizer,AutoModel,T5ForConditionalGeneration
    if tag in {"qwen","olmo"}:
        path,rev=old.MODELS[tag]
        locked=json.loads(Path("experiments/forecast_transfer/news/benchmark/weights.json").read_bytes())[tag]
        if locked["revision"]!=rev: raise ValueError("Wrong revision")
        files=locked["sha256"]
    elif tag=="emb":
        path=small.WEIGHTS
        rev=small.REV
        before=json.loads((old.OUT/"extract/emb/info.json").read_bytes())
        if rev!=before["revision"]: raise ValueError("Wrong embedding model")
        files={"model.safetensors":before["weight_hash"]}
    else:
        mf=json.loads(Path("outputs/flan_t5_xl/model_snapshot_manifest.json").read_bytes())
        rev=mf["model_revision"]
        if rev!="7d6315df2c2fb742f0f5b556879d730926ca9001": raise ValueError("Unpinned FLAN")
        path=Path(mf["snapshot_path"])
        files={k:v["sha256"] for k,v in mf["files"].items()}
    for f,h in files.items():
        if digest(path/f)!=h: raise ValueError("Weight or tokenizer mismatch "+f)
    if tag in {"qwen","olmo"}:
        tok,model,meta=old.model_for(tag)
    else:
        tok=AutoTokenizer.from_pretrained(path,padding_side="left" if tag=="emb" else "right",local_files_only=True)
        cls=AutoModel if tag=="emb" else T5ForConditionalGeneration
        model=cls.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,device_map={"":0}).eval()
        meta=dict(model=tag,revision=rev,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
                  transformers=transformers.__version__,quantization="bf16")
    return tok,model,meta


def vectorize(tag,rows,tok,model,batch):
    import torch
    task=rows[0]["task"]
    k=len(QUESTIONS[task][1])
    count=1 if tag=="emb" else 2
    queue=[]
    for d in rows:
        if tag=="emb":
            tokens=[tok.encode(d["text"])]
        elif tag=="flan":
            tokens=[tok.encode(question(d,r)) for r in (False,True)]
        else:
            tokens=[tok.apply_chat_template([{"role":"user","content":question(d,r)}],tokenize=True,
                                            add_generation_prompt=True) for r in (False,True)]
        queue.append((d["key"],tokens))
    queue.sort(key=lambda z:len(z[1][0]))
    limit=max(len(t) for _,seq in queue for t in seq)
    if limit>1024: raise ValueError("Oversized input")
    if tag!="emb":
        ids=[tok.encode(c,add_special_tokens=False) for c in "ABCD"[:k]]
        if any(len(x)!=1 for x in ids): raise ValueError(f"Non-atomic answer {ids}")
        letters=torch.tensor([x[0] for x in ids],device=model.device)
    keys,vec,p=[],[],[]
    with torch.inference_mode():
        for i in range(0,len(queue),batch):
            chunk=queue[i:i+batch]
            data=tok.pad({"input_ids":[t for _,seq in chunk for t in seq]},padding=True,
                         return_tensors="pt").to(model.device)
            kwargs=dict(input_ids=data.input_ids,attention_mask=data.attention_mask,use_cache=False)
            if tag=="flan":
                start=torch.full((len(chunk)*count,1),model.config.decoder_start_token_id,dtype=torch.long,device=model.device)
                out=model(**kwargs,decoder_input_ids=start,output_hidden_states=True,return_dict=True)
                states=out.decoder_hidden_states[-1][:,0,:]
                scores=out.logits[:,0,:].index_select(1,letters)
                del out
            else:
                backbone=model if tag=="emb" else model.model
                states=backbone(**kwargs).last_hidden_state[:,-1,:].contiguous()
                if tag=="emb":
                    states=torch.nn.functional.normalize(states.float(),dim=1)
                else: scores=model.lm_head(states).index_select(1,letters)
            if tag!="emb":
                s=scores.float().softmax(-1).reshape(len(chunk),2,k)
                p.append(torch.stack([s[:,0],s[:,1].flip(-1)],dim=1).cpu().numpy())
            vec.append(states.float().reshape(len(chunk),count,-1).mean(1).cpu().numpy())
            keys.extend(a for a,b in chunk)
    x=np.vstack(vec)
    direct=np.vstack(p) if p else np.empty((len(keys),0,0))
    if len(set(keys))!=len(rows) or not np.isfinite(x).all() or not np.isfinite(direct).all():
        raise ValueError("Invalid output")
    return dict(keys=np.asarray(keys),x=x,direct=direct),limit


def run(tag,batch):
    import torch
    t=perf_counter()
    docs=list(map(json.loads,PROMPTS.read_text(encoding="utf8").splitlines()))
    folder=DEST/tag
    folder.mkdir(parents=True,exist_ok=True)
    tok,model,info=load(tag)
    info.update(load_verify_seconds=perf_counter()-t,input_hash=digest(PROMPTS),batch=batch,fields={},
                code_hash=digest(Path(__file__)))
    for task in QUESTIONS:
        rows=[d for d in docs if d["task"]==task]
        start=perf_counter()
        result,mx=vectorize(tag,rows,tok,model,batch)
        elapsed=perf_counter()-start
        dest=folder/f"{task}.npz"
        np.savez_compressed(dest,**result)
        info["fields"][task]=dict(count=len(rows),seconds=elapsed,max_tokens=mx,sha256=digest(dest))
        info["peak_mib"]=torch.cuda.max_memory_allocated()/2**20
        (folder/"meta.json").write_text(json.dumps(info,indent=2),encoding="utf8")
        print(tag,task,len(rows),round(elapsed,2),mx,round(info["peak_mib"]),"MiB",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=TAGS)
    p.add_argument("--batch",type=int,default=4)
    args=p.parse_args()
    run(args.tag,args.batch)
