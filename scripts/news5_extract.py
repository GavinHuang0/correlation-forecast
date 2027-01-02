"""Offline, label-free paired-order local inference on the 300-article extraction benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from scripts.forecast_qwen_extract import BENCH,FIELDS,GROUPS,LETTERS,WEIGHTS,REVISION,question,rows

OUT=Path("outputs/forecast_transfer/news")
MODELS={"olmo":(OUT/"weights/olmo","096bb5469fe34348bc88d851a69edb3bf6f40df4"),
        "qwen":(WEIGHTS,REVISION)}
TASKS={"group":GROUPS,**FIELDS}
CHOICES={
    "group":["Operating or financial (earnings, products, sales, supply)",
             "Policy or corporate (regulation, trade, legal, analyst actions, M&A, financing)",
             "Macro or markets (economy, rates, broad indices)","Other or insufficient"],
    "shock_scope":["One firm (target or a peer)","Common across companies, sector or markets",
                   "Mixed, a material firm event plus a material common force","Unclear or irrelevant to these firms"],
    "event_family":["Earnings, results, guidance or outlook","Product, demand, technology, new business",
                    "Supply, production or capacity","Regulation, policy, disputes, law or governance",
                    "Analyst rating, financing, acquisition, buyback or management","Macroeconomy or broad market",
                    "Other or no identifiable event"],
    "information_status":["Confirmed fact, announced action, data or observed move",
                          "Anticipated release, forecast, expectation or upcoming plan",
                          "Rumor, advice, investment thesis or opinion","No identifiable claim"],
    "directional_alignment":["One company only, no explicit effect on peers",
                             "Target and peers affected the same way",
                             "Target and peers affected in opposite ways",
                             "Common or mixed forces, relative impact unspecified",
                             "No relevant or identifiable shock"]}
ASK={
    "group":"Which category best describes the central financial event?",
    "shock_scope":"Whose business or valuation is directly affected? A passing mention is not an effect.",
    "event_family":"What drives the main story? Classify the cause rather than a resulting stock move.",
    "information_status":"Is the main claim a reported fact, an expectation, or an opinion? A commentator's prediction is not a fact.",
    "directional_alignment":"How does the main shock affect the target relative to sector peers? A share price direction alone does not establish alignment."}


def concise(row,field,reverse):
    t=row["target"]
    context="" if field=="group" else (
        f"Study {t['company']} ({t['ticker']}) and {t['sector']} peers {', '.join(t['known_sector_peers'])}. "
        "For broad market news consider all firms. Ignore incidental mentions.\n")
    text=row["article_text"][:512] if field=="group" else row["article_text"]
    values=CHOICES[field][::-1] if reverse else CHOICES[field]
    assert len(values)==len(TASKS[field])
    options="\n".join(f"{k}. {v}" for k,v in zip(LETTERS,values))
    return (f"Read only this news excerpt.\nTitle: {row['headline']}\nSummary: {text}\n\n"
            f"{context}{ASK[field]}\n{options}\nAnswer with one letter only.")


def model_for(tag):
    os.environ["HF_HUB_OFFLINE"]="1"
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    path,rev=MODELS[tag]
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side="left")
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                     device_map={"":0},quantization_config=q,attn_implementation="sdpa").eval()
    info=dict(model=tag,revision=rev,torch=torch.__version__,transformers=transformers.__version__,
              gpu=torch.cuda.get_device_name(0),quantization="NF4 double, bf16 compute")
    return tok,model,info


def infer(tag,batch,smoke):
    import torch
    start=perf_counter()
    data=list(rows("benchmark"))
    if len(data)!=300 or len(set(d["article_id"] for d in data))!=300: raise ValueError("Sample changed")
    if smoke: data=data[:5]
    tok,model,meta=model_for(tag)
    meta.update(load_seconds=perf_counter()-start,batch=batch,rows=len(data),
                input_hash=hashlib.sha256(BENCH.read_bytes()).hexdigest())
    ids=[tok.encode(s,add_special_tokens=False) for s in LETTERS]
    if not all(len(z)==1 for z in ids): raise ValueError("Non-atomic class token")
    letters=torch.tensor([z[0] for z in ids],device=model.device)
    folder=OUT/("smoke" if smoke else "extract")/tag
    folder.mkdir(parents=True,exist_ok=True)
    runs={}
    for style in (["compact"] if tag=="qwen" else ["compact","original"]):
        t0=perf_counter()
        file=folder/f"{style}.jsonl"
        tmp=file.with_suffix(".tmp")
        emb={}
        timing={}
        with tmp.open("w",encoding="utf8") as f,torch.inference_mode():
            for field,labels in TASKS.items():
                then=perf_counter()
                prompts=[]
                for doc in data:
                    pair=[]
                    for rev in (False,True):
                        text=(concise if style=="compact" else question)(doc,field,rev)
                        tokens=tok.apply_chat_template([{"role":"user","content":text}],tokenize=True,
                                                       add_generation_prompt=True)
                        if len(tokens)>1024: raise ValueError("Prompt too long")
                        pair.append(tokens)
                    prompts.append((doc["article_id"],pair))
                prompts.sort(key=lambda a:len(a[1][0]))
                for i in range(0,len(prompts),batch):
                    group=prompts[i:i+batch]
                    features=tok.pad({"input_ids":[seq for _,p in group for seq in p]},
                                     padding=True,return_tensors="pt").to(model.device)
                    hidden=model.model(input_ids=features.input_ids,attention_mask=features.attention_mask,
                                       use_cache=False).last_hidden_state[:,-1,:].contiguous()
                    logits=model.lm_head(hidden).float().index_select(1,letters[:len(labels)])
                    scores=logits.softmax(-1).reshape(len(group),2,-1)
                    scores[:,1]=scores[:,1].flip(-1)
                    if field=="group" and style=="compact":
                        vec=hidden.float().reshape(len(group),2,-1).mean(1).cpu().numpy()
                        for (key,_),val in zip(group,vec): emb[key]=val
                    for (key,pair),val in zip(group,scores.tolist()):
                        f.write(json.dumps(dict(article_id=key,field=field,labels=list(labels),scores=val,
                                                tokens=[len(z) for z in pair]))+"\n")
                    if i%80==0: f.flush()
                timing[field]=round(perf_counter()-then,3)
                print(style,field,len(data),timing[field],"s",round(torch.cuda.max_memory_allocated()/2**20),"MiB",flush=True)
        tmp.replace(file)
        if emb:
            np.savez_compressed(folder/"features.npz",keys=np.asarray(list(emb)),x=np.stack(list(emb.values())))
        runs[style]=dict(seconds=perf_counter()-t0,fields=timing,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        meta.update(runs=runs,peak_mib=torch.cuda.max_memory_allocated()/2**20)
        (folder/"info.json").write_text(json.dumps(meta,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=list(MODELS))
    parser.add_argument("--batch",type=int,default=6)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    infer(args.model,args.batch,args.smoke)
