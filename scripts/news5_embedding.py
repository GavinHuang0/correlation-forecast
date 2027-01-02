"""Supplemental frozen-text baseline. No outcomes, targets, silver labels or network at inference."""
import hashlib
import os
import json
from time import perf_counter
import numpy as np
from scripts.news5_extract import OUT,rows,BENCH

REV="c54f2e6e80b2d7b7de06f51cec4959f6b3e03418"
WEIGHTS=OUT/"weights/emb"


def main():
    os.environ["HF_HUB_OFFLINE"]="1"
    import torch
    from transformers import AutoModel,AutoTokenizer
    t0=perf_counter()
    modelpath=WEIGHTS/"model.safetensors"
    rev,expected,*_=(WEIGHTS/".cache/huggingface/download/model.safetensors.metadata").read_text().splitlines()
    with modelpath.open("rb") as f:
        if rev!=REV or hashlib.file_digest(f,"sha256").hexdigest()!=expected:
            raise ValueError("Changed embedding checkpoint")
    docs=list(rows("benchmark"))
    ids=[d["article_id"] for d in docs]
    text=[d["headline"]+"\n"+d["article_text"][:512] for d in docs]
    tok=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True,padding_side="left")
    model=AutoModel.from_pretrained(WEIGHTS,local_files_only=True,dtype=torch.bfloat16,
                      device_map={"":0},attn_implementation="sdpa").eval()
    run=perf_counter()
    order=np.argsort([len(z) for z in text])
    vectors=[]
    with torch.inference_mode():
        for i in range(0,len(ids),12):
            batch=[text[j] for j in order[i:i+12]]
            inputs=tok(batch,padding=True,return_tensors="pt").to(model.device)
            if inputs.input_ids.shape[1]>1024: raise ValueError("Oversize input")
            last=model(**inputs,use_cache=False).last_hidden_state[:,-1,:].float()
            vectors.append(torch.nn.functional.normalize(last,p=2,dim=1).cpu().numpy())
    matrix=np.vstack(vectors)[np.argsort(order)]
    if not np.isfinite(matrix).all() or len(ids)!=300: raise ValueError("Error in features")
    dest=OUT/"extract/emb"
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/"features.npz",keys=np.asarray(ids),x=matrix)
    info=dict(load_seconds=run-t0,seconds=perf_counter()-run,peak_mib=torch.cuda.max_memory_allocated()/2**20,
              shape=list(matrix.shape),gpu=torch.cuda.get_device_name(0),revision=REV,weight_hash=expected,
              input_hash=hashlib.sha256(BENCH.read_bytes()).hexdigest())
    print(info)
    (dest/"info.json").write_text(json.dumps(info,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
