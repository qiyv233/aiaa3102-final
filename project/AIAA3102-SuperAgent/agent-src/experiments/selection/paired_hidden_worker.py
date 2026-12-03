"""Local Qwen encoder. Cache and settle each new computation under a single transaction."""
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import uuid

import numpy as np
from filelock import FileLock

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"Agent"))
import budget

PROMPT=("Instruct: Represent the editorial framing of this headline, including concrete information, "
        "unanswered questions, emotional language, and what makes the story worth reading.\nQuery: ")
FINGERPRINTS={
    "model.safetensors":"0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd",
    "config.json":"b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9",
    "tokenizer_config.json":"253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0",
    "tokenizer.json":"def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def record(**event):
    target=os.environ.get("AIAA_PAIR_EVENT_LOG")
    if target:
        with Path(target).open("a",encoding="utf8") as stream:
            stream.write(json.dumps(event)+"\n")


def compute(cfg,docs,task):
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",USE_TF="0")
    import torch
    from transformers import AutoModel,AutoTokenizer
    root=Path(cfg["model_dir"])
    if any(digest(root/name)!=expected for name,expected in FINGERPRINTS.items()):
        raise ValueError("Unexpected Qwen weight or tokenizer fingerprint")
    tok=AutoTokenizer.from_pretrained(root,padding_side="left",local_files_only=True,trust_remote_code=False)
    seq=[PROMPT+d for d in docs]
    ids=tok(seq,return_attention_mask=False,padding=False,truncation=False)["input_ids"]
    if max(map(len,ids))>32768:
        raise ValueError("Text exceeds local encoder context")
    tokens=sum(map(len,ids))
    price=Decimal(str(cfg["input_rmb_per_million"]))
    amount=Decimal(tokens)*price/1_000_000
    call=budget.reserve(task,amount,cfg)
    record(event="reserved",call=call,task=task,model=cfg["model"],amount=str(amount),origin="local_embedding")
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=AutoModel.from_pretrained(root,dtype=torch.float16 if device=="cuda" else torch.float32,
                                    attn_implementation="sdpa",local_files_only=True,trust_remote_code=False).to(device).eval()
    last=np.empty((len(docs),1024),np.float16);middle=np.empty_like(last)
    ordered=sorted(range(len(docs)),key=lambda i:len(docs[i]))
    used=0
    with torch.inference_mode():
        for start in range(0,len(docs),32):
            ix=ordered[start:start+32]
            inputs=tok([seq[i] for i in ix],padding=True,return_tensors="pt",return_offsets_mapping=True)
            mask=(inputs.pop("offset_mapping")[:,:,1]>len(PROMPT))&inputs.attention_mask.bool()
            mask[~mask.any(1),-1]=True
            mask=mask.to(device)
            used+=int(inputs.attention_mask.sum())
            states=model(**inputs.to(device),use_cache=False,output_hidden_states=True).hidden_states
            pooled=(states[14].float()*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True)
            last[ix]=torch.nn.functional.normalize(states[-1][:,-1].float()).cpu().numpy()
            middle[ix]=torch.nn.functional.normalize(pooled).cpu().numpy()
    if used!=tokens or not (np.isfinite(last).all() and np.isfinite(middle).all()):
        raise RuntimeError("Unexpected token count or invalid encoder output")
    return last,middle,call,tokens,amount


def run(config,task,namespace,request,result):
    cfg=json.loads(Path(config).read_text(encoding="utf-8-sig"))
    if cfg["model"]!="ops-qwen3-embedding-0.6b" or Decimal(str(cfg["input_rmb_per_million"]))<=0:
        raise ValueError("Expected a priced Qwen3 0.6B encoder")
    if cfg.get("budget_phase","evaluation")=="evaluation" and cfg.get("price_date")!="2026-10-21":
        raise ValueError("Evaluation requires course-date pricing")
    docs=json.loads(request.read_text(encoding="utf8"))
    if not docs or not all(isinstance(d,str) for d in docs):
        raise ValueError("A nonempty string manifest is required")
    keys=[hashlib.sha256(d.encode()).digest() for d in docs]
    if len(set(keys))!=len(docs):
        raise ValueError("Input must contain unique document texts")
    dest=Path(cfg["cache_dir"])
    dest.mkdir(parents=True,exist_ok=True)
    identity=[task,namespace,cfg.get("budget_phase","evaluation"),digest(Path(__file__)),cfg["price_source"],
              str(cfg["input_rmb_per_million"]),os.getenv("AIAA_BUDGET_DB","default")]
    cache=dest/(hashlib.sha256(json.dumps(identity).encode()).hexdigest()+".sqlite")
    with FileLock(str(cache)+".lock",timeout=240):
        db=budget.connect()
        try:
            db.execute("attach database ? as localcache",(str(cache.resolve()),))
            with db:
                db.execute("create table if not exists localcache.features (key blob primary key, last blob, middle blob, call integer, receipt text)")
            records={}
            for key in keys:
                row=db.execute("select f.last,f.middle from localcache.features f join main.calls c on c.id=f.call and c.request_id=f.receipt where f.key=? and c.task=? and c.state='settled'",(key,task)).fetchone()
                if row:
                    records[key]=row
            missing=[i for i,key in enumerate(keys) if key not in records]
            if missing:
                last,mid,call,tokens,cost=compute(cfg,[docs[i] for i in missing],task)
                receipt="local-qwen-"+namespace+"-"+uuid.uuid4().hex
                fresh=[(keys[i],last[j].tobytes(),mid[j].tobytes(),call,receipt) for j,i in enumerate(missing)]
                with db:
                    db.execute("begin immediate")
                    updated=db.execute("update main.calls set amount=?,state='settled',prompt_tokens=?,completion_tokens=0,request_id=? where id=? and task=? and state='reserved'",
                                       (str(cost),tokens,receipt,call,task))
                    if updated.rowcount!=1:
                        raise RuntimeError("Budget reservation lost")
                    db.executemany("insert or replace into localcache.features values(?,?,?,?,?)",fresh)
                record(event="settled",call=call,amount=str(cost),model=cfg["model"],request_id=receipt,
                       task=task,origin="local_embedding",usage=dict(prompt_tokens=tokens,completion_tokens=0))
                records.update({key:(a,b) for key,a,b,_,_ in fresh})
        finally:
            db.close()
    a,b=[np.stack([np.frombuffer(records[k][col],dtype=np.float16) for k in keys]) for col in (0,1)]
    np.savez(result,last=a,middle=b,digest=digest(request))


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2],sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]))
