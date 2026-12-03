from pathlib import Path
import json, numpy as np
from paired_text import similar_wording
from proposal_models import ProposalModel
from rules import BASE,FAMILIES,RANGES,PROMPT,fields,may_stop,normalize
from gateway import request_json
def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))

def save(file,val):
    temp=file.with_suffix(".writing")
    temp.write_text(json.dumps(val,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    temp.replace(file)

def journal(path,entry):
    with path.open("a",encoding="utf8") as f:f.write(json.dumps(entry,ensure_ascii=False)+"\n")

def err_report(task,x,y,p,base):
    pred=p>.5
    ref=base>.5
    masks={"all":np.ones(len(y),bool),"uncertain_reference":np.abs(base-.5)<.1,
           "confident_reference":np.abs(base-.5)>=.25}
    if task=="headline":
        near=similar_wording(x)
        lengths=x.iloc[:,0].str.len()-x.iloc[:,1].str.len()
        masks.update(similar=near,different=~near,A_longer_15=lengths.to_numpy()>15,
                     B_longer_15=lengths.to_numpy() < -15,
                     only_A_question=x.iloc[:,0].str.contains(r"\?",regex=True).to_numpy() & ~x.iloc[:,1].str.contains(r"\?",regex=True).to_numpy())
    else:
        for name in ("coupon","expiration","time"):
            for value in sorted(x[name].dropna().unique()):
                masks[f"{name}={value}"]=(x[name]==value).to_numpy()
    report={}
    for k,m in masks.items():
        if m.sum()<16:continue
        correct=pred==y
        report[k]=dict(n=int(m.sum()),FP=int((m&pred&(y==0)).sum()),FN=int((m&~pred&(y==1)).sum()),
                       fixed=int((m&(ref!=y)&correct).sum()),lost=int((m&(ref==y)&~correct).sum()))
    return report

def fit_folds(task,cfg,x,y,roles,base,folds):
    vals=[]
    for f in folds:
        tr=(roles>=0)&(roles!=f); va=roles==f
        model=ProposalModel(task,cfg).fit(x.loc[tr],y[tr])
        p=model.prob(x.loc[va])
        assert len(p)==sum(va) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
        vals.append((1-cfg["weight"])*base[va]+cfg["weight"]*p)
    return np.concatenate(vals)

def probe(task,cfg,identifier,origin,x,y,roles,base):
    d=OUT/task
    order=np.concatenate([np.flatnonzero(roles==f) for f in (0,1)])
    p=fit_folds(task,cfg,x,y,roles,base,[0,1])
    np.save(d/(identifier+".npy"),p)
    err=err_report(task,x.iloc[order],y[order],p,base[order])
    s=err["all"]
    return dict(id=identifier,origin=origin,config=cfg,net=s["fixed"]-s["lost"],errors=err,
                fold_net=[int((((p>.5)==y[order]).astype(int)-((base[order]>.5)==y[order]))[roles[order]==f].sum()) for f in (0,1)])

def planning(task,x,baseline,history,task_hash,iteration):
    d=OUT/task
    route=read(d/"route.json") if (d/"route.json").exists() else None
    missing=set(FAMILIES[task])-{r["config"]["family"] for r in history}
    allowed=sorted(missing) if missing and iteration>=4 else FAMILIES[task]
    if route and iteration<=2:
        allowed=[route["priority"][iteration-1]]
    summaries=[{k:r[k] for k in ("id","config","net","fold_net")} for r in history]
    payload=dict(task=task,columns=list(x),metric="accuracy",baseline_name=NAMES[task],
      baseline_errors=baseline,history=summaries,last_trial_errors=history[-1]["errors"] if history else baseline,
      best_trial_errors=max(history,key=lambda r:r["net"])["errors"] if history else baseline,
      current_round=iteration,remaining_directions=sorted(missing),allowed_families=allowed,
      fields={f:fields(task,f) for f in allowed},ranges=RANGES,defaults=BASE,
      views=["full","edit","edges"],analyzers=["both","char","word"],stop_allowed=may_stop(task,history),
      design="Compose the listed primitives. Crosses are arbitrary pairs of input fields; use up to four. Kernel is an antisymmetric Nystroem RBF text model. Distinct parameters and crosses are trained on demand.")
    prior=read(d/"warmup-history.json") if (d/"warmup-history.json").exists() else []
    if route:
        payload.update(task_assessment=route,starting_experiments=[{k:r[k] for k in ("id","config","net","fold_net")} for r in prior],
                       first_phase_note="Use this training-only history for context. Propose unseen recipes. The first two rounds implement your priority order.")
    messages=[{"role":"system","content":PROMPT},{"role":"user","content":json.dumps(payload)}]
    cfg={"model":"DeepSeek-V4.1-Flash"}
    for attempt in range(4):
        try:
            reply=request_json(cfg,messages,d/"receipts.jsonl",task_hash)
        except RuntimeError as exc:
            if not str(exc).startswith("Planner returned "):raise
            journal(d/"proposals.jsonl",dict(iteration=iteration,attempt=attempt+1,error=str(exc)))
            messages.append({"role":"user","content":"Return one compact valid JSON object, with double-quoted keys. No markdown, explanation outside JSON or nested quotation marks in prose."})
            continue
        journal(d/"proposals.jsonl",dict(iteration=iteration,attempt=attempt+1,reply=reply))
        try:
            if any(not isinstance(reply.get(k),str) or not reply[k].strip() for k in ("parent","evidence","hypothesis","prediction")):
                raise ValueError("Missing parent/evidence/hypothesis/prediction")
            if reply["parent"] not in {"baseline",NAMES[task],*(r["id"] for r in [*history,*prior])}:raise ValueError("Use existing parent ID or baseline")
            if reply.get("action")=="stop" and may_stop(task,history):return None
            if reply.get("action")!="try":raise ValueError("Continue with action try; stop conditions unmet")
            recipe=normalize(task,reply["config"],list(x))
            if recipe["family"] not in allowed or any(r["config"]==recipe for r in [*history,*prior]):raise ValueError("Use a new combination in allowed_families")
            return recipe
        except (TypeError,ValueError,KeyError,AttributeError) as exc:
            messages += [{"role":"assistant","content":json.dumps(reply)},{"role":"user","content":str(exc)}]
    raise RuntimeError("Four invalid replies; no synthetic proposal substituted")