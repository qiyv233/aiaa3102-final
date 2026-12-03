"""Machine-checked parameters and stopping conditions for the course experiment."""
FAMILIES={"headline":["logit","margin","kernel"],"coupon":["tabm","boost","logit","forest"]}
RANGES={"weight":(.05,1),"C":(.005,50),"style":(0,4),"word_max":(1,3),"char_max":(3,6),
        "gamma":(.0001,3),"iterations":(60,350),"leaf":(1,24),"depth":(3,8),"lr":(.015,.25),
        "l2":(.2,30),"width":(32,192),"dropout":(0,.45),"neighbors":(3,61)}
INTEGER={"word_max","char_max","iterations","leaf","depth","width","neighbors"}
BASE={"weight":.4,"C":1,"style":.5,"word_max":2,"char_max":5,"gamma":.1,"iterations":160,
      "leaf":3,"depth":5,"lr":.08,"l2":3,"width":64,"dropout":.15,"view":"full","analyzer":"both","crosses":[],"neighbors":15}

def fields(task,family):
    common=["weight","family"]
    if task=="headline":
        return common+["style","view","analyzer","word_max","char_max"]+(["neighbors"] if family=="neighbors" else ["C"])+(["gamma"] if family=="kernel" else [])
    return common+["crosses"]+{"logit":["C"],"tabm":["width","dropout"],"boost":["iterations","depth","lr","l2"],
                                "hist":["iterations","depth","lr","l2"],"forest":["iterations","leaf"]}[family]

def normalize(task,spec,columns):
    fam=spec.get("family")
    if fam not in FAMILIES[task]: raise ValueError("unsupported family")
    keys=fields(task,fam)
    if set(spec)-set(keys):raise ValueError("fields not used by this family")
    cfg={k:spec.get(k,BASE.get(k)) for k in keys}
    for k,v in cfg.items():
        if k in RANGES:
            low,high=RANGES[k]
            if type(v) not in (int,float) or not low<=v<=high or (k in INTEGER and int(v)!=v):
                raise ValueError(f"out-of-range {k}")
            cfg[k]=int(v) if k in INTEGER else round(v,6)
    if task=="headline":
        if cfg["analyzer"] not in ("word","char","both") or cfg["view"] not in ("full","edges","edit"):
            raise ValueError("unknown text view")
        if cfg["analyzer"]=="word": cfg["char_max"]=BASE["char_max"]
        if cfg["analyzer"]=="char": cfg["word_max"]=BASE["word_max"]
    else:
        pairs=cfg["crosses"]
        if not isinstance(pairs,list) or len(pairs)>4 or not all(isinstance(v,list) and len(v)==2 and
              v[0]!=v[1] and all(isinstance(col,str) and col in columns for col in v) for v in pairs):
            raise ValueError("crosses must be up to four pairs of named input fields")
        cfg["crosses"]=[list(item) for item in sorted(set(tuple(sorted(v)) for v in pairs))]
    return cfg

def may_stop(task,history):
    generated=[r for r in history if r["origin"]=="DeepSeek"]
    if len(generated)<8 or set(r["config"]["family"] for r in history)!=set(FAMILIES[task]):
        return False
    gains=[r["net"] for r in history]
    return max(gains[-3:])<=max([0,*gains[:-3]])

PROMPT="""You design supervised classification experiments. The deployed incumbent is always in the comparison.
Use only the supplied training-fold evidence. The official validation is unavailable. Read the paired changes,
false positives and negatives by slice and recent failed hypotheses. Propose a NEW concrete recipe, with
your own parameter values, text representation or feature crosses, estimator and blending weight. Weight 1
means standalone. Prefer a different error mechanism when the previous idea failed; when a fix works,
isolate the parameter or representation responsible. State the parent ID, the observed error pattern,
the change and a falsifiable predicted change in mistakes. The workflow trains models, so never provide code.
Stopping is optional only when explicitly permitted by stop_allowed. A single worse fold, the size of the
remaining budget or the incumbent leading today is insufficient. Explain why the last distinct attempts
failed to advance the training frontier and why another direction is unlikely to help. Otherwise continue.
Return JSON with action ('try' or 'stop'), parent (an existing id), evidence, hypothesis, prediction (strings)
and config (object). Fields not applicable to your family must be omitted. Never quote individual samples."""
