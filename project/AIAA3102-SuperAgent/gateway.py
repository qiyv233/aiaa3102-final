"""Campus transport. No key enters a source file, log, prompt, or model."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from decimal import Decimal
from filelock import FileLock
import budget

ROOT=Path(__file__).resolve().parent
SITE=json.loads((ROOT/'local.json').read_text(encoding='utf8'))
RATE=dict(model='DeepSeek-V4.1-Flash',price_source='project course-date Flash peak 2/8, development comparison',input_rmb_per_million=2,output_rmb_per_million=8,budget_phase='evaluation')
def dump(path,obj):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf8');tmp.replace(path)
def append(path,obj):
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(obj,ensure_ascii=False)+'\n')
def carry(task):
    dbfile=Path(os.environ['AIAA_BUDGET_DB'])
    with FileLock(str(dbfile)+'.carry'):
        old=Path(SITE['anchor_run'])/'budget.sqlite3'
        with sqlite3.connect(old.as_uri()+'?mode=ro',uri=True) as db:
            raw=db.execute("SELECT amount FROM calls WHERE task=? AND state='settled'",(task,)).fetchall()
        used=sum((Decimal(str(v[0])) for v in raw),Decimal(0))
        with budget.connect() as db:
            if used and not db.execute("SELECT 1 FROM calls WHERE task=? AND request_id='carry-anchor'",(task,)).fetchone():
                db.execute("INSERT INTO calls(task,amount,state,model,source,input_rate,output_rate,prompt_tokens,completion_tokens,request_id,phase) VALUES(?,?,'settled','prior local encoder','carried development usage','5','0',0,0,'carry-anchor','evaluation')",(task,str(used)))
def request_json(cfg,messages,ledger,task):
    helper=os.environ.get("AIAA_CAMPUS_HELPER","")
    if not helper or not Path(helper).is_file():raise RuntimeError("Campus helper unavailable")
    if cfg.get("carry_anchor", False):
        carry(task)
    base=ledger.parent/'gateway';base.mkdir(exist_ok=True)
    prompt='Return one JSON object only.\n'+'\n'.join(m['role']+'\n'+m['content'] for m in messages)
    fingerprint=hashlib.sha256(prompt.encode()).hexdigest()
    req,reply,rec=[base/(fingerprint+s) for s in ('.input.json','.response.json','.receipt.json')]
    if not rec.exists():
        if req.exists():raise RuntimeError('Unresolved gateway attempt; inspect its receipt before retrying.')
        limit=SITE['max_tokens']
        rid=budget.reserve(task,Decimal(1048576*2+limit*8)/1000000,RATE)
        dump(req,dict(model=RATE['model'],prompt=prompt,max_tokens=limit))
        proc=subprocess.run([helper,'--request',str(req),str(reply)],timeout=150)
        ans=json.loads(reply.read_text(encoding='utf-8-sig')) if reply.exists() else {}
        if proc.returncode or 'usage' not in ans or not ans.get('id'):
            raise RuntimeError('Campus request did not return billable usage: '+str(ans.get('error','no receipt'))[:180])
        if (ans.get("requested_model") != RATE["model"] or
            ans.get("returned_model") not in {RATE["model"], RATE["model"]+"-1017"}):
            raise RuntimeError("Wrong model in campus response; reservation held for reconciliation")
        u=ans.get('usage')
        if not isinstance(u,dict):raise RuntimeError('Missing usage details; reservation held')
        n,m=u.get('prompt_tokens'),u.get('completion_tokens')
        if type(n) is not int or type(m) is not int or not(0<n<=1048576 and 0<=m<=limit):
            raise RuntimeError('Usage outside reserved bounds')
        charge=Decimal(2*n+8*m)/1000000
        budget.settle(rid,charge,n,m,ans['id'])
        receipt=dict(task=task,request_sha256=fingerprint,provider='HKUST(GZ)',requested=ans['requested_model'],returned=ans['returned_model'],request_id=ans['id'],input=n,output=m,standard_peak_rmb=str(charge))
        dump(rec,receipt);append(ledger,receipt)
    else:
        ans=json.loads(reply.read_text(encoding='utf-8-sig'))
        saved=json.loads(rec.read_text(encoding='utf-8-sig'))
        if (saved.get("task")!=task or saved.get("request_sha256")!=fingerprint or
            saved.get("request_id")!=ans.get("id") or not saved.get("request_id")):
            raise RuntimeError("Cached receipt does not match this task and response")
    if (ans.get("requested_model") != RATE["model"] or
        ans.get("returned_model") not in {RATE["model"], RATE["model"]+"-1017"}):
        raise RuntimeError("Campus response did not identify the permitted DeepSeek Flash model")
    if not isinstance(ans.get("answer"), str):raise RuntimeError("Missing planner content; usage recorded")
    body=ans['answer'].strip()
    if body.startswith('```'):
        lines=body.splitlines()
        if len(lines)<3 or lines[-1].strip()!='```':raise RuntimeError("Malformed JSON fence; usage recorded")
        body='\n'.join(lines[1:-1])
    try:
        result=json.loads(body)
        if not isinstance(result,dict):raise ValueError('Expected a JSON object')
        return result
    except (ValueError,AssertionError):
        raise RuntimeError('Planner returned invalid JSON; usage recorded.')


