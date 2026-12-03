"""Ask the live planner to interpret the joint four-fold evidence; validate its numerical claims."""
import json
from gateway import request_json
from pathlib import Path
def review(d,key,rows,candidates,eligible,reference):
    cards=json.loads((Path(__file__).resolve().parent/'method-sources.json').read_text())
    evidence={v['origin']+'/'+v['id']:{'net':v['net'],'folds':v['fold_net']} for v in candidates}
    best=max(v['net'] for v in candidates)
    expected=sorted(v['origin']+'/'+v['id'] for v in eligible)
    payload=dict(rows=rows,metric='accuracy',incumbent=reference,measured_results=evidence,minimum_net=(rows+199)//200,minimum_positive_folds=3,methods=cards)
    msg=[dict(role='system',content='Review the real training-only results. Apply BOTH gates. Reply JSON keys eligible (list of exact stream/ID keys that pass both), best_net (integer), interpretation (concise explanation distinguishing references from empirical gains), source_id (one methods key). Do not recommend using public labels or claim a new accuracy on public data.'),dict(role='user',content=json.dumps(payload))]
    for _ in range(3):
        ans=request_json({},msg,d/'receipts.jsonl',key)
        if sorted(ans.get('eligible',[]))==expected and ans.get('best_net')==best and ans.get('source_id') in cards and ans.get('interpretation'):
            return dict(reply=ans,verified=True,source=cards[ans['source_id']])
        msg.append(dict(role='user',content='Recalculate best_net and the two explicit gates from the supplied integer counts. Return the exact stream/ID keys.'))
    raise RuntimeError('Planner interpretation could not be verified')

