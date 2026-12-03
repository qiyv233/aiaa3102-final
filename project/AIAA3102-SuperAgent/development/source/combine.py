"""Choose across two measured libraries on training folds, then publish exactly one protected bundle."""
import os,sys,shutil,json
from pathlib import Path
import numpy as np,joblib
from workflow import ROOT,OUT,SITE,NAMES,prepare,read,dump,sha,ProposalModel,ProtectedBlend,fit_one,save_bundle,CalibratedBinary,TRAINING
from library_rerank import score

def publish(t):
    out=ROOT/'final'/t
    out.mkdir(exist_ok=True,parents=True)
    if (out/'lock.json').exists():
        assert sha(out/'model.joblib')==read(out/'lock.json')['sha256'];return
    d,spec,x,y,roles,p,key,anchor,slope=prepare(t)
    lock=read(d/'lock.json');n=read(d/'nomination.json');history={v['id']:v for v in read(d/'history.json')}
    if not (ROOT/'archive-rerank'/t/'fourfold.json').exists():score(t)
    a=read(ROOT/'archive-rerank'/t/'fourfold.json')
    candidates=[dict(v,origin='archive') for v in a]
    candidates.extend(dict(v,origin='live',config=history[v['id']]['config']) for v in n['ranking'])
    minimum=int(np.ceil(.005*np.sum(roles>=0)))
    def valid(v):return v['net']>=minimum and sum(i>0 for i in v['fold_net'])>=3
    ranked=sorted((v for v in candidates if valid(v)),key=lambda v:(-v['net'],v['origin']!='live',v['id']))
    from review_gates import review
    dump(out/'planner-review.json',review(d,key,int(sum(roles>=0)),candidates,ranked,NAMES[t]))
    choice=ranked[0] if ranked else None
    dump(out/'combined-nomination.json',dict(candidates=candidates,minimum_net=minimum,minimum_positive_folds=3,nominee=choice))
    source=anchor;final=NAMES[t];confirm=None
    if choice and choice['origin']=='live':
        assert n['nominee']==choice['id']
        source=d/'model.joblib';final=lock['winner'];confirm=lock['confirmation']
    elif choice:
        tr,te=roles>=0,roles<0
        if t=='headline':TRAINING.set((key,'confirm',out/'encoder-events.jsonl'))
        fitted=fit_one(NAMES[t],'pair' if t=='headline' else 'categorical',x.loc[tr],y[tr].astype(str),np.array(['0','1']))
        b=CalibratedBinary(fitted,slope).predict_proba(x.loc[te])[:,1]
        cfg=choice['config'];weight=cfg['weight']
        q=(1-weight)*b+weight*ProposalModel(t,cfg).fit(x.loc[tr],y[tr]).prob(x.loc[te])
        gain=((q>.5)==y[te]).astype(int)-((b>.5)==y[te])
        confirm=dict(rows=len(gain),net=int(gain.sum()),fixed=int(sum(gain==1)),lost=int(sum(gain==-1)))
        np.savez_compressed(out/'confirmation.npz',row=np.flatnonzero(te)+1,base=b,proposed=q,truth=y[te])
        if gain.mean()>=.005:
            final='archive-'+choice['id'];model=ProtectedBlend(joblib.load(anchor),ProposalModel(t,cfg).fit(x,y),weight)
            save_bundle(out/'model.joblib',spec,np.array(['0','1']),{final:model},'full_refit')
            source=None
    if source:shutil.copy2(source,out/'model.joblib')
    rs=[json.loads(i) for i in (d/'receipts.jsonl').read_text(encoding='utf8').splitlines()]
    if not rs or len({i['request_id'] for i in rs})!=len(rs):raise RuntimeError('Invalid live receipts')
    from decimal import Decimal
    rec=dict(winner=final,sha256=sha(out/'model.joblib'),anchor_sha256=sha(anchor),matches_measured_anchor=(sha(out/'model.joblib')==sha(anchor)),final_confirmation=confirm,live_rounds=len(history),live_calls=len(rs),live_standard_peak_rmb=str(sum(Decimal(v['standard_peak_rmb']) for v in rs)),combined_minimum_net=minimum)
    dump(out/'lock.json',rec);print(t,rec,flush=True)
if __name__=='__main__':
    os.environ['AIAA_BUDGET_DB']=str(OUT/'joint-budget.sqlite3');os.environ['AIAA_COMBINED_BUDGET']='1'
    os.environ.setdefault('AIAA_PAIR_ENCODER_CONFIG',str(Path(SITE['anchor_run'])/'encoder.json'))
    publish(sys.argv[1])

