"""Re-rank the entire historic recipe library against the current anchor before any joint nomination."""
from workflow import ROOT,OUT,SITE,NAMES,prepare,steps,read,dump
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np

def score(t):
    d,spec,x,y,roles,p,key,anchor,slope=prepare(t)
    hist=Path(SITE['workspace'])/'outputs/course-routed-dec02'/t
    meta=read(ROOT/'audit'/(t+'-historical-combination.json'))
    lookup={r['id']:r for r in [*read(hist/'warmup-history.json'),*read(hist/'history.json')]}
    candidates=sorted(meta['trials'],key=lambda v:(-v['new_net'],v['id']))
    chosen=[]
    for row in candidates:
        cfg=lookup[row['id']]['config']
        if cfg not in [lookup[c['id']]['config'] for c in chosen]:chosen.append(row)
        if len(chosen)==3:break
    out=ROOT/'archive-rerank'/t;out.mkdir(exist_ok=True,parents=True)
    dump(out/'nomination-before-fourfold.json',dict(method='Three highest two-fold gains on current anchor, deduplicated by normalized recipe',selected=[c['id'] for c in chosen]))
    oldref=Path(SITE['workspace'])/'outputs/full-rehearsal-eb73166/course'/t/'ranking.npz'
    with np.load(oldref) as a:
        orig=np.full(len(y),np.nan);orig[a['row']-1]=a[read(hist/'baseline.json')['name']][:,1]
    first=np.concatenate([np.flatnonzero(roles==j) for j in (0,1)])
    order=np.concatenate([np.flatnonzero(roles==j) for j in range(4)])
    results=[]
    for item in chosen:
        name=item['id'];cfg=lookup[name]['config'];weight=cfg['weight']
        mixed=np.load(hist/(name+'.npy'))+(1-weight)*(p[first]-orig[first])
        val=np.r_[mixed,steps.fit_folds(t,cfg,x,y,roles,p,[2,3])]
        delta=((val>.5)==y[order]).astype(int)-((p[order]>.5)==y[order])
        gains=[int(delta[roles[order]==j].sum()) for j in range(4)]
        assert sum(gains[:2])==item['new_net']
        np.savez_compressed(out/(name+'.npz'),row=order+1,probability=val,truth=y[order])
        results.append(dict(id=name,config=cfg,net=sum(gains),fold_net=gains,qualifies=bool(delta.mean()>=.005 and sum(v>0 for v in gains)>=3)))
    dump(out/'fourfold.json',results);print(t,[(r['id'],r['net']) for r in results],flush=True)
if __name__=='__main__':
    with threadpool_limits(2):
        for task in NAMES:score(task)

