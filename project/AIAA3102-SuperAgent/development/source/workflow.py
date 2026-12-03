"""Review the training contract and run a live protected-challenger search for either released task."""
import argparse,hashlib,json,os,sys,shutil,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
from filelock import FileLock
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'agent-src/experiments/selection'),str(ROOT/'agent-src/Agent')]
import trial_steps as steps
from gateway import request_json,SITE,dump
from rules import FAMILIES,normalize,may_stop
from models import load_xy,groups,sha,fit_one,save_bundle
from proposal_models import ProposalModel,ProtectedBlend
from research_workflows import CARDS
from calibrated_binary import CalibratedBinary
from paired_hidden import TRAINING
FAMILIES['headline']=['logit','margin','kernel','neighbors']
FAMILIES['coupon']=['boost','forest','logit','hist','tabm']
NAMES={'headline':'pair_qwen_hidden','coupon':'profile_response_pool'}
OUT=ROOT/'run'
steps.OUT=OUT;steps.NAMES=NAMES
read=steps.read
windows={'headline':'headline_A/headline_B, win probability for the first option','coupon':'coupon acceptance from trip and survey fields'}
def prepare(t):
    d=OUT/t;d.mkdir(parents=True,exist_ok=True)
    base=Path(SITE['anchor_run'])/'training'/t
    spec=read(base/'task.json');intake=read(base/'intake.json')
    names=[spec['train']]+([spec['train_labels']] if t=='coupon' else [])
    expected={a['file']:a['sha256'] for a in intake['opened']}
    assert set(expected)==set([*names,intake['readme']])
    with zipfile.ZipFile(SITE['archive']) as z:
        for n in expected:
            b=z.read(n);assert hashlib.sha256(b).hexdigest()==expected[n]
            target=OUT/'inputs'/n;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b)
    dump(d/'input-audit.json',dict(members=expected,role='training and README only'))
    x,y=load_xy(spec,OUT/'inputs','train');y=y.astype(int)
    part=pd.read_csv(base/'partition.csv')
    g=groups(x,'pair' if t=='headline' else 'categorical')
    roles=part.ranking_fold.to_numpy()
    np.testing.assert_array_equal(part.group,g); assert part.groupby('group').ranking_fold.nunique().max()==1
    result=read(base/'result.json')
    assert result['stage']=='full_refit' and result['selected']==[NAMES[t]]
    ranking=base/'ranking.npz'; assert sha(ranking)==read(base/'challenger.json')['ranking_sha256']
    deployed=Path(SITE['anchor_run'])/'scoring'/t/'model.joblib'
    lock=read(Path(SITE['anchor_run'])/'freeze.json')['tasks'][t]
    assert sha(deployed)==lock['model_sha256'] and sha(base/'model.joblib')==lock['base_sha256']
    with np.load(ranking) as a:
        ids=a['row']-1
        np.testing.assert_array_equal(ids,np.flatnonzero(roles>=0));np.testing.assert_array_equal(a['actual_index'],y[ids]);np.testing.assert_array_equal(a['fold'],roles[ids])
        p=np.full(len(y),np.nan);p[ids]=expit(lock['slope']*logit(np.clip(a[NAMES[t]][:,1],1e-12,1-1e-12)))
    return d,spec,x,y,roles,p,expected[spec['train']],deployed,lock['slope']
def route(t,d,spec,x,y,roles,key):
    file=d/'route.json'
    if file.exists():return read(file)
    data=dict(columns=list(x),label=spec['target'],contract_metric=spec['metric'],rows=len(x),n_ranking=int(sum(roles>=0)),classes=np.bincount(y[roles>=0]).tolist(),available_families=FAMILIES[t],workflow_cards={k:v['use'] for k,v in CARDS.items()})
    # No row-level text, survey values or public results leave the machine.
    msgs=[dict(role='system',content='Read this parsed training contract and choose a plan. Return strict JSON keys target, metric, grouping (shared_text_components or identical_feature_rows), priority (permutation of available family IDs), rationale, rejection_evidence, workflows (list of applicable card names). Use exact labels and family IDs; consider overfit, complementary errors, and a cheap alternative. No sample records are supplied.'),dict(role='user',content=json.dumps(data))]
    for _ in range(3):
        v=request_json({},msgs,d/'receipts.jsonl',key)
        if v.get('target')==spec['target'] and v.get('metric')==spec['metric'] and v.get('grouping')==('shared_text_components' if t=='headline' else 'identical_feature_rows') and sorted(v.get('priority',[]))==sorted(FAMILIES[t]) and v.get('rejection_evidence') and v.get('rationale') and isinstance(v.get('workflows'),list) and set(v['workflows'])<=set(CARDS):
            dump(file,v);return v
        msgs.append(dict(role='user',content='The task contract check failed. Use the exact target, metric, consistent grouping, all family IDs once, and workflow-card names only. Last reply: '+json.dumps(v)))
    raise RuntimeError('No valid routed plan.')
def train(t):
    d,spec,x,y,roles,p,key,anchor,slope=prepare(t)
    if (d/'lock.json').exists():return
    plan=route(t,d,spec,x,y,roles,key)
    if 'retrieve' in plan.get('workflows',[]):
        plan['method_sources']=read(ROOT/'method-sources.json')
        dump(d/'route.json',plan)
    warm=d/'history.json';history=read(warm) if warm.exists() else []
    order=np.concatenate([np.flatnonzero(roles==f) for f in (0,1)])
    baseline=steps.err_report(t,x.iloc[order],y[order],p[order],p[order])
    reason='maximum 12 generated trials'
    for i in range(len(history)+1,13):
        cfg=steps.planning(t,x,baseline,history,key,i)
        if cfg is None:
            assert may_stop(t,history);reason='coverage and plateau, accepted DeepSeek stop';break
        trial=steps.probe(t,cfg,f'R{i}','DeepSeek',x,y,roles,p)
        history.append(trial);dump(warm,history);print(t,i,cfg['family'],trial['fold_net'],flush=True)
    assert len(history)>=8 and set(v['config']['family'] for v in history)==set(FAMILIES[t])
    finalists=sorted(history,key=lambda h:-h['net'])[:3]
    order=np.concatenate([np.flatnonzero(roles==f) for f in range(4)])
    ranking=[];eligible=[]
    for f in finalists:
        v=np.concatenate([np.load(d/(f['id']+'.npy')),steps.fit_folds(t,f['config'],x,y,roles,p,[2,3])])
        diff=((v>.5)==y[order]).astype(int)-((p[order]>.5)==y[order])
        gains=[int(diff[roles[order]==k].sum()) for k in range(4)]
        ranking.append(dict(id=f['id'],net=int(sum(gains)),fold_net=gains))
        np.savez_compressed(d/(f['id']+'-fourfold.npz'),row=order+1,probability=v,truth=y[order])
        if diff.mean()>=.005 and sum(n>0 for n in gains)>=3:eligible.append((sum(gains),f))
    nominee=max(eligible,key=lambda a:a[0])[1] if eligible else None
    dump(d/'nomination.json',dict(stop_reason=reason,ranking=ranking,nominee=nominee and nominee['id']))
    passed=False;confirmation=None
    if nominee:
        tr,te=roles>=0,roles<0
        if t=='headline':TRAINING.set((key,'confirm',d/'encoder-events.jsonl'))
        fitted=fit_one(NAMES[t],'pair' if t=='headline' else 'categorical',x.loc[tr],y[tr].astype(str),np.array(['0','1']))
        b=CalibratedBinary(fitted,slope).predict_proba(x.loc[te])[:,1]
        cfg=nominee['config'];weight=cfg['weight']
        q=(1-weight)*b+weight*ProposalModel(t,cfg).fit(x.loc[tr],y[tr]).prob(x.loc[te])
        gain=((q>.5)==y[te]).astype(int)-((b>.5)==y[te])
        confirmation=dict(rows=len(gain),net=int(gain.sum()),fixed=int(sum(gain==1)),lost=int(sum(gain==-1)))
        passed=float(gain.mean())>=.005
        np.savez_compressed(d/'confirmation.npz',row=np.flatnonzero(te)+1,truth=y[te],base=b,candidate=q)
    if passed:
        cfg=nominee['config'];model=ProtectedBlend(joblib.load(anchor),ProposalModel(t,cfg).fit(x,y),cfg['weight'])
        save_bundle(d/'model.joblib',spec,np.array(['0','1']),{nominee['id']:model},'full_refit')
    else:shutil.copy2(anchor,d/'model.joblib')
    dump(d/'lock.json',dict(task=t,anchor=NAMES[t],rounds=len(history),families=sorted(set(v['config']['family'] for v in history)),winner=nominee['id'] if passed else NAMES[t],confirmation=confirmation,sha256=sha(d/'model.joblib'),anchor_sha256=sha(anchor)))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=list(NAMES))
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    os.environ['AIAA_BUDGET_DB']=str(OUT/'joint-budget.sqlite3')
    os.environ['AIAA_COMBINED_BUDGET']='1'
    if not os.getenv('AIAA_PAIR_ENCODER_CONFIG'):
        os.environ['AIAA_PAIR_ENCODER_CONFIG']=str(Path(SITE['anchor_run'])/'encoder.json')
    with FileLock(str(OUT/(args.task+'.lock')),timeout=0),threadpool_limits(2):train(args.task)

