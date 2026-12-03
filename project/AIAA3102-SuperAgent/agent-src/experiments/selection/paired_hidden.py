"""Optional pairwise text estimator with a separately provisioned, metered local Qwen encoder."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from contextvars import ContextVar

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from paired_text import pair_estimator

NAME="pair_qwen_hidden"
CONFIG_ENV="AIAA_PAIR_ENCODER_CONFIG"
TRAINING=ContextVar("pair_encoder_training",default=None)


def vectors(frame,task,run):
    if frame.shape[1]!=2:
        raise ValueError("Expected two text fields")
    values=frame.fillna("").astype(str).to_numpy()
    unique,inv=np.unique(values,return_inverse=True)
    if len(unique)==0:
        empty=np.empty((0,1024),dtype=np.float32)
        return empty,empty
    cfg_path=Path(os.environ[CONFIG_ENV]).resolve()
    cfg=json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    env=dict(os.environ)
    current=TRAINING.get()
    if current and current[:2]==(task,run):
        env["AIAA_PAIR_EVENT_LOG"]=str(current[2])
    if cfg.get("python_library"):
        env["PYTHONPATH"]=os.pathsep.join([str(Path(cfg["python_library"]).resolve()),env.get("PYTHONPATH","")])
    worker=Path(__file__).with_name("paired_hidden_worker.py")
    with tempfile.TemporaryDirectory(prefix="aiaa-pair-") as tmp:
        tmp=Path(tmp)
        request=tmp/"texts.json"
        request.write_text(json.dumps(unique.tolist(),ensure_ascii=False),encoding="utf8")
        result=tmp/"vectors.npz"
        subprocess.run([cfg["python"],"-B",str(worker),str(cfg_path),task,run,str(request),str(result)],check=True,env=env)
        with np.load(result,allow_pickle=False) as f:
            if f["digest"].item()!=hashlib.sha256(request.read_bytes()).hexdigest():
                raise ValueError("Local encoder returned a different manifest")
            a,b=inv.reshape(values.shape).T
            outputs=[]
            for key in ("last","middle"):
                bank=f[key].astype(np.float32)
                if bank.shape!=(len(unique),1024) or not np.isfinite(bank).all():
                    raise ValueError("Invalid local embeddings")
                outputs.append(bank[a]-bank[b])
    return outputs


def joint_design(lex,last):
    return sparse.hstack([lex,3.5*last],format="csr",dtype=np.float64)


class PairedHidden:
    def __init__(self,task,run):
        self.task=task
        self.run=run

    def fit(self,x,y):
        self.classes_=np.unique(y)
        if len(self.classes_)!=2:
            raise ValueError("Two preference labels required")
        target=(np.asarray(y)==self.classes_[1]).astype(int)
        last,middle=vectors(x,self.task,self.run)
        self.base=pair_estimator("pair_hybrid",113).fit(x,target)
        lexical=self.base.steps[0][1].transform(x)
        self.joint=LogisticRegression(C=1,solver="liblinear",dual=True,fit_intercept=False,tol=.0003,
                                      max_iter=1200,random_state=113).fit(joint_design(lexical,last),target)
        self.mid=LogisticRegression(C=3,solver="liblinear",fit_intercept=False,random_state=113).fit(middle,target)
        return self

    def predict_proba(self,x):
        if not len(x):
            return np.empty((0,2))
        last,middle=vectors(x,self.task,self.run)
        lexical=self.base.steps[0][1].transform(x)
        p0=self.base.steps[1][1].predict_proba(lexical)[:,1]
        p1=self.joint.predict_proba(joint_design(lexical,last))[:,1]
        p2=self.mid.predict_proba(middle)[:,1]
        p=.4*(.4*p0+.6*p1)+.6*p2
        return np.column_stack([1-p,p])
