"""Run both released tasks from training files, then score the public splits."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from zipfile import ZipFile

BASE=Path(__file__).resolve().parent
APP=BASE/"AIAA3102-SuperAgent"
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def write(path,value):
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")
    temporary.replace(path)
def hash_file(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def command(args,env,log=None):
    subprocess.run([sys.executable,"-B",str(APP/"main.py"),*map(str,args)],cwd=APP,env=env,check=True,stdout=log,stderr=subprocess.STDOUT if log else None)
def main():
    import numpy as np
    import pandas as pd
    cfg=read(BASE/"runtime.json")
    archive=BASE/"课程数据"/"final_project_tasks.zip"
    if hash_file(archive)!=cfg["archive_sha256"]:raise RuntimeError("课程数据压缩包校验失败")
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",AIAA_CAMPUS_HELPER=str(BASE/"本机运行"/"CampusApi.exe"),OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2",OMP_NUM_THREADS="2")
    if not Path(env["AIAA_CAMPUS_HELPER"]).is_file():raise RuntimeError("缺少校园助手")
    command(["verify"],env)
    if "--verify" in sys.argv:
        print("程序和原始数据校验通过。");return
    run=BASE/"运行记录"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True)
    db=run/"usage.sqlite3"
    env.update(AIAA_BUDGET_DB=db.as_posix(),AIAA_PAIR_ENCODER_CONFIG=str(BASE/"本机运行"/"encoder.json"))
    print("本次运行目录",run,flush=True)
    tasks={}
    with ZipFile(archive) as z:
        for t in ("headline","coupon"):
            spec=read(APP/"logs"/t/"task.json")
            members=[spec["train"]]+([spec["train_labels"]] if "train_labels" in spec else [])
            folder=Path(spec["train"]).parent
            members += [n for n in z.namelist() if Path(n).parent==folder and Path(n).name.lower()=="readme.md"]
            for n in members:
                if Path(n).name.lower() not in {"readme.md","train.csv","c_train.npy","y_train.npy"}: raise ValueError(n)
                z.extract(n,run/"训练输入")
            tasks[t]=(spec,run/"训练输入"/folder)
    def train(t):
        spec,inputs=tasks[t]
        args=["solve","--data",inputs,"--out",run/t,"--planner","required","--actions","3"]
        args+=["--require-encoder"] if t=="headline" else ["--trust-object-features"]
        print(t,"开始训练；详细进度见",run/t/"primary/events.jsonl",flush=True)
        with (run/(t+".log")).open("w",encoding="utf8") as stream:command(args,env,stream)
        status=read(run/t/"planner-status.json")
        if status["state"]!="scored" or status["scored_proposals"]<1:raise RuntimeError(t+" 缺少 DeepSeek 有效评分")
        print(t,"锁定模型，DeepSeek 有效方案数",status["scored_proposals"],flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(train,tasks))
    report={}
    for t,(spec,_) in tasks.items():
        held=BASE/"课程数据"/spec["validation"]
        if t=="headline":
            data=pd.read_csv(held)
            y=data[spec["target"]].to_numpy(int)
            features=run/"headline-features.csv"
            data[spec["features"]].to_csv(features,index=False)
        else:
            features=held
            y=np.load(BASE/"课程数据"/spec["validation_labels"],allow_pickle=False).ravel()
        dest=run/(t+"-public.csv")
        command(["predict","--run",run/t,"--input",features,"--output",dest],env)
        raw=pd.read_csv(dest);ref=pd.read_csv(APP/"results"/t/"public-predictions.csv")
        if len(y)!=len(raw) or len(ref)!=len(raw):raise RuntimeError("公开验证行数不一致")
        receipts=[json.loads(l) for l in (run/t/"reserve/receipts.jsonl").read_text(encoding="utf8").splitlines()]
        events=[json.loads(l) for l in (run/t/"reserve/events.jsonl").read_text(encoding="utf8").splitlines()]
        scored=[v for v in events if v.get("origin")=="campus DeepSeek" and "score" in v]
        if not scored or not all(v["request_id"] in {r["request_id"] for r in receipts} for v in scored):raise RuntimeError("回执与评分不匹配")
        with sqlite3.connect(db) as con:
            for r in receipts:
                record=con.execute("select state,prompt_tokens,completion_tokens,amount from calls where request_id=? and task=?",(r["request_id"],r["task"])).fetchone()
                if not record or record[:3]!=("settled",r["input"],r["output"]) or Decimal(record[3])!=Decimal(r["standard_peak_rmb"]):raise RuntimeError("账本不匹配")
            entries=con.execute("select state,amount from calls where task=?",(receipts[0]["task"],)).fetchall()
        if any(state!="settled" for state,_ in entries):raise RuntimeError("存在未结算的用量")
        result=dict(rows=len(y),correct=int((raw.prediction==y).sum()),accuracy=float((raw.prediction==y).mean()),
                    frozen_correct=int((ref.prediction==y).sum()),identical_labels=int((ref.prediction==raw.prediction).sum()),
                    scored_proposals=len(scored),campus_receipts=len(receipts),campus_rmb_peak=str(sum(Decimal(r["standard_peak_rmb"]) for r in receipts)),
                    total_rmb_estimate=str(sum(Decimal(a) for _,a in entries)))
        report[t]=result;print(t,json.dumps(result,ensure_ascii=False),flush=True)
    write(run/"本次结果.json",dict(status="completed",training_package_sha256=cfg["package_sha256"],course_test_scored=False,results=report))
    print("完成。报告位置",run/"本次结果.json",flush=True)
if __name__=="__main__":
    main()

