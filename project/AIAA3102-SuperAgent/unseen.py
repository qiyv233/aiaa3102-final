"""Solve one classification task from its supplied materials and training folds."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
AGENT = ROOT / "agent-src/Agent"
sys.path[:0] = [str(ROOT / "agent-src/experiments/selection"), str(AGENT)]
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import budget
from gateway import append, dump, request_json
from models import POOLS, family, fit_one, groups, load_xy, probabilities, save_bundle, sha, predict_file
from objective import METRICS, Objective
from selection_policy import partition
from task_data import data_root, task_files
from task_intake import generate
from reserve_models import ALTERNATIVE, build_alternative


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_course_accounting():
    config=os.environ.get("AIAA_PAIR_ENCODER_CONFIG")
    if config:
        cfg=read(Path(config))
        if (cfg.get("budget_phase")!="evaluation" or cfg.get("price_date")!="2026-10-21"
                or not cfg.get("price_source") or not cfg.get("input_rmb_per_million",0)>0):
            raise ValueError("Formal evaluation requires a dated evaluation-rate encoder config. Development pricing cannot be used.")
    os.environ.setdefault("AIAA_BUDGET_DB", (ROOT/"run/joint-budget.sqlite3").as_posix())


def score(spec, classes, labels, prob, threshold=None):
    metric = spec["metric"]
    if metric == "log_loss":
        return float(log_loss(labels, prob, labels=classes))
    if metric == "roc_auc":
        if len(classes) == 2:
            positive = str(spec.get("positive_class", classes[1]))
            col = classes.tolist().index(positive)
            return float(roc_auc_score(labels == positive, prob[:, col]))
        return float(roc_auc_score(labels, prob, labels=classes, multi_class="ovr", average="macro"))
    objective = Objective(spec, classes)
    return objective.score(np.searchsorted(classes, labels), objective.labels(prob, threshold))


def fit_recipe(action, kind, x, y, classes):
    if action == ALTERNATIVE[kind]:
        return build_alternative(kind,len(y)).fit(x,y)
    if action == "gaussian_nb":
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), GaussianNB())
        return model.fit(x, y)
    return fit_one(action, kind, x, y, classes)


def prior(y, classes, size):
    rates = np.array([(y == k).mean() for k in classes])
    return np.tile(rates, (size, 1))


def predict_run(out, inputs, output, template):
    os.environ.setdefault("AIAA_BUDGET_DB", (ROOT / "run/joint-budget.sqlite3").as_posix())
    lock = read(out / "lock.json")
    model = out / lock["model"]
    if sha(model) != lock["sha256"]:
        raise RuntimeError("Frozen model checksum mismatch")
    predict_file(model, inputs, output, template=template)


def publish(out, path, route, reason):
    if route=="primary":
        import joblib
        from scipy.special import expit, logit
        from calibrated_binary import CalibratedBinary
        bundle=joblib.load(path)
        names=bundle["names"]
        slopes={"pair_qwen_hidden":1.3243431543728608,"profile_response_pool":0.8122954227881006}
        eligible=(len(names)==1 and names[0] in slopes and len(bundle["classes"])==2
                  and bundle["spec"]["metric"]=="accuracy" and bundle.get("decision_threshold") is None
                  and (path.parent/"ranking.npz").is_file())
        if eligible:
            slope=slopes[names[0]]
            with np.load(path.parent/"ranking.npz") as ranking:
                p=ranking[names[0]][:,1]
                y=ranking["actual_index"]
            q=expit(slope*logit(np.clip(p,1e-12,1-1e-12)))
            if log_loss(y,q)<log_loss(y,p) and np.mean((q-y)**2)<np.mean((p-y)**2):
                bundle["members"]=[CalibratedBinary(bundle["members"][0],slope)]
                path=out/"calibrated.joblib"
                tmp=path.with_suffix(".pending")
                joblib.dump(bundle,tmp,compress=2)
                tmp.replace(path)
                dump(out/"calibration.json",dict(slope=slope,source="preset for selected estimator; screened on grouped training predictions"))
    dump(out / "lock.json", dict(model=path.relative_to(out).as_posix(), sha256=sha(path), route=route, reason=reason))


def histogram_planner(d, key, summary, available, history):
    messages = [dict(role="system", content="Choose the next distinct classifier experiment to address the stated metric. You get anonymous aggregate training statistics only. Return a JSON object with action (one exact available ID) and reason (one short sentence). Do not invent measured results."),
                dict(role="user", content=json.dumps(dict(**summary, available=available, completed=history)))]
    ans = request_json({"carry_anchor":False}, messages, d / "receipts.jsonl", key)
    if ans.get("action") not in available or not isinstance(ans.get("reason"), str) or not ans["reason"].strip():
        raise ValueError("Invalid campus planner decision")
    return ans["action"], ans["reason"]


def check_encoder_ranking(primary):
    path = primary / "ranking.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as ranking:
            if "pair_qwen_hidden" in ranking and len(ranking["pair_qwen_hidden"]) == len(ranking["row"]):
                return len(ranking["row"])
    raise RuntimeError("Required Qwen pair candidate has no grouped ranking score. See primary.log and primary/events.jsonl")


def solve(args):
    out, data = args.out.resolve(), args.data.resolve()
    out.mkdir(parents=True, exist_ok=False)
    status = dict(mode=args.planner, state="pending", billed_calls=0, scored_proposals=0)
    status_file = out / "planner-status.json"
    dump(status_file, status)
    if args.course_accounting:
        check_course_accounting()
    if args.planner == "required" and not Path(os.environ.get("AIAA_CAMPUS_HELPER", "")).is_file():
        status.update(state="unavailable", reason="Set AIAA_CAMPUS_HELPER to the compiled campus helper.")
        dump(status_file, status)
        raise RuntimeError(status["reason"])
    os.environ.setdefault("AIAA_BUDGET_DB", (ROOT / "run/joint-budget.sqlite3").as_posix())
    os.environ["AIAA_COMBINED_BUDGET"] = "1"
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "2")
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
    if args.task:
        spec = read(args.task)
    else:
        spec = read(generate(data, args.readme, out, args.trust_object_features))
    if spec.get("allow_pickle_features") and not args.trust_object_features:
        raise ValueError("Trusted object-array permission is required")
    if spec.get("metric") not in METRICS | {"roc_auc", "log_loss"}:
        raise ValueError("No validated implementation of the declared metric")
    if any(spec.get(k) for k in ("time_column","group_column")) or spec.get("split") in {"time","temporal"}:
        raise ValueError("This solver has no verified implementation for this split contract")
    # Drop evaluation splits from the manifest before either training route sees it.
    clean = {k:v for k,v in spec.items() if k not in {"validation","validation_labels","test","test_labels","submission_template","budget_task_id"}}
    for field in ("train","train_labels"):
        if field in clean:
            name=Path(clean[field])
            if name.is_absolute() or ".." in name.parts:
                raise ValueError("Training paths must be relative to the supplied root")
    # Check for aliasing before removing evaluation paths. This compares paths only.
    with data_root(data) as root:
        task_files(root, spec)
    if clean["target"] in clean["features"]:
        raise ValueError("Target also listed as an input feature")
    if args.require_encoder:
        if not clean.get("pairwise") or not Path(os.environ.get("AIAA_PAIR_ENCODER_CONFIG", "")).is_file():
            raise RuntimeError("--require-encoder needs a paired-text task and an existing AIAA_PAIR_ENCODER_CONFIG")
    contract = out / "training-contract.json"
    dump(contract, clean)
    primary = out / "primary"
    checkpoints = primary / "model.joblib"
    main_result = None
    if clean["metric"] in METRICS:
        command = [sys.executable,"-B",str(AGENT/"agent.py"),"develop","--task",str(contract),
                   "--data",str(data),"--out",str(primary),"--train-only","--strengthen","--expanded-search",
                   "--seconds",str(args.seconds),"--max-actions",str(args.actions)]
        with (out/"primary.log").open("w",encoding="utf8") as log:
            run = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if run.returncode == 0 and checkpoints.is_file() and (primary/"result.json").is_file():
            main_result = read(primary/"result.json")
            if main_result["model_sha256"] != sha(checkpoints):
                raise RuntimeError("Primary checkpoint digest mismatch")
    if args.require_encoder:
        status["encoder_scored_rows"] = check_encoder_ranking(primary)
        dump(status_file, status)
    with data_root(data) as root:
        x,y = load_xy(clean, root, "train")
        key = budget.task_key(root / clean["train"], clean)
        classes = np.unique(y)
        if len(classes)<2:
            raise ValueError("Training data has fewer than two classes")
        kind = family(dict(clean,metric="accuracy"), y)
        g = groups(x, kind, clean.get("group_field"))
        roles = partition(y,g)
        ranking = roles>=0
        direction = -1 if clean["metric"]=="log_loss" else 1
        def delta(a,b):
            return direction*(a-b)
        prior_oof=np.empty((sum(ranking),len(classes)))
        for fold in range(4):
            mask=roles[ranking]==fold
            prior_oof[mask]=prior(y[ranking & (roles!=fold)],classes,int(sum(mask)))
        prior_score=score(clean,classes,y[ranking],prior_oof)
        refprob = refscore = None
        if main_result and (primary/"ranking.npz").is_file():
            with np.load(primary/"ranking.npz") as preds:
                idx=preds["row"]-1
                np.testing.assert_array_equal(idx,np.flatnonzero(ranking))
                np.testing.assert_array_equal(preds["classes"].astype(str),classes)
                if all(n in preds for n in main_result["selected"]):
                    refprob=np.mean([preds[n] for n in main_result["selected"]],axis=0)
                    refscore=score(clean,classes,y[ranking],refprob,main_result.get("decision_threshold"))
        reason = ("metric needs probability scoring" if clean["metric"] not in METRICS else
                  "no usable checkpoint" if not main_result else
                  "no comparable out-of-fold score" if refscore is None else
                  "primary did not beat class prior" if delta(refscore,prior_score)<=1e-12 else "primary beat class prior")
        dump(out/"routing.json",dict(kind=kind,metric=clean["metric"],classes=len(classes),training_rows=len(y),
                                   ranking_rows=int(sum(ranking)),primary_score=refscore,prior_score=prior_score,reason=reason))
        if reason=="primary beat class prior" and args.planner != "required":
            status.update(state="local" if args.planner=="local" else "reserve_not_triggered", reason=reason)
            dump(status_file, status)
            publish(out,checkpoints,"primary",reason)
            return
        choices=list(POOLS[kind][1])
        if kind=="table" and len(clean.get("numeric",[]))==len(clean["features"]):
            choices.append("gaussian_nb")
        require_alternative = reason not in {"metric needs probability scoring", "primary beat class prior"}
        if reason == "primary beat class prior":
            trained = set(main_result["selected"])
            choices = [c for c in choices if c not in trained]
            choices.append(ALTERNATIVE[kind])
        if require_alternative:
            choices.insert(0,ALTERNATIVE[kind])
        d=out/"reserve"
        d.mkdir()
        trials=[]
        successful=[]
        remote=args.planner != "local"
        summary=dict(modality=kind,metric=clean["metric"],feature_count=len(clean["features"]),
                     class_counts=[int(sum(y[ranking]==k)) for k in classes],trigger=reason,
                     primary_score=refscore,prior_score=prior_score)
        trial_count=min(len(choices), args.actions)
        for index in range(trial_count):
            available=choices
            if require_alternative and index==trial_count-1 and ALTERNATIVE[kind] in choices:
                available=[ALTERNATIVE[kind]]
            origin="local"
            why="Next feasible local experiment."
            action=available[0]
            if remote:
                try:
                    action,why=histogram_planner(d,key,summary,available,trials)
                    origin="campus DeepSeek"
                except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
                    append(d/"events.jsonl",dict(event="planner_unavailable",error=type(exc).__name__,detail=str(exc)[:180]))
                    status.update(state="unavailable", reason=str(exc)[:180])
                    receipt_file=d/"receipts.jsonl"
                    status["billed_calls"]=len(receipt_file.read_text(encoding="utf8").splitlines()) if receipt_file.exists() else 0
                    dump(status_file, status)
                    if args.planner=="required":
                        raise RuntimeError("Required campus planning failed; see planner-status.json") from exc
                    remote=False
            if origin=="campus DeepSeek":
                receipts=(d/"receipts.jsonl").read_text(encoding="utf8").splitlines()
                status["billed_calls"]=len(receipts)
                request_id=json.loads(receipts[-1])["request_id"]
                status.update(state="scoring_proposal", last_request_id=request_id, current_action=action)
                dump(status_file, status)
            choices.remove(action)
            event=dict(action=action,origin=origin,reason=why)
            if origin=="campus DeepSeek":
                event["request_id"]=request_id
            try:
                pred=np.empty_like(prior_oof)
                for f in range(4):
                    fit=ranking & (roles!=f)
                    m=fit_recipe(action,kind,x.loc[fit],y[fit],classes)
                    pred[roles[ranking]==f]=probabilities(m,x.loc[roles==f],classes)
                value=score(clean,classes,y[ranking],pred)
                event["score"]=value
                successful.append((value,action))
                if origin=="campus DeepSeek":
                    status["scored_proposals"]+=1
                    dump(status_file, status)
            except (ValueError,RuntimeError,ImportError,TypeError) as exc:
                event["error"]=type(exc).__name__
            append(d/"events.jsonl",event)
            trials.append({k:v for k,v in event.items() if k in {"action","score","error"}})
        if args.planner=="required" and not status["scored_proposals"]:
            status.update(state="no_scored_proposal")
            dump(status_file, status)
            raise RuntimeError("No campus proposal produced a valid training-fold score")
        if status["state"] != "unavailable":
            status["state"]="scored" if status["scored_proposals"] else "local"
        dump(status_file, status)
        successful.sort(key=lambda v:-direction*v[0])
        for value,action in successful:
            if main_result and delta(value,refscore if refscore is not None else prior_score)<=1e-12:
                break
            try:
                candidate=fit_recipe(action,kind,x.loc[ranking],y[ranking],classes)
                held=~ranking
                candidate_score=score(clean,classes,y[held],probabilities(candidate,x.loc[held],classes))
                comparator="class_prior"
                confirm_score=score(clean,classes,y[held],prior(y[ranking],classes,sum(held)))
                if main_result:
                    ref=[]
                    for n in main_result["selected"]:
                        # The encoder context belongs to the primary subprocess. Reuse its
                        # task and cache namespace, never its full-data fit, for this comparison.
                        if n=="pair_qwen_hidden":
                            import joblib
                            from paired_hidden import TRAINING
                            bundle=joblib.load(checkpoints)
                            member=bundle["members"][bundle["names"].index(n)]
                            token=TRAINING.set((member.task, member.run, d/"encoder-events.jsonl"))
                            try:
                                m=fit_one(n,kind,x.loc[ranking],y[ranking],classes)
                                ref.append(probabilities(m,x.loc[held],classes))
                            finally:
                                TRAINING.reset(token)
                        else:
                            m=fit_one(n,kind,x.loc[ranking],y[ranking],classes)
                            ref.append(probabilities(m,x.loc[held],classes))
                    confirm_score=score(clean,classes,y[held],np.mean(ref,axis=0),main_result.get("decision_threshold"))
                    comparator="primary"
                dump(d/"confirmation.json",dict(action=action,rows=int(sum(held)),score=candidate_score,
                                                reference_score=confirm_score,reference=comparator))
                if delta(candidate_score,confirm_score)<=1e-12:
                    if main_result:
                        break
                    action="class_prior"
                    final=DummyClassifier(strategy="prior").fit(x,y)
                else:
                    final=fit_recipe(action,kind,x,y,classes)
                probabilities(final,x.iloc[:8],classes)
                model=d/"model.joblib"
                save_bundle(model,clean,classes,{action:final},"full_refit")
                publish(out,model,"reserve",reason)
                return
            except (ValueError,RuntimeError,ImportError,TypeError) as exc:
                append(d/"events.jsonl",dict(event="refit_failed",action=action,error=type(exc).__name__))
                break
        if main_result:
            publish(out,checkpoints,"primary",reason+"; preserved existing checkpoint")
            return
        raise RuntimeError("No usable model after both training routes. See routing and reserve events.")


def main(argv):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    src=cli.add_mutually_exclusive_group()
    src.add_argument("--task",type=Path)
    src.add_argument("--readme")
    cli.add_argument("--trust-object-features",action="store_true")
    cli.add_argument("--seconds",type=int,default=5400,help="Local search time limit in seconds")
    cli.add_argument("--course-accounting",action="store_true",help="Require evaluation-rate accounting for a configured encoder")
    cli.add_argument("--require-encoder", action="store_true", help="Require grouped predictions from local Qwen for paired-text training")
    cli.add_argument("--planner", choices=["required", "reserve-only", "local"], default="required",
                     help="required: run and score a campus proposal before locking; reserve-only: historical fallback policy; local: offline")
    cli.add_argument("--actions",type=int,default=3)
    cli.add_argument("--input",type=Path,help="Optional separate prediction input after model lock")
    cli.add_argument("--output",type=Path)
    cli.add_argument("--template",type=Path)
    args=cli.parse_args(argv)
    if args.seconds<=0 or args.actions<1 or bool(args.input)!=bool(args.output) or (args.template and not args.output):
        cli.error("Positive search limits and paired prediction input/output are required")
    fresh_run=not args.out.exists()
    try:
        solve(args)
    except Exception as exc:
        if fresh_run and args.out.is_dir():
            dump(args.out/"failure.json", {"stage":"solve", "type":type(exc).__name__, "reason":str(exc)[:240]})
        raise
    if args.input:
        predict_run(args.out,args.input,args.output,args.template)
    print(json.dumps({**read(args.out/"lock.json"), "planning":read(args.out/"planner-status.json")}))

if __name__=="__main__":
    main(sys.argv[1:])
