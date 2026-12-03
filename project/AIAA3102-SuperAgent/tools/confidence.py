"""Reproduce public reliability and paired comparisons for the locked released-task models."""
from pathlib import Path
from zipfile import ZipFile
import argparse,hashlib,io,json,sys
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import log_loss
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"agent-src/experiments/selection"),str(ROOT/"agent-src/Agent")]
from models import groups

def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def estimates(values,group):
    values=np.asarray(values,dtype=float)
    _,keys=np.unique(group,return_inverse=True)
    sums=np.bincount(keys,weights=values);counts=np.bincount(keys)
    rng=np.random.default_rng(31021203);dist=[]
    for _ in range(40):
        ix=rng.integers(len(sums),size=(125,len(sums)))
        dist.extend(sums[ix].sum(axis=1)/counts[ix].sum(axis=1))
    return dict(mean=float(values.mean()),ci95=np.quantile(dist,[.025,.975]).tolist())

def classification_metrics(y, prediction, score, group):
    """Percentile intervals conditional on the frozen model, sampling whole groups."""
    from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score

    _, keys = np.unique(group, return_inverse=True)
    n_groups = int(keys.max()) + 1
    cells = 2 * y + prediction
    grouped = np.bincount(4 * keys + cells, minlength=4 * n_groups).reshape(-1, 4)
    _, ranks = np.unique(score, return_inverse=True)
    positive = y == 1
    names = ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc",
             "precision_0", "recall_0", "f1_0", "precision_1", "recall_1", "f1_1"]

    def calculate(weights):
        tn, fp, fn, tp = weights @ grouped
        row_weights = weights[keys]
        pos = np.bincount(ranks[positive], weights=row_weights[positive], minlength=ranks.max()+1)
        neg = np.bincount(ranks[~positive], weights=row_weights[~positive], minlength=len(pos))
        # Each positive beats every lower-scoring negative and half the tied negatives.
        auc = np.dot(pos, np.cumsum(neg) - 0.5 * neg) / (pos.sum() * neg.sum())
        recall0, recall1 = tn / (tn + fp), tp / (tp + fn)
        f0, f1 = 2*tn / (2*tn + fp + fn), 2*tp / (2*tp + fp + fn)
        return ((tn + tp) / (tn + fp + fn + tp), (recall0 + recall1)/2,
                (f0 + f1)/2, auc, tn/(tn+fn), recall0, f0, tp/(tp+fp), recall1, f1)

    values = calculate(np.ones(n_groups, dtype=int))
    precision, recall, f1, support = precision_recall_fscore_support(y, prediction, labels=[0, 1])
    reference = [np.mean(prediction == y), balanced_accuracy_score(y, prediction), f1.mean(),
                 roc_auc_score(y, score), precision[0], recall[0], f1[0], precision[1], recall[1], f1[1]]
    np.testing.assert_allclose(values, reference, rtol=0, atol=1e-12)
    seed, repeats = 31021203, 5000
    rng = np.random.default_rng(seed)
    sample = np.empty((repeats, len(names)))
    for i in range(repeats):
        weights = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
        sample[i] = calculate(weights)
    assert np.isfinite(sample).all()
    bounds = np.quantile(sample, [.025, .975], axis=0)
    return {"bootstrap": {"method": "whole-group percentile, conditional on fitted model",
                          "seed": seed, "resamples": repeats, "groups": n_groups},
            "support_by_label": support.tolist(),
            "metrics": {key: {"value": float(values[j]), "ci95": bounds[:,j].tolist()}
                        for j, key in enumerate(names)}}

def analyze(t,archive):
    root=ROOT/"results"/t
    spec=read(ROOT/"logs"/t/"task.json")
    src=spec["validation"]; assert Path(src).name in ("val.csv","C_val.npy")
    with ZipFile(archive) as z:
        if t=="headline":
            df=pd.read_csv(io.BytesIO(z.read(src)))
            x=df[spec["features"]];y=df[spec["target"]].to_numpy(int)
        else:
            assert Path(spec["validation_labels"]).name=="y_val.npy"
            # Only load trusted course members of the archived, checksum-verified release.
            x=pd.DataFrame(np.load(io.BytesIO(z.read(src)),allow_pickle=True),columns=spec["features"])
            y=np.load(io.BytesIO(z.read(spec["validation_labels"])),allow_pickle=True).ravel().astype(int)
    g=groups(x,"pair" if spec.get("pairwise") else "categorical")
    predictions = root / "public-predictions.csv"
    assert hashlib.sha256(predictions.read_bytes()).hexdigest() == read(ROOT/"results/public-scorecard.json")[t]["predictions_sha256"]
    pred = pd.read_csv(predictions)
    p = pred.p_1.to_numpy()
    labels = pred.prediction.to_numpy(int)
    assert np.array_equal(labels, (p > .5).astype(int))
    b=pd.read_csv(ROOT/"evidence"/(t+"-reference-public.csv")).prediction.to_numpy(int)
    assert len(b)==len(p)==len(y)
    slope=read(root/"lock.json")["slope"]
    raw=expit(logit(np.clip(p,1e-12,1-1e-12))/slope)
    correct=(p>.5)==y
    assert np.array_equal(raw>.5,p>.5)
    assert sum(correct)==read(ROOT/"results/public-scorecard.json")[t]["correct"]
    confidence=np.maximum(p,1-p); bins=[]
    for lo,hi in [(0.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.0)]:
        mask=(confidence>=lo)&((confidence<=hi) if hi==1 else (confidence<hi))
        if mask.any():
            bins.append(dict(lo=lo,hi=hi,rows=int(sum(mask)),confidence=float(confidence[mask].mean()),accuracy=float(correct[mask].mean()),correct=int(correct[mask].sum())))
    def loss_vec(a):
        q=np.clip(a,1e-12,1-1e-12)
        return -np.where(y==1,np.log(q),np.log1p(-q))
    def summary(a):
        return dict(log_loss=float(log_loss(y,a)),brier=float(np.mean((a-y)**2)))
    delta=correct.astype(int)-(b==y)
    return dict(classification=classification_metrics(y,labels,p,g),rows=len(y),groups=len(set(g)),positive=int(y.sum()),correct=int(correct.sum()),
                accuracy=estimates(correct,g),old_correct=int(sum(b==y)),paired_gain=estimates(delta,g),
                corrected=int(sum(delta==1)),harmed=int(sum(delta==-1)),slope=slope,
                raw=summary(raw),calibrated=summary(p),calibration_logloss_delta=estimates(loss_vec(p)-loss_vec(raw),g),
                calibration_brier_delta=estimates((p-y)**2-(raw-y)**2,g),confidence_bins=bins,
                ece_five_bins=sum(v["rows"]*abs(v["accuracy"]-v["confidence"]) for v in bins)/len(y),
                confusion=dict(TP=int(sum((p>.5)&(y==1))),TN=int(sum((p<=.5)&(y==0))),FP=int(sum((p>.5)&(y==0))),FN=int(sum((p<=.5)&(y==1)))))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--course-archive",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with args.course_archive.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()=="93dcc994f8695004cf7685c763873e72ee750c795198bf1aa5ade471093f33cb"
    result={t:analyze(t,args.course_archive) for t in ("headline","coupon")}
    args.output.write_text(json.dumps(result,indent=2),encoding="utf8")
    for t,v in result.items():print(t,v["accuracy"],v["paired_gain"],v["corrected"],v["harmed"],v["raw"],v["calibrated"],v["calibration_logloss_delta"])

