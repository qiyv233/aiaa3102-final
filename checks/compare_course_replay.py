"""Compare two saved models on training inputs only, independently of training labels."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"experiments/selection"))
from models import features, joblib, infer, np, deployed_indices
from task_data import data_root, data_file, load_features


def compare(task, run, archive):
    with ZipFile(ROOT/"deliverables/AIAA3102-final-submission.zip") as frozen:
        base = "AIAA3102-SuperAgent/"
        expected = json.loads(frozen.read(base+"freeze.json"))["tasks"][task]["locked_files_sha256"]
        model = frozen.read(base+f"results/{task}/model.joblib")
        assert hashlib.sha256(model).hexdigest() == expected["model.joblib"]
        manifest = frozen.read(base+f"results/{task}/task.json")
        assert hashlib.sha256(manifest).hexdigest() == expected["task.json"]
        frozen_spec = json.loads(manifest)
        old = joblib.load(io.BytesIO(model))
    spec = json.loads((run/"task.json").read_text(encoding="utf8"))
    assert all(spec.get(field)==frozen_spec.get(field) for field in ("train","features","modality","target","numeric"))
    assert Path(spec["train"]).name in {"C_train.npy","train.csv"}
    result = json.loads((run/"result.json").read_text(encoding="utf8"))
    assert hashlib.sha256((run/"model.joblib").read_bytes()).hexdigest() == result["model_sha256"]
    new = joblib.load(run/"model.joblib")
    with data_root(archive) as root:
        path = data_file(root,spec["train"])
        inputs = features(load_features(path,spec),spec,path.parent)
        a,b = infer(old,inputs),infer(new,inputs)
    assert list(old["classes"]) == list(new["classes"])
    return dict(task=task,training_input=spec["train"],rows=len(inputs),
                same_labels=int(np.sum(deployed_indices(old,a)==deployed_indices(new,b))),
                max_probability_difference=float(np.abs(a-b).max()),model_bytes_identical=expected["model.joblib"]==result["model_sha256"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("headline","coupon"))
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(compare(args.task,args.run,args.data),indent=2))
