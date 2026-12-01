"""Exercise the integrated CLI contracts using synthetic data only."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"Agent"))
sys.path.append(str(ROOT/"experiments/selection"))
from agent import inputs, predict
from composed_candidates import PairChange, propose_pair_changes
from develop import local_decision
from features import build
from models import fit_one, groups, save_bundle
from paired_text import similar_wording
from pair_review import nominate_review, slice_moves
from task_data import data_file, data_root
from validation import split_rows


def check_pairs():
    text = pd.DataFrame({"a":[" Ａ B", "a   b ", "a"], "b":["C", "c","b c"]})
    text_groups = groups(text, "text")
    assert text_groups[0] == text_groups[1] and text_groups[0] != text_groups[2]
    # Include transitive connections, reversed pairs, and capitalization changes.
    rows = []
    for i in range(12):
        a, b, c = [f"{x} {i}" for x in ("alpha", "beta", "gamma")]
        rows.extend([(a,b,"0"),(b.upper(),a,"1"),(c,b,"0")])
    df = pd.DataFrame(rows, columns=["left","right","label"])
    spec = dict(target="label", features=["left","right"], metric="accuracy", pairwise=True)
    train, val = split_rows(df,spec,113)
    def titles(part):
        return {t.casefold() for t in part[spec["features"]].to_numpy().ravel()}
    assert not titles(train).intersection(titles(val))
    assert len(train)+len(val)==len(df)


def check_feedback():
    options = {name: name for name in ("pair_tfidf", "framing_rank", "contrast_rank")}
    # Hold the overall accuracy and candidate budget fixed. Reverse only which
    # slice contains the mistakes and verify that the next experiment changes.
    def choose(a, b, rows, candidates=options):
        slices = {"similar_wording": {"rows": rows, "correct": a},
                  "different_wording": {"rows": rows, "correct": b}}
        recent = dict(slices=slices, score=(a+b)/(2*rows), metric="accuracy", action="pair_hybrid")
        return local_decision("pair", candidates, recent)[0]
    assert choose(50, 90, 100) == "contrast_rank"
    assert choose(90, 50, 100) == "framing_rank"
    assert choose(1, 2, 2) == "pair_tfidf"
    assert choose(70, 70, 100) == "pair_tfidf"
    assert choose(50, 90, 100, {"pair_tfidf": "lexical baseline"}) == "pair_tfidf"


def check_composed_changes():
    summary = dict(action="pair_hybrid", rows=300, correct=230, slices={
        "similar_wording": {"rows": 100, "correct": 50},
        "different_wording": {"rows": 200, "correct": 180},
    })
    proposals = propose_pair_changes(summary, set())
    assert len(proposals) == 3
    changes = {PairChange.from_action(name).operation: name for name in proposals}
    weighted = PairChange.from_action(changes["group_weight"])
    assert weighted.group == "similar_wording" and weighted.value == 2.0

    revised = dict(summary, correct=220, slices={
        "similar_wording": {"rows": 100, "correct": 90},
        "different_wording": {"rows": 200, "correct": 130},
    })
    revised_options = propose_pair_changes(revised, {"style_weight"})
    assert len(revised_options) == 2
    revised_weight = next(PairChange.from_action(name) for name in revised_options if "group_weight" in name)
    assert revised_weight.group == "different_wording" and revised_weight.value != weighted.value

    frozen = {operation: (name, proposals[name]) for operation, name in changes.items()}
    order = [changes[operation] for operation in ("style_weight", "regularization", "group_weight")]
    fixed_options = propose_pair_changes(revised, set(), frozen=frozen, fixed_order=True)
    assert list(fixed_options) == order
    assert fixed_options[weighted.action]["configuration"] == proposals[weighted.action]["configuration"]
    assert fixed_options[weighted.action]["evidence"]["correct"] == 90

    priority_shift = dict(revised, correct=185, slices={
        "similar_wording": {"rows": 100, "correct": 55},
        "different_wording": {"rows": 200, "correct": 130},
    })
    fixed_options = propose_pair_changes(priority_shift, {"style_weight"}, frozen=frozen, fixed_order=True)
    feedback_options = propose_pair_changes(priority_shift, {"style_weight"}, frozen=frozen)
    assert list(fixed_options) == order[1:]
    assert list(feedback_options) == [weighted.action, changes["regularization"]]
    assert feedback_options == fixed_options

    x = pd.DataFrame(
        [("small shared brown cat runs", "small shared brown cat jumps"), ("tiny dog sleeps", "bright open valley"),
         ("calm shared green town evening", "calm shared green town morning"), ("dark road bends", "silver water flows")],
        columns=["left", "right"],
    )
    y = np.array(["0", "1", "1", "0"])
    classes = np.unique(y)
    swapped = x.iloc[:, ::-1].set_axis(x.columns, axis=1)
    reference = fit_one("pair_hybrid", "pair", x, y, classes).predict_proba(x)
    for operation, action in changes.items():
        model = fit_one(action, "pair", x, y, classes)
        np.testing.assert_allclose(model.predict_proba(x), model.predict_proba(swapped)[:, ::-1])
        if operation == "style_weight":
            assert model.named_steps["featureunion"].transformer_weights == {"style": 0.5}
        if operation == "regularization":
            assert model.named_steps["logisticregression"].C == 0.5
        if operation == "group_weight":
            assert not np.allclose(model.predict_proba(x), reference)
    try:
        PairChange.from_action("pair_config__group_weight__3__similar_wording")
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-range training weights were accepted")

    near = similar_wording(x)
    slices = {"similar_wording": near, "different_wording": ~near}
    source = changes["regularization"]
    before = np.array([False, True, True, True])
    after = np.array([True, False, True, True])
    moves = slice_moves(before, after, slices)
    assert moves["similar_wording"] == dict(rows=2, corrected=1, introduced=0, net=1)
    assert moves["different_wording"]["net"] == -1
    assert nominate_review({source: slice_moves(before, before, slices)}) is None
    review = nominate_review({source: moves})
    assert review["target_slice"] == "similar_wording"
    candidate = fit_one(source, "pair", x, y, classes).predict_proba(x)
    reviewed = fit_one(review["candidate"], "pair", x, y, classes)
    predictions = reviewed.predict_proba(x)
    np.testing.assert_array_equal(predictions[~near], reference[~near])
    np.testing.assert_array_equal(predictions[near], candidate[near])
    np.testing.assert_allclose(predictions, reviewed.predict_proba(swapped)[:, ::-1])


def check_models(tmp):
    x = pd.DataFrame({"x":[-3,-2,-1,1,2,3]})
    y = np.array(["0"]*3+["1"]*3)
    model = LogisticRegression().fit(x,y)
    spec = dict(train="unused.csv", test="synthetic-test.csv", target="label", features=["x"],
                numeric=["x"], modality="table", metric="accuracy", output="label")
    schema = dict(features=["x"],numeric=["x"],mode="table")
    csv = x.to_csv(index=False).encode()
    array = io.BytesIO()
    np.save(array,x.to_numpy())
    ids = [f"{i:04d}" for i in range(len(x))]
    archive = tmp/"examples.zip"
    with ZipFile(archive,"w") as out:
        out.writestr("x.csv",csv)
        out.writestr("x.npy",array.getvalue())
        out.writestr("synthetic-test.csv",x.assign(label=y).to_csv(index=False))
        out.writestr("unlabeled.csv", x.assign(case_id=ids).to_csv(index=False))
        out.writestr("sample.csv", pd.DataFrame({"outcome": "", "case_id": ids[::-1]}).to_csv(index=False))
        out.writestr("probabilities.csv", pd.DataFrame({"p_1": "", "case_id": ids[::-1], "0": ""}).to_csv(index=False))
        out.writestr("bad-ids.csv", pd.DataFrame({"case_id": [*ids[:-1], ids[0]], "outcome": ""}).to_csv(index=False))
    old = dict(classes=model.classes_, weights={"m":1.}, models={"m":model}, schema=schema, spec=spec)
    legacy = tmp/"legacy.joblib"
    joblib.dump(old,legacy)
    modern = tmp/"model.joblib"
    save_bundle(modern,spec,model.classes_,{"m":model},"full_refit")
    cli = [sys.executable,"-B",str(ROOT/"Agent/agent.py")]
    for bundle in (legacy,modern):
        for ext in ("csv","npy"):
            output=tmp/f"{bundle.stem}-{ext}.csv"
            subprocess.run([*cli,"predict","--data",str(archive),"--model",str(bundle),
                            "--input","x."+ext,"--output",str(output)],check=True)
            frame=pd.read_csv(output,dtype=str)
            assert np.array_equal(frame.iloc[:,0],y)
        assert (tmp/f"{bundle.stem}-csv.csv").read_bytes()==(tmp/f"{bundle.stem}-npy.csv").read_bytes()

    grouped = [*cli, "predict", "--data", str(archive), "--model", str(modern), "--input", "unlabeled.csv"]
    labeled_output = tmp / "templated.csv"
    subprocess.run([*grouped, "--template", "sample.csv", "--output", str(labeled_output)], check=True)
    labeled = pd.read_csv(labeled_output, dtype=str)
    assert list(labeled.columns) == ["outcome", "case_id"] and labeled.case_id.tolist() == ids[::-1]
    np.testing.assert_array_equal(labeled.outcome, y[::-1])

    probability_output = tmp / "templated-probabilities.csv"
    subprocess.run([*grouped, "--template", "probabilities.csv", "--output", str(probability_output)], check=True)
    scores = pd.read_csv(probability_output, dtype={"case_id": str})
    assert list(scores.columns) == ["p_1", "case_id", "0"] and scores.case_id.tolist() == ids[::-1]
    np.testing.assert_allclose(scores[["0", "p_1"]], model.predict_proba(x)[::-1])

    bad_output = tmp / "bad-output.csv"
    failed = subprocess.run([*grouped, "--template", "bad-ids.csv", "--output", str(bad_output)],
                            capture_output=True, text=True)
    assert failed.returncode != 0 and "Duplicate, missing or unmatched submission IDs" in failed.stderr
    assert not bad_output.exists()

    invalid=tmp/"invalid.csv"
    x.assign(label=[*y[:-1],"unknown"]).to_csv(invalid,index=False)
    dest=tmp/"invalid-predictions.csv"
    try:
        predict({**schema,"model":model,"spec":spec},invalid,dest,score_test=True)
    except ValueError as err:
        assert "unknown class" in str(err) and not dest.exists()
    else:
        raise AssertionError("Invalid labels were accepted")

    def fingerprint(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    task=tmp/"task.json"
    task.write_text(json.dumps(spec),encoding="utf-8")
    nomination=tmp/"challenger.json"
    nomination.write_text("{}",encoding="utf-8")
    result=dict(selected=["m"],stage="full_refit",model_sha256=fingerprint(modern),
                contract_sha256=fingerprint(task),challenger_lock_sha256=fingerprint(nomination))
    (tmp/"result.json").write_text(json.dumps(result),encoding="utf-8")
    subprocess.run([*cli,"validate","--split","test","--data",str(archive),"--out",str(tmp)],check=True)
    scored=json.loads((tmp/"result.json").read_text(encoding="utf-8"))
    assert scored["test_correct"]==scored["test_rows"]==len(y)
    assert (tmp/"test-predictions.csv").exists() and "validation_score" not in scored
    initial_files={name:(tmp/name).read_bytes() for name in ("test-predictions.csv","result.json")}
    assert scored["test_predictions_sha256"] == fingerprint(tmp/"test-predictions.csv")
    assert scored["test_input_sha256"]
    second=subprocess.run([*cli,"validate","--split","test","--data",str(tmp/"never-opened.zip"),"--out",str(tmp)],
                          capture_output=True,text=True)
    assert second.returncode and "Final test results already exist" in second.stderr
    assert all((tmp/name).read_bytes()==content for name,content in initial_files.items())



def check_legacy_images(tmp):
    folder = tmp/"images"
    folder.mkdir()
    names = ["dark.png", "light.png"]
    for name, value in zip(names, (12, 240)):
        Image.new("L", (8, 8), value).save(folder/name)
    frame = pd.DataFrame({"image": names})
    frame.to_csv(folder/"rows.csv", index=False)
    archive = tmp/"image-input.zip"
    with ZipFile(archive, "w") as z:
        for path in folder.iterdir():
            z.write(path, "nested/"+path.name)
    schema = dict(mode="image", features=["image"], numeric=[])
    x = inputs(frame, schema, folder)
    model = build("image", "color", x, 113).fit(x, ["0","1"])
    spec = dict(target="label", features=["image"], output="label", metric="accuracy")
    bundle = dict(**schema, model=model, spec=spec)
    expected, actual = tmp/"image-dir.csv", tmp/"image-zip.csv"
    predict(bundle, folder/"rows.csv", expected)
    with data_root(archive) as root:
        predict(bundle, data_file(root,"nested/rows.csv"), actual)
    assert expected.read_bytes() == actual.read_bytes()
    assert pd.read_csv(actual, dtype=str)["label"].tolist() == ["0","1"]


if __name__=="__main__":
    check_pairs()
    check_feedback()
    check_composed_changes()
    with TemporaryDirectory() as folder:
        check_models(Path(folder))
        check_legacy_images(Path(folder))
    print("PASS feedback-dependent choices, grouped pairs, ZIP cross-format replay, failed scoring and locked final export")
