"""Diagnose mistakes using saved grouped out-of-fold predictions and training data."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "selection"))

from models import family, load_xy, sha
from budget import task_key
from develop import diagnostics
from objective import Objective
from submission import validate_probabilities
from task_data import data_root, task_files


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def add_input_slices(rows, x, ranked, folds, kind):
    structure = np.full(len(ranked), "", dtype=object)
    for fold in np.unique(folds):
        held = folds == fold
        for label, mask in diagnostics(kind, x.iloc[ranked[~held]], x.iloc[ranked[held]]).items():
            structure[np.flatnonzero(held)[mask]] = label
    if structure.any():
        rows["input_slice"] = structure
        rows["input_by_confidence"] = rows["input_slice"] + " / " + rows["confidence_band"]

    if kind == "pair":
        a, b = x.iloc[ranked].fillna("").astype(str).to_numpy().T
        columns = [pd.Series(side, dtype=str) for side in (a, b)]
        for name, pattern in (("questions", r"\?"), ("numbers", r"\d")):
            count = sum(side.str.contains(pattern).to_numpy(dtype=int) for side in columns)
            rows[name] = np.array(["neither", "one", "both"])[count]
        lengths = [side.str.len().to_numpy() for side in columns]
        gap = np.abs(lengths[0] - lengths[1]) / np.maximum(1, np.maximum(*lengths))
        rows["length_gap"] = np.where(gap >= 0.30, "at_least_30_percent", "under_30_percent")
        rows["wording_by_length"] = rows["input_slice"] + " / " + rows["length_gap"]


def slice_summary(rows, axes, wrong, common_wrong, comparisons):
    all_errors = int(wrong.sum())
    segments = []
    for axis in axes:
        for value, positions in rows.groupby(axis, sort=False).indices.items():
            errors = int(wrong[positions].sum())
            shared = int(common_wrong[positions].sum()) if common_wrong is not None else None
            moves = {}
            for name, candidate_wrong in comparisons.items():
                corrected = int((wrong[positions] & ~candidate_wrong[positions]).sum())
                introduced = int((~wrong[positions] & candidate_wrong[positions]).sum())
                moves[name] = dict(corrected=corrected, introduced=introduced, net=corrected-introduced)
            segments.append(dict(
                axis=axis, segment=str(value), rows=len(positions), baseline_errors=errors,
                baseline_error_rate=errors/len(positions),
                share_of_baseline_errors=errors/all_errors if all_errors else 0.0,
                common_errors=shared, common_error_rate=shared/len(positions) if shared is not None else None,
                candidates=moves,
            ))
    return segments


def analyze(run, source, task, out):
    manifest = read_json(task)
    result = read_json(run / "result.json")
    lock = read_json(run / "challenger.json")
    archive_path = run / "ranking.npz"
    if (sha(task) != result["contract_sha256"] or sha(archive_path) != lock["ranking_sha256"]
            or sha(run / "challenger.json") != result["challenger_lock_sha256"]):
        raise ValueError("Task manifest or ranking artifacts differ from the locked run")
    events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    start = next(event for event in events if event["event"] == "start")
    with data_root(source.resolve()) as root:
        train, train_labels = task_files(root, manifest)["train"]
        if task_key(train, manifest) != start["task_hash"]:
            raise ValueError("Training file differs from the recorded run")
        if train_labels is not None and task_key(train_labels, {}) != start["train_labels_sha256"]:
            raise ValueError("Training label file differs from the recorded run")
        x, y = load_xy(manifest, root, "train")

    parts = pd.read_csv(run / "partition.csv")
    ranked = np.flatnonzero(parts["ranking_fold"].to_numpy() >= 0)
    folds = parts["ranking_fold"].to_numpy()[ranked]
    groups = parts["group"].to_numpy()[ranked]
    classes = np.unique(y)
    actual = np.searchsorted(classes, y[ranked])
    baseline = lock["incumbent"]
    metadata = {"row", "fold", "group", "classes", "actual_index"}
    with np.load(archive_path, allow_pickle=False) as archive:
        expected = {"row": ranked+1, "fold": folds, "group": groups, "classes": classes, "actual_index": actual}
        if (not np.array_equal(parts["row"], np.arange(1, len(y)+1))
                or any(not np.array_equal(archive[key], value) for key, value in expected.items())):
            raise ValueError("Training rows, groups or labels do not align with the saved predictions")
        predictions = {name: validate_probabilities(archive[name], classes)
                       for name in archive.files if name not in metadata}

    objective = Objective(manifest, classes)
    baseline_prob = np.mean([predictions[name] for name in baseline], axis=0)
    baseline_index = objective.labels(baseline_prob, lock.get("incumbent_threshold"))
    wrong = baseline_index != actual
    confidence = baseline_prob[np.arange(len(actual)), baseline_index]
    rows = pd.DataFrame(dict(
        train_row=ranked+1, fold=folds, group=groups, actual_class=classes[actual],
        baseline_prediction=classes[baseline_index], baseline_confidence=confidence,
    ))
    rows["confidence_band"] = pd.cut(
        confidence, [-np.inf, .50, .70, .90, np.inf],
        labels=["below_0.50", "0.50_to_0.70", "0.70_to_0.90", "at_least_0.90"], right=False,
    ).astype(str)
    comparisons = {}
    for name, values in predictions.items():
        if baseline == [name]:
            continue
        predicted = objective.labels(values, lock.get("incumbent_threshold"))
        comparisons[name] = predicted != actual
        rows[f"prediction:{name}"] = classes[predicted]
    common_wrong = wrong & np.logical_and.reduce(list(comparisons.values())) if comparisons else None
    if common_wrong is not None:
        rows["common_error"] = common_wrong
    add_input_slices(rows, x, ranked, folds, family(manifest, y))
    axes = ["fold", "actual_class", "confidence_band"]
    axes.extend(axis for axis in ("input_slice", "input_by_confidence", "questions", "numbers",
                                  "length_gap", "wording_by_length") if axis in rows)
    segments = slice_summary(rows, axes, wrong, common_wrong, comparisons)

    if manifest.get("pairwise"):
        for column in manifest["features"]:
            rows[f"input:{column}"] = x[column].iloc[ranked].to_numpy()
    out.mkdir(parents=True, exist_ok=False)
    rows.loc[wrong].to_csv(out / "baseline-errors.csv", index=False, encoding="utf-8-sig")
    if common_wrong is not None:
        rows.loc[common_wrong].to_csv(out / "common-errors.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{k:v for k,v in item.items() if k != "candidates"} for item in segments]).to_csv(
        out / "slices.csv", index=False, encoding="utf-8-sig",
    )
    summary = dict(
        source="training out-of-fold predictions", rows=len(rows), baseline=baseline,
        baseline_errors=int(wrong.sum()), baseline_metric=manifest["metric"],
        baseline_score=objective.score(actual, baseline_index), compared_candidates=list(comparisons),
        common_errors=int(common_wrong.sum()) if common_wrong is not None else None, slices=segments,
    )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "data", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--task", type=Path, help="Original task manifest. Defaults to task.json in the run.")
    args = parser.parse_args()
    summary = analyze(args.run, args.data, args.task or args.run / "task.json", args.out)
    print(json.dumps({k: v for k, v in summary.items() if k != "slices"}, ensure_ascii=False))
