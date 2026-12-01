"""Export task predictions in the order and schema of an optional sample submission."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

from task_data import load_csv


def write_submission(frame, dest, template=None, id_column=None):
    if len(set(frame.columns)) != len(frame.columns) or frame.isna().any().any():
        raise ValueError("Duplicate output columns or missing predictions")
    if template is not None:
        frame = align_submission(frame, load_csv(template), id_column)
    tmp = dest.with_suffix(dest.suffix+".tmp")
    frame.to_csv(tmp,index=False,encoding="utf-8")
    os.replace(tmp,dest)


def align_submission(frame, sample, id_column):
    if len(sample) != len(frame) or set(sample.columns) != set(frame.columns):
        raise ValueError("Output schema or row count differs from submission template")
    if id_column is not None:
        expected, actual = sample[id_column], frame[id_column]
        if (expected.duplicated().any() or actual.duplicated().any() or expected.eq("").any()
                or set(expected) != set(actual)):
            raise ValueError("Duplicate, missing or unmatched submission IDs")
        frame = frame.set_index(id_column).loc[expected].reset_index()
    return frame[list(sample.columns)]


def format_template_predictions(raw, spec, classes, probabilities, labels, template):
    """Use the sample's columns to choose outputs and align them with test rows."""
    path = Path(template) if isinstance(template, str) else template
    with path.open("rb") as stream:
        table = pd.read_csv(stream, header=None, dtype=str, keep_default_na=False)
    header = table.iloc[0]
    if header.eq("").any() or header.duplicated().any():
        raise ValueError("Submission template contains blank or duplicate column names")
    sample = table.iloc[1:].set_axis(header, axis=1)

    label_columns = {"prediction", spec["target"], spec.get("prediction_column")}
    class_probabilities = {str(c): probabilities[:, i] for i, c in enumerate(classes)}
    probability_columns = {**class_probabilities, **{f"p_{c}": p for c, p in class_probabilities.items()}}
    for label, column in spec.get("probability_columns", {}).items():
        probability_columns[column] = class_probabilities[str(label)]

    id_column = spec.get("id")
    if id_column not in sample.columns:
        potential = set(sample.columns) & set(raw.columns)
        potential -= set(spec["features"]) | label_columns | set(probability_columns)
        if len(potential) > 1:
            raise ValueError(f"Ambiguous submission ID columns: {sorted(potential)}")
        id_column = next(iter(potential), None)
    if id_column is not None and id_column not in raw:
        raise ValueError(f"Submission ID column is missing from the input: {id_column}")

    output_columns = [column for column in sample if column != id_column]
    if not output_columns:
        raise ValueError("Submission template contains no prediction column")
    frame = pd.DataFrame(index=raw.index)
    if id_column is not None:
        frame[id_column] = raw[id_column]
    for column in output_columns:
        if spec.get("output") == "positive_probability" and len(output_columns) == 1:
            frame[column] = class_probabilities[str(spec["positive_class"])]
        elif column in label_columns:
            frame[column] = labels
        elif column in probability_columns:
            frame[column] = probability_columns[column]
        elif len(output_columns) == 1 and spec.get("output", "label") == "label":
            frame[column] = labels
        else:
            raise ValueError(f"Cannot infer predictions for submission column {column!r}")
    return align_submission(frame, sample, id_column)


def validate_probabilities(values, classes):
    probs=np.asarray(values,dtype=np.float64)
    total=probs.sum(axis=1,keepdims=True)
    if (probs.shape[1] != len(classes) or not np.isfinite(probs).all()
            or (probs<0).any() or not np.allclose(total,1,atol=1e-5)):
        raise ValueError("Invalid predicted class probabilities")
    return probs/total
