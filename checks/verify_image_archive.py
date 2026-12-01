"""Exercise image training and interchangeable ZIP/directory replay on public digits."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def compare_predictions(expected_path, actual_path, rows):
    columns = ["prediction", *(f"p_{label}" for label in range(10))]
    expected, actual = (pd.read_csv(path, float_precision="round_trip")
                        for path in (expected_path, actual_path))
    for frame in (expected, actual):
        assert list(frame.columns) == columns and len(frame) == rows
        assert frame["prediction"].isin(range(10)).all()
    np.testing.assert_array_equal(expected["prediction"], actual["prediction"])
    left, right = (frame.iloc[:, 1:].to_numpy(dtype=float) for frame in (expected, actual))
    for probabilities in (left, right):
        assert ((probabilities >= 0) & (probabilities <= 1)).all()
    # Different processes can round the same prediction a few floating-point bits apart.
    np.testing.assert_allclose(left, right, rtol=0, atol=1e-14, equal_nan=False)
    return float(np.max(np.abs(left - right)))


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    dataset = out / "digits"
    images = dataset / "images"
    images.mkdir(parents=True)
    records, labels = load_digits(return_X_y=True)
    train, val = train_test_split(np.arange(len(labels)), test_size=.2,
                                  stratify=labels, random_state=20261124)
    for i, pixels in enumerate(records):
        image = np.rint(pixels.reshape(8, 8) * 255 / 16).astype("uint8")
        Image.fromarray(image).save(images / f"img{i:04d}.png")
    for split, rows in (("train", train), ("val", val)):
        pd.DataFrame({"image": [f"images/img{i:04d}.png" for i in rows],
                      "label": labels[rows]}).to_csv(dataset / (split + ".csv"), index=False)
    (dataset / "README.md").write_text(
        "Classify each grayscale image into one of ten classes.\n\n"
        "Training data: train.csv. Validation data: val.csv.\n\n"
        "Input feature: image. Target column: label.\n\nEvaluation metric: accuracy.\n", encoding="utf-8")
    archive = out / "digits.zip"
    with ZipFile(archive, "w") as bundle:
        for path in sorted(dataset.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(dataset).as_posix())

    cli = [sys.executable, "-B", str(ROOT/"Agent/agent.py")]
    reference = None
    reference_partition = None
    max_probability_difference = 0.0
    for name, source, other in (("directory", dataset, archive), ("archive", archive, dataset)):
        folder = out / name
        subprocess.run([*cli, "develop", "--data", str(source), "--out", str(folder),
                        "--strengthen", "--max-actions", "3", "--provider", "local",
                        "--train-only", "--seconds", "600"], check=True)
        subprocess.run([*cli, "validate", "--data", str(source), "--out", str(folder)], check=True)
        result = json.loads((folder/"result.json").read_text(encoding="utf-8"))
        assert result["stage"] == "full_refit" and result["run_status"] == "completed"
        assert result["train_rows"] == len(train) and result["validation_rows"] == len(val)
        assert result["charged_calls"] == 0
        replay = folder / "cross-format.csv"
        subprocess.run([*cli, "predict", "--model", str(folder/"model.joblib"), "--data", str(other),
                        "--input", "val.csv", "--output", str(replay)], check=True)
        prediction = folder/"validation-predictions.csv"
        partition = (folder/"partition.csv").read_bytes()
        max_probability_difference = max(max_probability_difference, compare_predictions(prediction, replay, len(val)))
        if reference is not None:
            assert reference_partition == partition
            max_probability_difference = max(max_probability_difference, compare_predictions(reference, prediction, len(val)))
        reference, reference_partition = prediction, partition
    print(f"Identical partitions and labels on {len(val)} images; "
          f"maximum probability difference across directory/ZIP and both replays: {max_probability_difference:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    run(parser.parse_args().out)
