"""Verify the archived submission without opening the course data or running evaluation."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def verify():
    archive = ROOT / "deliverables" / "AIAA3102-final-submission.zip"
    prefix = "AIAA3102-SuperAgent/"
    with ZipFile(archive) as bundle:
        def read(path):
            return bundle.read(prefix + path)

        actual = {}
        for member in bundle.infolist():
            if member.is_dir():
                continue
            if not member.filename.startswith(prefix):
                raise ValueError(f"Unexpected archive path {member.filename}")
            name = member.filename[len(prefix):]
            if name in actual:
                raise ValueError(f"Duplicate archive path {name}")
            actual[name] = hashlib.sha256(bundle.read(member)).hexdigest()
        manifest = json.loads(read("SHA256SUMS.json"))
        del actual["SHA256SUMS.json"]
        assert actual == manifest, "Frozen archive differs from its file manifest"
        freeze = json.loads(read("freeze.json"))
        summary = json.loads(read("results/summary.json"))
        assert actual["freeze.json"] == summary["freeze_sha256"]
        assert freeze["source_version"] == summary["source_version"]
        for path, digest in freeze["source_files_sha256"].items():
            assert actual[path] == digest, path
        assert actual["report.pdf"] == hashlib.sha256((ROOT / "report.pdf").read_bytes()).hexdigest()
        assert set(summary["tasks"]) == set(freeze["tasks"]) == {"headline","coupon"}
        for task, record in summary["tasks"].items():
            path = f"results/{task}/"
            final_result = json.loads(read(path+"result.json"))
            assert all(record[field] == value for field, value in final_result.items())
            assert record["predictions_sha256"] == actual[path+"test-predictions.csv"]
            assert record["test_access_sha256"] == actual[path+"test-access.jsonl"]
            assert record["version"] == freeze["source_version"]
            assert record["model_sha256"] == actual[path+"model.joblib"]
            assert record["selected"] == freeze["tasks"][task]["selected"]
            for file, digest in freeze["tasks"][task]["locked_files_sha256"].items():
                assert actual[path+file] == digest, file
            assert abs(record["test_score"]-record["test_correct"]/record["test_rows"]) < 1e-12
            print(f"{task}: archived {record['test_correct']}/{record['test_rows']}, "
                  f"calls={record['charged_calls']}, cost={record['recorded_cost_rmb']}")
        print(f"Verified {len(manifest)} manifest entries and both model locks")


if __name__ == "__main__":
    verify()
