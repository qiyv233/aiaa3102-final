"""Unattended training and prediction for classification data supplied with a task."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="stage",required=True)
    subs.add_parser("solve",help="Read task materials and select a classifier using training folds")
    pp=subs.add_parser("predict",help="Use a previously locked model directory")
    for k in ("run","input","output"):pp.add_argument("--"+k,type=Path,required=True)
    pp.add_argument("--template",type=Path)
    pp.add_argument("--course-accounting",action="store_true")
    subs.add_parser("verify",help="Check every packaged artifact against its SHA-256 manifest")
    if sys.argv[1:2]==["solve"]:
        from unseen import main as solve
        return solve(sys.argv[2:])
    a=parser.parse_args()
    if a.stage=="verify":
        files=json.loads((ROOT/"SHA256SUMS.json").read_text(encoding="utf8"))
        for name,expected in files.items():
            with (ROOT/name).open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
                    raise ValueError("Checksum mismatch: "+name)
        print(f"Verified {len(files)} packaged files.")
    else:
        from unseen import check_course_accounting, predict_run
        if a.course_accounting:
            check_course_accounting()
        predict_run(a.run,a.input,a.output,a.template)

if __name__=="__main__":main()
