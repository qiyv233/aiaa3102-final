"""Create local runtime settings for the separately provisioned Qwen encoder."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--python",default=sys.executable)
    p.add_argument("--python-library",type=Path)
    p.add_argument("--rate",required=True,type=float,help="Standard RMB per million input tokens")
    p.add_argument("--price-source",required=True)
    p.add_argument("--price-date",help="Supply the verified historical date for formal evaluation")
    a=p.parse_args()
    if a.rate<=0 or (a.price_date is not None and a.price_date!="2026-10-21"):
        p.error("Positive rate and the required course date are needed for evaluation")
    if a.output.exists():p.error("Choose a new config path")
    fingerprints=json.loads((Path(__file__).with_name("encoder-files.json")).read_text())
    for name,h in fingerprints.items():
        with (a.model_dir/name).open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=h:raise ValueError("Encoder file differs: "+name)
    folder=a.output.resolve().parent;folder.mkdir(exist_ok=True,parents=True)
    cfg=dict(model="ops-qwen3-embedding-0.6b",python=a.python,model_dir=str(a.model_dir.resolve()),
             cache_dir=str(folder/"vector-cache"),input_rmb_per_million=a.rate,output_rmb_per_million=0,
             price_source=a.price_source,budget_phase="evaluation" if a.price_date else "development")
    if a.price_date:cfg["price_date"]=a.price_date
    if a.python_library:cfg["python_library"]=str(a.python_library.resolve())
    a.output.write_text(json.dumps(cfg,indent=2),encoding="utf8")

if __name__=="__main__":main()
