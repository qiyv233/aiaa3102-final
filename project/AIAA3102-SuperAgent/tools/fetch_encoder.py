"""Fetch the four official encoder files and verify each expected SHA-256."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,tempfile
from urllib.request import urlopen

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dest",required=True,type=Path)
args=parser.parse_args()
args.dest.mkdir(parents=True,exist_ok=True)
expected=json.loads(Path(__file__).with_name("encoder-files.json").read_text())
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
for name,digest in expected.items():
    final=args.dest/name
    if final.exists():
        if sha(final)!=digest:raise ValueError(f"Existing file differs: {name}")
        continue
    url="https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/main/"+name
    with tempfile.NamedTemporaryFile(dir=args.dest,delete=False) as f:
        temp=Path(f.name)
        try:
            with urlopen(url,timeout=180) as resp:shutil.copyfileobj(resp,f)
        except Exception:
            f.close(); temp.unlink(missing_ok=True);raise
    try:
        if sha(temp)!=digest:raise ValueError(f"Downloaded file differs: {name}")
        os.replace(temp,final)
    finally:temp.unlink(missing_ok=True)
    print(name, "verified")

