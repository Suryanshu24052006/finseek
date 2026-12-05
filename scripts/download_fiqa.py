"""Download FiQA-2018 in BEIR format (about 17 MB zipped) into data/fiqa."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
dest = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
if (dest / "fiqa" / "corpus.jsonl").exists():
    print("already downloaded:", dest / "fiqa")
    sys.exit(0)
dest.mkdir(parents=True, exist_ok=True)
print("downloading", URL)
with urllib.request.urlopen(URL, timeout=120) as r:
    zipfile.ZipFile(io.BytesIO(r.read())).extractall(dest)
print("done:", sorted(p.name for p in (dest / "fiqa").iterdir()))
