"""Download the wiki-18 E5 Flat index and corpus (Search-R1 HF release) to D:.

The Flat index (64.6GB) does not fit in 32GB RAM, so it is only a source for
building a compressed IVF-PQ index later (scripts/00b_build_ivfpq.py).
Resumable: hf_hub_download skips completed files.
"""
import argparse
import time
from pathlib import Path

from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="D:/c1_wiki18")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
jobs = [("PeterJinGo/wiki-18-corpus", "wiki-18.jsonl.gz"),
        ("PeterJinGo/wiki-18-e5-index", "part_aa"),
        ("PeterJinGo/wiki-18-e5-index", "part_ab")]
for repo, name in jobs:
    t = time.time()
    for attempt in range(5):
        try:
            hf_hub_download(repo, name, repo_type="dataset", local_dir=str(out))
            break
        except Exception as e:  # network hiccups: retry, resume is handled by hf_hub
            print(f"retry {attempt} {name}: {e}", flush=True)
            time.sleep(30)
    print(f"done {name} in {time.time() - t:.0f}s", flush=True)
(out / "DOWNLOAD_DONE").write_text("ok")
