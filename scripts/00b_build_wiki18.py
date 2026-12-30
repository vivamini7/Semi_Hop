"""Prepare wiki-18 for a 32GB-RAM machine (replaces the 64GB Flat index).

1. vectors : part_aa+part_ab (FAISS IndexFlatIP, header 45 bytes, 21,015,324 x 768 fp32,
             already L2-normalised) -> D:/c1_wiki18/e5_fp16.npy (memmap, 32GB) for exact rerank
2. corpus  : wiki-18.jsonl.gz (a tar.gz holding wiki_dump.jsonl) -> wiki18.jsonl + byte offsets
             (int64 .npy) + normalised title list (for the target-candidate title dictionary)
3. index   : IVF{nlist},PQ96 (inner product) trained on a random sample, all vectors added
             -> ivfpq.faiss (~2.2GB in RAM).  Search = IVF-PQ top-200 -> exact fp16 rerank.
Each step is skipped if its output exists (resumable).
"""
import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import norm_title  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="D:/c1_wiki18")
ap.add_argument("--nlist", type=int, default=16384)
ap.add_argument("--train_n", type=int, default=800_000)
ap.add_argument("--threads", type=int, default=6)
args = ap.parse_args()
D = Path(args.dir)
faiss.omp_set_num_threads(args.threads)
DIM, HDR = 768, 45
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.0f}s]", *a, flush=True)


# ---------------------------------------------------------------- 1. vectors -> fp16
fp16 = D / "e5_fp16.npy"
parts = [D / "part_aa", D / "part_ab"]
n = (sum(p.stat().st_size for p in parts) - HDR) // (DIM * 4)
if not (D / "e5_fp16.DONE").exists():
    out = np.lib.format.open_memmap(fp16, mode="w+", dtype=np.float16, shape=(n, DIM))
    row_bytes, chunk_rows = DIM * 4, 200_000
    files = [open(p, "rb") for p in parts]
    files[0].seek(HDR)
    buf, row, fi = b"", 0, 0
    while row < n:
        need = chunk_rows * row_bytes - len(buf)
        data = files[fi].read(need)
        if len(data) < need and fi + 1 < len(files):
            fi += 1
            data += files[fi].read(need - len(data))
        buf += data
        k = min(len(buf) // row_bytes, n - row)
        out[row:row + k] = np.frombuffer(buf[:k * row_bytes], dtype=np.float32).reshape(k, DIM)
        buf, row = buf[k * row_bytes:], row + k
        if (row // chunk_rows) % 10 == 0:
            log(f"fp16 {row}/{n}")
    out.flush()
    del out
    (D / "e5_fp16.DONE").write_text(str(n))
    log("fp16 done", n)
vec = np.load(fp16, mmap_mode="r")

# ---------------------------------------------------------------- 2. corpus + offsets + titles
corpus = D / "wiki18.jsonl"
if not (D / "wiki18.DONE").exists():
    offsets, titles, pos = [], [], 0
    with tarfile.open(D / "wiki-18.jsonl.gz", "r:gz") as tar, open(corpus, "wb") as out:
        member = next(m for m in tar if m.isfile())
        f = tar.extractfile(member)
        for line in f:
            offsets.append(pos)
            out.write(line)
            pos += len(line)
            c = json.loads(line)["contents"]
            titles.append(c.split("\n", 1)[0].strip().strip('"'))
            if len(offsets) % 2_000_000 == 0:
                log("corpus", len(offsets))
    np.save(D / "wiki18_offsets.npy", np.array(offsets, dtype=np.int64))
    (D / "wiki18_titles.txt").write_text("\n".join(titles), encoding="utf8")
    keys = sorted({norm_title(t) for t in titles if t})
    (D / "wiki18_title_keys.txt").write_text("\n".join(keys), encoding="utf8")
    assert len(offsets) == n, (len(offsets), n)
    (D / "wiki18.DONE").write_text(str(len(offsets)))
    log("corpus done", len(offsets), "unique title keys", len(keys))

# ---------------------------------------------------------------- 3. IVF-PQ
idx_path = D / f"ivf{args.nlist}_pq96.faiss"
if not idx_path.exists():
    rng = np.random.default_rng(13)
    sample = np.sort(rng.choice(n, args.train_n, replace=False))
    xt = np.ascontiguousarray(vec[sample].astype(np.float32))
    log("train sample", xt.shape)
    index = faiss.index_factory(DIM, f"IVF{args.nlist},PQ96", faiss.METRIC_INNER_PRODUCT)
    index.train(xt)
    log("trained")
    del xt
    step = 500_000
    for s in range(0, n, step):
        index.add(np.ascontiguousarray(vec[s:s + step].astype(np.float32)))
        if (s // step) % 4 == 0:
            log(f"added {s + step}/{n}")
    faiss.write_index(index, str(idx_path))
    log("index written", idx_path)
log("all done")
