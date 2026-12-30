"""wiki-18 retriever with the same API as the pooled Retriever.

Two search paths, same ranking function (E5 inner product):
  * prefetch(queries): EXACT top-`depth` for a known batch of queries, by one sequential scan
    of the 32GB fp16 matrix on D: (HDD: sequential read ~3-5 min, any number of queries).
    Results go to the in-memory cache (optionally persisted), so later search / pair_search
    calls on those strings are Flat-exact.  Used for E3 and state building.
  * ranked_ids fallback for unseen queries: IVF-PQ proposes `cand` ids, exact inner products
    are recomputed from the memmap (approximate; random HDD reads -> slow).
Doc text is read lazily from wiki18.jsonl via byte offsets.
"""
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from c1.retrieval.client import Retriever

E5 = ("C:/Users/DMLab/.cache/huggingface/hub/models--intfloat--e5-base-v2/snapshots/"
      "f52bf8ec8c7124536f0efb74aca902b2995e5bcd")
if not Path(E5).is_dir():
    E5 = "intfloat/e5-base-v2"


class WikiRetriever(Retriever):
    def __init__(self, wiki_dir="D:/c1_wiki18", index_name="ivf16384_pq96.faiss", nprobe=1024,
                 cand=1000, device="cuda", threads=6, cache_file=None):
        self.dir = Path(wiki_dir)
        self.index_name, self.nprobe, self.threads = index_name, nprobe, threads
        self.index = None  # IVF-PQ loaded lazily (2.2GB RAM) only for the fallback path
        self.vec = np.load(self.dir / "e5_fp16.npy", mmap_mode="r")
        self.offsets = np.load(self.dir / "wiki18_offsets.npy")
        self.corpus = open(self.dir / "wiki18.jsonl", "rb")
        self.cand = cand
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(E5)
        self.model = AutoModel.from_pretrained(E5, torch_dtype=torch.float16).to(device).eval()
        self.masks = {}
        self.cache_file = Path(cache_file) if cache_file else None
        self._cache = {}
        if self.cache_file and self.cache_file.exists():
            self._cache = pickle.loads(self.cache_file.read_bytes())
        self.n_fallback = 0

    def save_cache(self):
        if self.cache_file:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_bytes(pickle.dumps(self._cache))

    def doc(self, i):
        self.corpus.seek(int(self.offsets[int(i)]))
        c = json.loads(self.corpus.readline())["contents"]
        title, _, text = c.partition("\n")
        return dict(id=str(int(i)), title=title.strip().strip('"'), text=text.strip())

    @torch.inference_mode()
    def prefetch(self, queries, depth=50, chunk=262144, qbatch=1024, log_every=10):
        """Exact (Flat-equivalent) top-`depth` for all `queries` in one sequential scan."""
        todo = [q for q in dict.fromkeys(queries) if (q, depth) not in self._cache]
        if not todo:
            return 0
        Q = self.encode(todo)  # (nq, 768) fp16 on GPU
        nq, N = len(todo), self.vec.shape[0]
        best_s = torch.full((nq, depth), -1e4, device=self.device, dtype=torch.float32)
        best_i = torch.full((nq, depth), -1, device=self.device, dtype=torch.int64)
        starts = list(range(0, N, chunk))
        read = lambda s: np.array(self.vec[s:s + chunk])  # sequential HDD read
        t0 = time.time()
        with ThreadPoolExecutor(1) as pool:
            fut = pool.submit(read, starts[0])
            for ci, s in enumerate(starts):
                block = fut.result()
                if ci + 1 < len(starts):
                    fut = pool.submit(read, starts[ci + 1])
                X = torch.from_numpy(block).to(self.device)
                for a in range(0, nq, qbatch):
                    sc = Q[a:a + qbatch] @ X.T  # fp16 (qbatch x chunk) ~0.5GB; no fp32 copy
                    v, i = sc.topk(min(depth, X.shape[0]), dim=-1)
                    v = v.float()
                    del sc
                    cs = torch.cat([best_s[a:a + qbatch], v], 1)
                    cidx = torch.cat([best_i[a:a + qbatch], i + s], 1)
                    top = cs.topk(depth, dim=-1)
                    best_s[a:a + qbatch] = top.values
                    best_i[a:a + qbatch] = cidx.gather(1, top.indices)
                del X
                if log_every and ci % log_every == 0:
                    print(f"  scan {s + len(block):,}/{N:,}  {time.time() - t0:.0f}s", flush=True)
        for q, ids, sc in zip(todo, best_i.tolist(), best_s.tolist()):
            self._cache[(q, depth)] = list(zip(ids, sc))
        return nq

    def _load_index(self):
        import faiss
        faiss.omp_set_num_threads(self.threads)
        self.index = faiss.read_index(str(self.dir / self.index_name))
        faiss.extract_index_ivf(self.index).nprobe = self.nprobe

    def approx_ranked(self, queries, depth=50):
        """IVF-PQ + exact rerank from the memmap (no cache)."""
        if self.index is None:
            self._load_index()
        q = self.encode(list(queries)).float().cpu().numpy()
        _, I = self.index.search(q, self.cand)
        out = []
        for qv, ids in zip(q, I):
            ids = np.unique(ids[ids >= 0])  # sorted -> sequential-ish memmap reads
            exact = self.vec[ids].astype(np.float32) @ qv
            order = np.argsort(-exact)[:depth]
            out.append([(int(ids[j]), float(exact[j])) for j in order])
        return out

    def ranked_ids(self, queries, depth=50):
        todo = [q for q in dict.fromkeys(queries) if (q, depth) not in self._cache]
        if todo:
            self.n_fallback += len(todo)
            for qq, r in zip(todo, self.approx_ranked(todo, depth)):
                self._cache[(qq, depth)] = r
        return [self._cache[(q, depth)] for q in queries]
