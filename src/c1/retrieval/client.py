"""In-process dense retriever with the runbook §1.5 API.

The runbook runs retrieval as an HTTP server; on this single-GPU machine an
in-process object with the same interface is used instead (one process holds
E5 + the fp16 corpus matrix on GPU, ~1GB).  Every experiment goes through
`search` / `pair_search` only, which keeps C3 fixed.
"""
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]


class Retriever:
    def __init__(self, corpus_dir=ROOT / "data/corpus", name="pooled", device="cuda"):
        corpus_dir = Path(corpus_dir)
        meta = json.loads((corpus_dir / f"{name}_meta.json").read_text(encoding="utf8"))
        self.docs = []
        with open(corpus_dir / f"{name}.jsonl", encoding="utf8") as f:
            for line in f:
                d = json.loads(line)
                self.docs.append((d["title"], d["text"]))
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(meta["model"])
        self.model = AutoModel.from_pretrained(meta["model"], torch_dtype=torch.float16).to(device).eval()
        self.matrix = torch.from_numpy(np.load(corpus_dir / f"{name}_e5.npy")).to(device)
        self.masks = {}
        self._cache = {}

    def doc(self, i):
        t, x = self.docs[int(i)]
        return dict(id=str(i), title=t, text=x)

    @torch.inference_mode()
    def encode(self, queries, batch=64):
        out = []
        for s in range(0, len(queries), batch):
            x = self.tok(["query: " + q for q in queries[s:s + batch]], padding=True,
                         truncation=True, max_length=128, return_tensors="pt").to(self.device)
            h = self.model(**x).last_hidden_state
            m = x["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(v.float(), dim=-1).half())
        return torch.cat(out)

    def ranked_ids(self, queries, depth=50):
        """Top-`depth` doc ids per query (cached), before any exclusion."""
        todo = [q for q in dict.fromkeys(queries) if (q, depth) not in self._cache]
        if todo:
            q = self.encode(todo)
            for s in range(0, len(todo), 256):
                scores = q[s:s + 256] @ self.matrix.T
                top = scores.topk(depth, dim=-1)
                for qq, ids, sc in zip(todo[s:s + 256], top.indices.tolist(), top.values.tolist()):
                    self._cache[(qq, depth)] = list(zip(ids, sc))
        return [self._cache[(q, depth)] for q in queries]

    def search(self, queries, topk=20, exclude=None, mask=None, depth=50, with_text=True):
        """POST /search equivalent: [[{id,title,text,score}]] per query (ids+scores only if
        with_text=False -- avoids doc reads, which are random HDD seeks for wiki-18)."""
        exclude = exclude or [()] * len(queries)
        banned = self.masks.get(mask, set()) if mask else set()
        res = []
        for ranked, ex in zip(self.ranked_ids(queries, depth), exclude):
            ex = {int(e) for e in ex} | banned
            hits = [(i, s) for i, s in ranked if i not in ex][:topk]
            res.append([dict(self.doc(i), score=s) if with_text else dict(id=str(i), score=s)
                        for i, s in hits])
        return res

    def pair_search(self, pairs, probs=None, exclude=(), k=3, topn=20, rrf_c=60, mask=None, with_text=True):
        """Weighted RRF over one E5 query per (b, r) pair: query = f"{b} {r}"."""
        if not pairs:
            return []
        probs = probs if probs is not None else [1.0 / len(pairs)] * len(pairs)
        queries = [f"{b} {r}".strip() for b, r in pairs]
        lists = self.search(queries, topn, exclude=[exclude] * len(queries), mask=mask, with_text=with_text)
        fused, docs = {}, {}
        for p, hits in zip(probs, lists):
            for rank, d in enumerate(hits, 1):
                fused[d["id"]] = fused.get(d["id"], 0.0) + p / (rrf_c + rank)
                docs[d["id"]] = d
        top = sorted(fused, key=lambda i: -fused[i])[:k]
        return [dict(docs[i], score=fused[i]) for i in top]
