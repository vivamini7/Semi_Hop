"""Build the pooled paragraph corpus from every processed split, then E5-encode it.

Deviation from the runbook (wiki-18): wiki-18's 64GB Flat index does not fit in
32GB RAM, so Phase A uses the union of all paragraphs (gold + distractors) of all
train/calib/eval questions of the three datasets. Paragraph identity = (title, text).
wiki-18 is downloaded in parallel and swapped in later (see README).

Outputs: data/corpus/pooled.jsonl {id,title,text}, data/corpus/pooled_e5.npy (fp16, L2-normalised)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, write_json, write_jsonl  # noqa: E402

E5 = ("C:/Users/DMLab/.cache/huggingface/hub/models--intfloat--e5-base-v2/snapshots/"
      "f52bf8ec8c7124536f0efb74aca902b2995e5bcd")
if not Path(E5).is_dir():
    E5 = "intfloat/e5-base-v2"
ap = argparse.ArgumentParser()
ap.add_argument("--processed", default=str(ROOT / "data/processed"))
ap.add_argument("--out", default=str(ROOT / "data/corpus"))
ap.add_argument("--model", default=E5)
ap.add_argument("--max_len", type=int, default=256)
ap.add_argument("--batch", type=int, default=128)
args = ap.parse_args()
out = Path(args.out)

docs, seen = [], {}
for f in sorted(Path(args.processed).glob("*.jsonl")):
    for rec in iter_jsonl(f):
        for p in rec["paragraphs"]:
            key = (p["title"].strip(), p["text"].strip())
            if key not in seen:
                seen[key] = len(docs)
                docs.append(dict(id=str(len(docs)), title=key[0], text=key[1]))
    print(f.name, len(docs), flush=True)
write_jsonl(out / "pooled.jsonl", docs)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float16).cuda().eval()
# sort by length for efficient batching, restore order afterwards
texts = [f"passage: {d['title']} {d['text']}" for d in docs]
order = np.argsort([len(t) for t in texts])
emb = np.zeros((len(docs), model.config.hidden_size), dtype=np.float16)
t0 = time.time()
with torch.inference_mode():
    for s in range(0, len(order), args.batch):
        idx = order[s:s + args.batch]
        x = tok([texts[i] for i in idx], padding=True, truncation=True,
                max_length=args.max_len, return_tensors="pt").to("cuda")
        h = model(**x).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).to(h.dtype)
        v = (h * m).sum(1) / m.sum(1)
        emb[idx] = torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy().astype(np.float16)
        if (s // args.batch) % 200 == 0:
            print(f"{s}/{len(order)} {time.time() - t0:.0f}s", flush=True)
np.save(out / "pooled_e5.npy", emb)
write_json(out / "pooled_meta.json", dict(n_docs=len(docs), model=args.model, max_len=args.max_len,
                                          format="passage: TITLE TEXT, mean pool, L2 norm, fp16",
                                          seconds=round(time.time() - t0)))
print("done", len(docs), f"{time.time() - t0:.0f}s")
