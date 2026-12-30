"""R1b: add question context to the slot query (retrieval only, CPU). Same units as R1.
A : E5("b r");  Q : E5("question b r");  F : RRF(A, Q);  FT: F + title boost."""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from c1.io import norm
from c1.retrieval.client import Retriever
torch.set_num_threads(8)
U = [json.loads(l) for l in open(ROOT / "runs/p1_correction/units.jsonl", encoding="utf8")]
U = [u for u in U if u["align"] == "ALIGNED" and u["gold_doc"] and u["entity"]]
r = Retriever(device="cpu"); r.model = r.model.float(); M = r.matrix.float()
@torch.inference_mode()
def enc(qs, batch=64):
    out = []
    for s in range(0, len(qs), batch):
        x = r.tok(["query: " + q for q in qs[s:s + batch]], padding=True, truncation=True, max_length=128, return_tensors="pt")
        h = r.model(**x).last_hidden_state; m = x["attention_mask"].unsqueeze(-1).float()
        out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1))
    return torch.cat(out)
def tm(t, b):
    nt, nb = norm(t), norm(b)
    return 2 if nt == nb else (1 if (len(nb) > 3 and nb in nt) or (len(nt) > 3 and nt in nb) else 0)
EA = enc([f"{u['entity']} {u['attribute']}" for u in U]); EQ = enc([f"{u['question']} {u['entity']} {u['attribute']}" for u in U])
rows = []
for s in range(0, len(U), 256):
    ta = (EA[s:s+256] @ M.T).topk(50, dim=-1).indices; tq = (EQ[s:s+256] @ M.T).topk(50, dim=-1).indices
    for j in range(len(ta)):
        u = U[s + j]; g = int(u["gold_doc"]); A, Q = ta[j].tolist(), tq[j].tolist()
        f = {}
        for lst in (A, Q):
            for k, i in enumerate(lst, 1): f[i] = f.get(i, 0) + 1 / (60 + k)
        F = sorted(f, key=lambda i: -f[i]); FT = sorted(f, key=lambda i: (-tm(r.docs[i][0], u["entity"]), -f[i]))
        rows.append(dict(ds=u["grp"].split("_")[0], shown=u["gold_doc_shown"],
                         **{f"{n}@{k}": g in L[:k] for n, L in dict(A=A, Q=Q, F=F, FT=FT).items() for k in (3, 6)}))
S = {}
for key, sel in [("musique", lambda x: x["ds"] == "musique"), ("2wiki", lambda x: x["ds"] == "2wiki"),
                 ("musique_not_shown", lambda x: x["ds"] == "musique" and not x["shown"])]:
    R = [x for x in rows if sel(x)]
    S[key] = dict(n=len(R), **{k: round(sum(x[k] for x in R) / len(R), 3) for k in R[0] if "@" in k})
json.dump(S, open(ROOT / "runs/r1_entity_first/summary_qctx.json", "w"), indent=1); print(json.dumps(S, indent=1))
