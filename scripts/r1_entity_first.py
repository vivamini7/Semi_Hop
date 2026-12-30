"""R1: entity-first retrieval vs current 'b r' query (retrieval only, CPU).

Units: P1 ALIGNED hop units with a gold doc (runs/p1_correction/units.jsonl).
A  : current  -- E5("b r") top-k (try 0 = top 3, try 1 = next 3).
B  : entity   -- E5("b") top-50, re-ranked by E5("b r").
B2 : entity   -- E5("b") top-50, re-ranked by E5("r") (attribute only).
C  : B + title boost (title == b first, then title contains b / b contains title).
D  : pool = top-50("b") U top-50("b r"), title boost, then E5("b r").
Metric: gold doc in top-3 / top-6; also entity top-50 ceiling.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import norm  # noqa: E402
from c1.retrieval.client import Retriever  # noqa: E402

torch.set_num_threads(8)
OUT = ROOT / "runs/r1_entity_first"
OUT.mkdir(parents=True, exist_ok=True)
U = [json.loads(l) for l in open(ROOT / "runs/p1_correction/units.jsonl", encoding="utf8")]
U = [u for u in U if u["align"] == "ALIGNED" and u["gold_doc"] and u["entity"]]
print("units", len(U), flush=True)

r = Retriever(device="cpu")
r.model = r.model.float()
M = r.matrix.float()


@torch.inference_mode()
def enc(qs, batch=64):
    out = []
    for s in range(0, len(qs), batch):
        x = r.tok(["query: " + q for q in qs[s:s + batch]], padding=True, truncation=True, max_length=128,
                  return_tensors="pt")
        h = r.model(**x).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).float()
        out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1))
    return torch.cat(out)


def tm(title, b):
    nt, nb = norm(title), norm(b)
    if nt == nb:
        return 2
    return 1 if (len(nb) > 3 and nb in nt) or (len(nt) > 3 and nt in nb) else 0


E_b = enc([u["entity"] for u in U])
E_br = enc([f"{u['entity']} {u['attribute']}".strip() for u in U])
E_r = enc([u["attribute"] for u in U])
print("encoded", flush=True)

res = []
for s in range(0, len(U), 256):
    sb, sbr = E_b[s:s + 256] @ M.T, E_br[s:s + 256] @ M.T
    tb, tbr = sb.topk(50, dim=-1).indices, sbr.topk(50, dim=-1).indices
    for j in range(len(tb)):
        u = U[s + j]
        g = int(u["gold_doc"])
        pb, pbr = tb[j].tolist(), tbr[j].tolist()
        v_br = sbr[j]
        v_r = (E_r[s + j] @ M[pb].T).tolist()
        A = pbr
        B = sorted(pb, key=lambda i: -float(v_br[i]))
        B2 = [pb[k] for k in sorted(range(len(pb)), key=lambda k: -v_r[k])]
        title = {i: tm(r.docs[i][0], u["entity"]) for i in set(pb) | set(pbr)}
        C = sorted(pb, key=lambda i: (-title[i], -float(v_br[i])))
        D = sorted(set(pb) | set(pbr), key=lambda i: (-title[i], -float(v_br[i])))
        row = dict(qid=u["qid"], grp=u["grp"], ds=u["grp"].split("_")[0], shown=u["gold_doc_shown"],
                   b_top50=g in pb, gold_title=tm(r.docs[g][0], u["entity"]))
        for nm, lst in dict(A=A, B=B, B2=B2, C=C, D=D).items():
            row[nm + "@3"] = g in lst[:3]
            row[nm + "@6"] = g in lst[:6]
        res.append(row)

S = {}
for key, sel in [("all", lambda x: True), ("musique", lambda x: x["ds"] == "musique"), ("2wiki", lambda x: x["ds"] == "2wiki"),
                 ("musique_not_shown", lambda x: x["ds"] == "musique" and not x["shown"]),
                 ("2wiki_not_shown", lambda x: x["ds"] == "2wiki" and not x["shown"])]:
    R = [x for x in res if sel(x)]
    if not R:
        continue
    S[key] = dict(n=len(R), **{k: round(sum(x[k] for x in R) / len(R), 3) for k in
                               ["A@3", "A@6", "B@3", "B@6", "B2@3", "B2@6", "C@3", "C@6", "D@3", "D@6", "b_top50"]},
                  gold_title_eq=round(sum(x["gold_title"] == 2 for x in R) / len(R), 3),
                  gold_title_any=round(sum(x["gold_title"] >= 1 for x in R) / len(R), 3))
json.dump(S, open(OUT / "summary.json", "w", encoding="utf8"), indent=1)
json.dump(res, open(OUT / "rows.json", "w", encoding="utf8"))
print(json.dumps(S, indent=1))
