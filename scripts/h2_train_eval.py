"""H2: train state-aware query projections and compare per-hop retrieval (pooled corpus, E5 doc index frozen).

Query variants (doc side always the fixed E5 index; earlier hops' gold docs masked = already seen):
  zero-shot  br    : E5("b r")                       -- current pair query (tries 1-2)
             qbr   : E5("question b r")              -- current 3rd-try query
             st    : E5(state text)                  -- same info as h, as text
  trained    st+W  : norm(e_st + W e_st)             -- training alone, text state
             br+Wst: norm(e_br + W e_st)             -- (b,r) + text state       <- key control
             br+Wh : norm(e_br + W h)                -- (b,r) + 3B hidden state  <- proposed
             br+Mh : norm(e_br + MLP h)              -- same, 2-layer MLP
             Wh    : norm(W h)                       -- hidden state only (LAnR-like query, E5 docs)
Loss: InfoNCE over the whole corpus (253,809 docs), temperature tau; residual W starts at 0 (= the base query).
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "runs/h1_state_feats")
OUT = ROOT / "runs/h2_state_retrieval"
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
dev = "cuda"
D = torch.from_numpy(np.load(ROOT / "data/corpus/pooled_e5.npy")).to(dev)  # (N, 768) fp16, L2-normed
tr, ev = torch.load(IN / "train.pt"), torch.load(IN / "eval.pt")

# hold out 5% of train questions for early stopping
qids = sorted({m["qid"] for m in tr["meta"]})
random.Random(0).shuffle(qids)
dq = set(qids[: max(1, len(qids) // 20)])
idx_d = [i for i, m in enumerate(tr["meta"]) if m["qid"] in dq]
idx_t = [i for i, m in enumerate(tr["meta"]) if m["qid"] not in dq]
TAU = 0.05


def take(f, idx):
    t = torch.tensor(idx)
    return {k: (v[t] if torch.is_tensor(v) else [v[i] for i in idx]) for k, v in f.items()}


T, V = take(tr, idx_t), take(tr, idx_d)


class Q(nn.Module):
    def __init__(self, base, side, kind):
        super().__init__()
        self.base, self.side = base, side
        din = 2048 if side == "h" else 768
        if kind == "lin":
            self.f = nn.Linear(din, 768, bias=False)
            nn.init.zeros_(self.f.weight) if base else nn.init.normal_(self.f.weight, std=din ** -0.5)
        else:
            self.f = nn.Sequential(nn.Linear(din, 1024), nn.GELU(), nn.Linear(1024, 768))
            nn.init.zeros_(self.f[2].weight), nn.init.zeros_(self.f[2].bias)

    def forward(self, b):
        x = b[self.side].to(dev).float()
        y = self.f(F.normalize(x, dim=-1))  # unit-norm input keeps the residual small at the start
        if self.base:
            y = y + b[self.base].to(dev).float()
        return F.normalize(y, dim=-1)


def scores(q, seen):
    s = q.half() @ D.T
    for i, sn in enumerate(seen):
        if sn:
            s[i, sn] = -1e4
    return s


def mask_and_ce(q, b):
    s = scores(q, b["seen"]).float() / TAU
    return F.cross_entropy(s, b["pos"].to(dev))


@torch.no_grad()
def ranks(qfn, f, bs=256):
    out = []
    for i in range(0, len(f["pos"]), bs):
        b = take(f, list(range(i, min(i + bs, len(f["pos"])))))
        s = scores(qfn(b), b["seen"]).float()
        p = b["pos"].to(dev)
        ps = s.gather(1, p[:, None])
        out.append(((s > ps).sum(1) + 1).cpu())
    return torch.cat(out)


def train(name, base, side, kind, epochs=4, bs=128, lr=1e-3):
    m = Q(base, side, kind).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    n = len(T["pos"])
    best, best_state, hist = -1, None, []
    if base:  # the untrained residual model equals its base query; keep it as a candidate
        m.eval()
        best = (ranks(m, V) <= 3).float().mean().item()
        best_state = {k: v.clone() for k, v in m.state_dict().items()}
        print(f"  {name} init dev R@3 {best:.4f}", flush=True)
    for ep in range(epochs):
        perm = torch.randperm(n).tolist()
        m.train()
        tot = 0
        for i in range(0, n, bs):
            b = take(T, perm[i:i + bs])
            loss = mask_and_ce(m(b), b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(perm[i:i + bs])
        m.eval()
        r = ranks(m, V)
        r3 = (r <= 3).float().mean().item()
        hist.append(dict(epoch=ep, loss=round(tot / n, 4), dev_r3=round(r3, 4)))
        print(f"  {name} ep{ep} loss {tot / n:.3f} dev R@3 {r3:.4f}", flush=True)
        if r3 > best:
            best, best_state = r3, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    m.eval()
    torch.save(best_state, OUT / f"{name}.pt")
    return m, hist


def zs(key):
    return lambda b: F.normalize(b[key].to(dev).float(), dim=-1)


variants = {"br": zs("e_br"), "qbr": zs("e_qbr"), "st": zs("e_st")}
hists = {}
for name, base, side, kind in [("st+W", "e_st", "e_st", "lin"), ("br+Wst", "e_br", "e_st", "lin"),
                               ("br+Wh", "e_br", "h", "lin"), ("br+Mh", "e_br", "h", "mlp"), ("Wh", None, "h", "lin")]:
    m, hists[name] = train(name, base, side, kind)
    variants[name] = m

# ---------- eval (gold-pair states of the eval split, and real pipeline states if present)
def stat(r, idx):
    r = r[idx].float()
    return dict(n=len(idx), R1=round((r <= 1).float().mean().item(), 4), R3=round((r <= 3).float().mean().item(), 4),
                R10=round((r <= 10).float().mean().item(), 4), MRR=round((1 / r).mean().item(), 4))


def evaluate(f, title):
    meta = f["meta"]
    groups = {"all": list(range(len(meta)))}
    for i, mm in enumerate(meta):
        groups.setdefault(mm["ds"], []).append(i)
        groups.setdefault(f"{mm['ds']}_hop{'1' if mm['hop'] == 0 else '2+'}", []).append(i)
        if "stuck" in mm:
            groups.setdefault("stuck" if mm["stuck"] else "filled", []).append(i)
    R = {k: ranks(fn, f) for k, fn in variants.items()}
    res = {k: {g: stat(r, idx) for g, idx in groups.items()} for k, r in R.items()}
    by_q = {}
    for i, mm in enumerate(meta):
        by_q.setdefault(mm["qid"], []).append(i)
    uq = sorted(by_q)

    def boot(a, b, idx_set=None, n=2000):
        ha, hb = (R[a] <= 3).float(), (R[b] <= 3).float()
        bq = {q: [i for i in ix if idx_set is None or i in idx_set] for q, ix in by_q.items()}
        bq = {q: ix for q, ix in bq.items() if ix}
        dq_ = {q: (ha[ix].sum() - hb[ix].sum()).item() for q, ix in bq.items()}
        cnt = {q: len(ix) for q, ix in bq.items()}
        ks = sorted(bq)
        rng = random.Random(0)
        vals = []
        for _ in range(n):
            smp = [rng.choice(ks) for _ in ks]
            vals.append(sum(dq_[q] for q in smp) / sum(cnt[q] for q in smp))
        vals.sort()
        return dict(diff=round(sum(dq_.values()) / sum(cnt.values()), 4), lo=round(vals[int(.025 * n)], 4),
                    hi=round(vals[int(.975 * n)], 4))

    pairs_ = [("br+Wh", "br"), ("br+Wh", "br+Wst"), ("br+Mh", "br+Wst"), ("br+Wst", "br"), ("st+W", "st"),
              ("Wh", "br"), ("qbr", "br")]
    cmp = {f"{a} - {b}": boot(a, b) for a, b in pairs_}
    if "stuck" in groups:
        st_ = set(groups["stuck"])
        cmp |= {f"[stuck] {a} - {b}": boot(a, b, st_) for a, b in pairs_[:4]}
    print(f"\n== {title}: R@3 by group (n={len(meta)})")
    gs = [g for g in ["all", "stuck", "filled", "musique", "2wiki", "musique_hop1", "musique_hop2+", "2wiki_hop1",
                      "2wiki_hop2+"] if g in groups]
    print(f"{'variant':8s} " + " ".join(f"{g:>13s}" for g in gs))
    for k in res:
        print(f"{k:8s} " + " ".join(f"{res[k][g]['R3']:13.3f}" for g in gs))
    print(f"   group n: " + ", ".join(f"{g}={len(groups[g])}" for g in gs))
    print(f"== {title}: paired R@3 differences (cluster bootstrap by question)")
    for k, v in cmp.items():
        print(f"  {k:26s} {v}")
    return dict(eval=res, compare=cmp, n=len(meta))


summary = dict(train_hist=hists, n_train=len(T["pos"]), n_dev=len(V["pos"]), tau=TAU,
               gold_states=evaluate(ev, "eval split, gold (b, r) states"))
if (IN / "pipe.pt").exists():
    summary["pipeline_states"] = evaluate(torch.load(IN / "pipe.pt"), "pipeline states (14B plan, 3B fills)")
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
