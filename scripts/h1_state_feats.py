"""H1: per-hop retrieval states + features for the hidden-state retrieval experiment.

State at hop i of a question (teacher-forced with gold earlier hops):
    question, facts found so far (earlier hops: "r of b: answer"), current lookup (b, r)
Target = that hop's gold doc (data/labels/gold_chunks.jsonl); "seen" = earlier hops' gold docs (masked at ranking).

Features saved (runs/h1_state_feats/{split}.pt):
    h      : last-layer hidden state of the trained 3B filler at the end of the state prompt (2048, fp16)
    e_br   : E5("query: b r")              (the current pair query)
    e_qbr  : E5("query: question b r")     (current 3rd-try query)
    e_st   : E5("query: state text")       (same information as h, but as text into E5)
    pos, seen, meta
Train = MuSiQue/2Wiki train questions (subset), eval = MuSiQue/2Wiki eval questions (all, no overlap with train).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n_train_mq", type=int, default=8000)
ap.add_argument("--n_train_tw", type=int, default=6000)
ap.add_argument("--limit", type=int, default=0, help="smoke: questions per split file")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--out", default=str(ROOT / "runs/h1_state_feats"))
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

gold = {r["qid"]: r for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl")}


def pair_text(h):
    if h["b"] and h["r"]:
        return f"{h['b']} {h['r']}"
    return h["sub_question"] or f"{h['b'] or ''} {h['r'] or ''}".strip()


def lookup_text(h):
    if h["b"] and h["r"]:
        return f"the {h['r']} of {h['b']}"
    return h["sub_question"] or pair_text(h)


def states_of(rec):
    g = gold.get(rec["qid"])
    if not g or g["mapping_failed"] or len(g["hop_gold"]) != len(rec["hops"]):
        return []
    res = []
    for i, h in enumerate(rec["hops"]):
        prev = rec["hops"][:i]
        facts = [f"- {lookup_text(p)}: {p['answer']}" for p in prev if p.get("answer")]
        res.append(dict(qid=rec["qid"], ds=rec["dataset"], typ=rec["type"], hop=i, question=rec["question"],
                        facts=facts, br=pair_text(h), look=lookup_text(h),
                        pos=g["hop_gold"][i], seen=[x for x in g["hop_gold"][:i] if x != g["hop_gold"][i]]))
    return res


def load(files, n, seed):
    recs = []
    for f in files:
        rs = list(iter_jsonl(ROOT / f"data/processed/{f}.jsonl"))
        random.Random(seed).shuffle(rs)
        k = args.limit or n.get(f, len(rs))
        recs += rs[:k]
    return [s for r in recs for s in states_of(r)]


splits = {
    "train": load(["musique_train", "2wiki_train"], {"musique_train": args.n_train_mq, "2wiki_train": args.n_train_tw}, 7),
    "eval": load(["musique_eval", "2wiki_eval"], {}, 7),
}
for k, v in splits.items():
    print(k, len(v), "states", flush=True)

STATE = ("Question: {q}\nFacts found so far:\n{facts}\nNext lookup: {look}\n"
         "Find the document that answers the next lookup, given the question and the facts.")


def state_text(s):
    return STATE.format(q=s["question"], facts="\n".join(s["facts"]) or "(none)", look=s["look"])


# ---------- E5 (the corpus encoder; frozen)
from transformers import AutoModel, AutoTokenizer  # noqa: E402

meta = json.loads((ROOT / "data/corpus/pooled_meta.json").read_text(encoding="utf8"))
etok = AutoTokenizer.from_pretrained(meta["model"])
emod = AutoModel.from_pretrained(meta["model"], torch_dtype=torch.float16).cuda().eval()


@torch.inference_mode()
def e5(texts, max_len=256, bs=128):
    outs = []
    for i in range(0, len(texts), bs):
        x = etok(["query: " + t for t in texts[i:i + bs]], padding=True, truncation=True, max_length=max_len,
                 return_tensors="pt").to("cuda")
        hd = emod(**x).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).to(hd.dtype)
        v = (hd * m).sum(1) / m.sum(1)
        outs.append(torch.nn.functional.normalize(v.float(), dim=-1).half().cpu())
    return torch.cat(outs)


# ---------- 3B hidden state (trained filler, frozen)
from c1.model.filler import chat_ids, load as load_lm  # noqa: E402

tok, lm = load_lm(adapter=str(ROOT / "runs/j2_filler_3b/adapter"))
tok.padding_side = "left"


@torch.inference_mode()
def hidden(texts, bs):
    outs, t0 = [], time.time()
    for i in range(0, len(texts), bs):
        ids = [chat_ids(tok, t) for t in texts[i:i + bs]]
        L = max(map(len, ids))
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        x = torch.tensor([[pad] * (L - len(a)) + a for a in ids], device="cuda")
        m = torch.tensor([[0] * (L - len(a)) + [1] * len(a) for a in ids], device="cuda")
        o = lm(input_ids=x, attention_mask=m, output_hidden_states=True)
        outs.append(o.hidden_states[-1][:, -1].float().cpu().half())  # last token = end of the assistant prefix
        if (i // bs) % 200 == 0:
            print(f"  hidden {i}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
    return torch.cat(outs)


for name, S in splits.items():
    st = [state_text(s) for s in S]
    feats = dict(
        e_br=e5([s["br"] for s in S]),
        e_qbr=e5([f"{s['question']} {s['br']}" for s in S]),
        e_st=e5(st),
        h=hidden(st, args.batch),
        pos=torch.tensor([int(s["pos"]) for s in S]),
        seen=[[int(x) for x in s["seen"]] for s in S],
        meta=[{k: s[k] for k in ("qid", "ds", "typ", "hop", "br")} for s in S],
    )
    torch.save(feats, out / f"{name}.pt")
    print("saved", name, {k: tuple(v.shape) for k, v in feats.items() if torch.is_tensor(v)}, flush=True)
json.dump({k: len(v) for k, v in splits.items()} | {"state_prompt": STATE}, open(out / "info.json", "w"), indent=1)
