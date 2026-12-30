"""H1b: realistic eval states taken from an actual pipeline run (plan b/r from the 14B plan, facts = values the 3B
filled), mapped to gold hops by target match. Marks slots that were stuck in that run.

Output runs/h1_state_feats/pipe.pt (same fields as h1) + meta.stuck / meta.b_ok.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/e2g_filler_3b_trained"
P = json.load(open(ROOT / RUN / "per_question.json", encoding="utf8"))["ours"]
gold = {r["qid"]: r for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl")}
recs = {r["qid"]: r for f in ["musique_eval", "2wiki_eval"] for r in iter_jsonl(ROOT / f"data/processed/{f}.jsonl") if r["qid"] in P}
STATE = json.load(open(ROOT / "runs/h1_state_feats/info.json"))["state_prompt"]


def toks(x):
    return set(norm(x or "").split())


S = []
for qid, o in P.items():
    rec, g = recs[qid], gold.get(qid)
    if not g or g["mapping_failed"] or len(g["hop_gold"]) != len(rec["hops"]):
        continue
    facts, used = [], set()
    for sid in o["order"]:
        s = o["slots"][str(sid)]
        b, r = s["b"] or "", s["relation"]
        nb = norm(b)
        cands = [i for i, h in enumerate(rec["hops"]) if i not in used and h["b"] and nb
                 and (norm(h["b"]) in nb or nb in norm(h["b"]))]
        if not cands and not nb:  # description slot: match by hop without b
            cands = [i for i, h in enumerate(rec["hops"]) if i not in used and not h["b"]]
        hop = max(cands, key=lambda i: len(toks(rec["hops"][i]["r"] or rec["hops"][i]["sub_question"]) & toks(r))) if cands else None
        if hop is not None:
            used.add(hop)
            S.append(dict(qid=qid, ds=rec["dataset"], typ=rec["type"], hop=hop, question=rec["question"],
                          facts=list(facts), br=f"{b} {r}".strip(), look=f"the {r} of {b}" if b else r,
                          pos=g["hop_gold"][hop], seen=[x for x in g["hop_gold"][:hop] if x != g["hop_gold"][hop]],
                          stuck=s["value"] is None))
        if s["value"]:
            facts.append(f"- the {r} of {b}: {s['value']}")
print("pipeline states", len(S), "stuck", sum(x["stuck"] for x in S), "of slots", sum(len(o["slots"]) for o in P.values()))

from transformers import AutoModel, AutoTokenizer  # noqa: E402
from c1.model.filler import chat_ids, load as load_lm  # noqa: E402

meta = json.loads((ROOT / "data/corpus/pooled_meta.json").read_text(encoding="utf8"))
etok = AutoTokenizer.from_pretrained(meta["model"])
emod = AutoModel.from_pretrained(meta["model"], torch_dtype=torch.float16).cuda().eval()


@torch.inference_mode()
def e5(texts, bs=128):
    outs = []
    for i in range(0, len(texts), bs):
        x = etok(["query: " + t for t in texts[i:i + bs]], padding=True, truncation=True, max_length=256,
                 return_tensors="pt").to("cuda")
        hd = emod(**x).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).to(hd.dtype)
        outs.append(torch.nn.functional.normalize(((hd * m).sum(1) / m.sum(1)).float(), dim=-1).half().cpu())
    return torch.cat(outs)


tok, lm = load_lm(adapter=str(ROOT / "runs/j2_filler_3b/adapter"))


@torch.inference_mode()
def hidden(texts, bs=16):
    outs = []
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i in range(0, len(texts), bs):
        ids = [chat_ids(tok, t) for t in texts[i:i + bs]]
        L = max(map(len, ids))
        x = torch.tensor([[pad] * (L - len(a)) + a for a in ids], device="cuda")
        m = torch.tensor([[0] * (L - len(a)) + [1] * len(a) for a in ids], device="cuda")
        outs.append(lm(input_ids=x, attention_mask=m, output_hidden_states=True).hidden_states[-1][:, -1].float().cpu().half())
    return torch.cat(outs)


st = [STATE.format(q=s["question"], facts="\n".join(s["facts"]) or "(none)", look=s["look"]) for s in S]
feats = dict(e_br=e5([s["br"] for s in S]), e_qbr=e5([f"{s['question']} {s['br']}" for s in S]), e_st=e5(st),
             h=hidden(st), pos=torch.tensor([int(s["pos"]) for s in S]), seen=[[int(x) for x in s["seen"]] for s in S],
             meta=[{k: s[k] for k in ("qid", "ds", "typ", "hop", "br", "stuck")} for s in S])
torch.save(feats, ROOT / "runs/h1_state_feats/pipe.pt")
print("saved pipe", len(S))
