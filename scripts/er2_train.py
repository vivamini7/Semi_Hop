"""ER2: train EfficientRAG Labeler&Tagger and Filter (DeBERTa-v3-base; the paper used -large, which with AdamW
does not fit 8 GB).  Token head = FC(2) per token, chunk head = FC(2) on mean-pooled embedding (Labeler only).
Loss = token CE (useful class weight --pos_w) + chunk CE.  Usage: er2_train.py labeler|filter
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("which", choices=["labeler", "filter"])
ap.add_argument("--base", default="microsoft/deberta-v3-base")
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--max_len", type=int, default=384)
ap.add_argument("--pos_w", type=float, default=5.0)
ap.add_argument("--limit", type=int, default=0)
if __name__ == "__main__":
    args = ap.parse_args()
    OUT = ROOT / f"runs/er2_{args.which}"
    OUT.mkdir(parents=True, exist_ok=True)


class ERModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.enc = AutoModel.from_pretrained(base)
        d = self.enc.config.hidden_size
        self.tok = nn.Linear(d, 2)
        self.chunk = nn.Linear(d, 2)

    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return self.tok(h), self.chunk((h * m).sum(1) / m.sum(1))


def encode(tok, x, which, max_len):
    if which == "labeler":
        e = tok(x["query"], x["chunk"], is_split_into_words=True, truncation="only_second", max_length=max_len)
        seq = e.sequence_ids()
        lab = [x["labels"][w] if (w is not None and s == 1) else -100 for w, s in zip(e.word_ids(), seq)]
        return e["input_ids"], lab, x["tag"]
    e = tok(x["words"], is_split_into_words=True, truncation=True, max_length=max_len)
    lab = [x["labels"][w] if w is not None else -100 for w in e.word_ids()]
    return e["input_ids"], lab, -100


def collate(items, pad):
    L = max(len(i[0]) for i in items)
    ids = torch.tensor([i[0] + [pad] * (L - len(i[0])) for i in items])
    am = torch.tensor([[1] * len(i[0]) + [0] * (L - len(i[0])) for i in items])
    lab = torch.tensor([i[1] + [-100] * (L - len(i[1])) for i in items])
    tag = torch.tensor([i[2] for i in items])
    return ids, am, lab, tag


def main():
    rows = [json.loads(l) for l in open(ROOT / f"data/efficientrag/{args.which}.jsonl", encoding="utf8")]
    if args.limit:
        rows = rows[:args.limit]
    tok = AutoTokenizer.from_pretrained(args.base)
    data = {k: [encode(tok, x, args.which, args.max_len) for x in rows if x["dev"] == (k == "dev")] for k in ["train", "dev"]}
    print({k: len(v) for k, v in data.items()}, flush=True)
    model = ERModel(args.base).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = int(len(data["train"]) * args.epochs / (args.bs * args.accum))
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.cuda.amp.GradScaler()
    wt = torch.tensor([1.0, args.pos_w], device="cuda")
    tr = data["train"]
    step, t0, it = 0, time.time(), 0
    order = []
    model.train()
    while step < steps:
        if not order:
            order = list(range(len(tr)))
            random.Random(step).shuffle(order)
        # length-bucketed batches keep padding small
        chunk = sorted(order[:args.bs * 50], key=lambda i: len(tr[i][0]))
        order = order[args.bs * 50:]
        batches = [chunk[i:i + args.bs] for i in range(0, len(chunk), args.bs)]
        random.shuffle(batches)
        for b in batches:
            ids, am, lab, tag = (t.cuda() for t in collate([tr[i] for i in b], tok.pad_token_id))
            with torch.autocast("cuda", dtype=torch.float16):
                lt, lc = model(ids, am)
            loss = F.cross_entropy(lt.float().view(-1, 2), lab.view(-1), weight=wt, ignore_index=-100)
            if args.which == "labeler":
                loss = loss + F.cross_entropy(lc.float(), tag)
            scaler.scale(loss / args.accum).backward()
            it += 1
            if it % args.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sch.step()
                step += 1
                if step % 200 == 0:
                    print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
                if step >= steps:
                    break
    model.eval()
    tp = fp = fn = tag_ok = n_tag = 0
    with torch.no_grad():
        dv = data["dev"]
        for i in range(0, len(dv), 32):
            ids, am, lab, tag = (t.cuda() for t in collate(dv[i:i + 32], tok.pad_token_id))
            with torch.autocast("cuda", dtype=torch.float16):
                lt, lc = model(ids, am)
            p = lt.argmax(-1)
            m = lab != -100
            tp += ((p == 1) & (lab == 1) & m).sum().item()
            fp += ((p == 1) & (lab == 0) & m).sum().item()
            fn += ((p == 0) & (lab == 1) & m).sum().item()
            if args.which == "labeler":
                tag_ok += (lc.argmax(-1) == tag).sum().item()
                n_tag += len(tag)
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    res = dict(token_precision=round(prec, 4), token_recall=round(rec, 4), token_f1=round(2 * prec * rec / max(1e-9, prec + rec), 4),
               tag_acc=round(tag_ok / max(1, n_tag), 4) if n_tag else None, steps=steps, sec=round(time.time() - t0))
    print(res, flush=True)
    torch.save(model.state_dict(), OUT / "model.pt")
    tok.save_pretrained(OUT)
    json.dump(res | vars(args), open(OUT / "dev.json", "w"), indent=1)


if __name__ == "__main__":
    main()
