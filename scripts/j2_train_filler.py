"""J2: QLoRA training of the small slot filler (Qwen2.5-3B-Instruct, 4-bit nf4 + LoRA, fp16 on RTX 2070S).

Data: data/fill_train/fill_sft.jsonl (J1). Loss on the target JSON only. Dev = J1's held-out questions.
After training: offline dev check, base 3B (adapter off) vs trained, against the J1 labels:
  none_acc (label NONE -> says NONE), value_acc (label value -> value matches), quote_ok (quote copied from evidence).
  (Labels come partly from 7B/14B outputs, so this is a sanity check; the real test is the E2g rerun.)
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import norm, write_json  # noqa: E402
from c1.model.filler import chat_ids, load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(ROOT / "data/fill_train/fill_sft.jsonl"))
ap.add_argument("--out", default=str(ROOT / "runs/j2_filler_3b"))
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--accum", type=int, default=16)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--max_len", type=int, default=1536)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--eval_only", action="store_true")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(13)

rows = [json.loads(l) for l in open(args.data, encoding="utf8")]
train = [r for r in rows if not r["dev"]]
dev = [r for r in rows if r["dev"]]
if not train:  # smoke data (all held out)
    train = dev
if args.limit:
    train, dev = train[:args.limit], dev[:max(10, args.limit // 10)]
print("train", len(train), "dev", len(dev), flush=True)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402

tok, model = load()
adapter_dir = out / "adapter"
if not args.eval_only:
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    enc = []
    for r in train:
        pi, ti = chat_ids(tok, r["prompt"], r["target"])
        ids = (pi + ti)[-args.max_len:]
        lab = ([-100] * len(pi) + ti)[-args.max_len:]
        enc.append((ids, lab))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    # resume after a native crash (bitsandbytes segfault seen at step 100): adapter + optimizer + step every 20 steps
    ck = out / "ckpt"
    start_step, log = 0, []
    if (ck / "state.pt").exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(str(ck / "adapter" / "adapter_model.safetensors")))
        st = torch.load(ck / "state.pt", weights_only=False)
        opt.load_state_dict(st["opt"])
        start_step, log = st["step"], st["log"]
        print("resumed at step", start_step, flush=True)
    steps = math.ceil(len(enc) * args.epochs / args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * max(0.0, 1 - s / steps))
    for _ in range(start_step):
        sched.step()
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    rng = random.Random(13)
    order = []
    while len(order) < len(enc) * args.epochs:
        o = list(range(len(enc)))
        rng.shuffle(o)
        order += o
    order = order[:int(len(enc) * args.epochs)]
    t0, run = time.time(), 0.0
    for i, j in enumerate(order):
        if i < start_step * args.accum:
            continue
        ids, lab = enc[j]
        x = torch.tensor([ids], device="cuda")
        y = torch.tensor([lab], device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=x, labels=y).loss / args.accum
        scaler.scale(loss).backward()
        run += loss.item()
        if (i + 1) % args.accum == 0 or i + 1 == len(order):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step = (i + 1) // args.accum
            log.append(dict(step=step, loss=round(run, 4), sec=round(time.time() - t0)))
            if step % 10 == 0:
                print(f"step {step}/{steps} loss {run:.4f} {time.time() - t0:.0f}s", flush=True)
            if step % 20 == 0:
                model.save_pretrained(ck / "adapter")
                torch.save(dict(opt=opt.state_dict(), step=step, log=log), ck / "state.pt")
            run = 0.0
    model.save_pretrained(adapter_dir)
    write_json(out / "train_log.json", dict(args=vars(args), n_train=len(enc), steps=steps, log=log))
    model.eval()
else:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()


@torch.inference_mode()
def gen(prompt):
    ids = torch.tensor([chat_ids(tok, prompt)], device="cuda")
    o = model.generate(ids, max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()


def is_none(v):
    return not norm(v) or norm(v) in ("none", "unknown", "n a", "null")


def judge_dev(tagname):
    st = dict(none_n=0, none_ok=0, val_n=0, val_ok=0, quote_ok=0, said_value=0, parse_fail=0)
    outs = []
    for r in dev:
        o = gen(r["prompt"])
        lab = json.loads(r["target"])
        try:
            d = json.loads(o)
            v, qt = str(d.get("value", "")), str(d.get("quote", "") or "")
        except Exception:
            m = re.search(r"\{.*\}", o, re.S)
            st["parse_fail"] += 1
            v, qt = "", ""
        ev = norm(r["prompt"].split("Evidence:")[1].split("Use ONLY")[0]) if "Evidence:" in r["prompt"] else ""
        if is_none(lab["value"]):
            st["none_n"] += 1
            st["none_ok"] += is_none(v)
        else:
            st["val_n"] += 1
            a, b = norm(v), norm(lab["value"])
            st["val_ok"] += bool(a) and (a in b or b in a)
        if not is_none(v):
            st["said_value"] += 1
            st["quote_ok"] += bool(norm(qt)) and norm(qt) in ev
        outs.append(dict(qid=r["qid"], src=r["src"], label=lab, out=o))
    res = dict(n=len(dev), none_acc=round(st["none_ok"] / max(1, st["none_n"]), 4),
               value_acc=round(st["val_ok"] / max(1, st["val_n"]), 4),
               quote_ok_rate=round(st["quote_ok"] / max(1, st["said_value"]), 4), **st)
    write_json(out / f"dev_outputs_{tagname}.json", outs)
    return res


summary = {}
with model.disable_adapter():
    summary["base_3b"] = judge_dev("base")
summary["trained_3b"] = judge_dev("trained")
write_json(out / "dev_summary.json", summary)
print(json.dumps(summary, indent=1))
