"""P3b: plan-vs-gold edit labels by the 14B as an offline annotator (gold decomposition shown; evaluation only,
never used inside the pipeline). Rule labels (p3_plan_edits.py) fail on MuSiQue: free-text gold steps, missing
gold targets.

Per plan slot exactly one label (MECE over slots):
  MATCH     asks the same fact as gold step i
  RELATION  right target as gold step i, but asks a different fact            -> change relation
  RETARGET  asks gold step i's fact about a wrong target                       -> change target
  SPLIT     asks two or more gold steps at once (e.g. paternal grandfather)    -> split
  MERGE     repeats a step another slot already covers                         -> merge / drop
  DELETE    no gold step needs it                                              -> drop
  REASON    compares / combines earlier slots                                  -> keep
Per gold step: covered or MISSING (no slot covers it)                          -> insert
Output format (short, to keep the 14B fast):  "1 MATCH 1; 2 RELATION 2; 3 DELETE -; missing: 3"
"""
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.io import iter_jsonl, norm, write_json  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402

OUT = ROOT / "runs/p3_plan_edits"
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
BIG = "qwen2.5:14b-instruct"
cache = Cache(ROOT / "data/labels/cache_p3.jsonl")
LABELS = ("MATCH", "RELATION", "RETARGET", "SPLIT", "MERGE", "DELETE", "REASON")

PROMPT = """You compare a plan with the correct reasoning steps of a multi-hop question.

Question: {q}

Correct steps (each finds one fact; "->" gives its answer){cmp}:
{gold}

Plan (each slot looks up one fact; "Slot j" means the answer of slot j):
{plan}

Label every plan slot with exactly one of:
MATCH i    - asks the same fact as correct step i (wording may differ)
RELATION i - is about the right thing for step i but asks a different fact
RETARGET i - asks step i's kind of fact, but about the wrong entity
SPLIT i    - asks several correct steps at once in one slot (e.g. "paternal grandfather" = father of father); i = first of them
MERGE i    - repeats step i that another slot already covers
DELETE -   - no correct step needs it
REASON -   - compares or combines answers of earlier slots
The plan has {n} slots. Write one line per slot, in order, as
Slot k: <which correct step it asks for, in a few words> => LABEL i
Then one last line: missing: <numbers of the correct steps that no slot asks for, or none>"""


def gold_lines(rec):
    out = []
    for i, h in enumerate(rec["hops"], 1):
        ans = h.get("answer") or (h.get("triple") or [None, None, None])[2]
        if h.get("triple"):
            t = f"{h['triple'][1]} of {h['triple'][0]}"
        elif h.get("sub_question") and ">>" not in h["sub_question"]:
            t = h["sub_question"]
        else:
            b = h["b"][0] if isinstance(h.get("b"), list) else h.get("b")
            t = f"{h.get('r') or (h.get('sub_question') or '').split('>>')[-1].strip()} of {b or h.get('support_title')}"
        out.append(f"{i}. {t} -> {ans}")
    return "\n".join(out)


def parse(text, n_slots):
    lab, miss = {}, []
    for line in text.splitlines():
        m = re.match(r"\s*missing\s*:\s*(.*)$", line, re.I)
        if m:
            miss = [int(x) for x in re.findall(r"\d+", m.group(1))]
            continue
        mm = re.match(r"\s*\**\s*Slot\s*(\d+)\s*:.*=>\s*\**\s*([A-Z]+)\s*(\d+|-)?", line, re.I)
        if mm and mm.group(2).upper() in LABELS and int(mm.group(1)) <= n_slots:
            lab[int(mm.group(1))] = (mm.group(2).upper(), int(mm.group(3)) if mm.group(3) and mm.group(3).isdigit() else None)
    return lab, miss


Q = json.load(open(OUT / "questions.json", encoding="utf8"))  # from p3_plan_edits.py (plan text per question)
recs = {}
for f in ("musique", "2wiki"):
    for r in iter_jsonl(ROOT / f"data/processed/{f}_eval.jsonl"):
        recs[r["qid"]] = r
if LIMIT:
    Q = Q[:LIMIT // 2] + Q[-(LIMIT - LIMIT // 2):]
rows, t0, bad = [], time.time(), 0
for n, x in enumerate(Q):
    rec = recs[x["qid"]]
    cmp_note = (" (after the steps, the answers are compared or combined)"
                if rec.get("type") in ("comparison", "bridge_comparison") else "")
    n_slots = len(re.findall(r"^\s*Slot\s*\d+", x["plan"], re.M))
    p = PROMPT.format(q=rec["question"], gold=gold_lines(rec), plan=x["plan"].strip(), cmp=cmp_note, n=n_slots)
    k = cache.key("p3_judge_v2", BIG, p)
    o = cache.get(k)
    if o is None:
        r = chat(BIG, [dict(role="user", content=p)], num_predict=220, options=dict(num_ctx=4096))
        o = dict(content=r["message"]["content"], sec=r.get("total_duration", 0) / 1e9 - r.get("load_duration", 0) / 1e9)
        cache.put(k, o)
    n_slots = len(re.findall(r"^\s*Slot\s*\d+", x["plan"], re.M))
    lab, miss = parse(o["content"], n_slots)
    # two rule checks on top of the (lenient) 14B labels:
    #  a slot whose target is a written entity that is not in the question -> RETARGET
    #  a later slot labelled MATCH to a step an earlier slot already MATCHes -> MERGE
    nq = norm(rec["question"])
    for m in re.finditer(r"^\s*Slot\s*(\d+)\s*[=:]\s*[^()]+?\((.*)\)\s*$", x["plan"], re.M):
        k_, tgt = int(m.group(1)), m.group(2).strip().strip("\"'")
        if tgt and not re.search(r"(?:Slot\s*|#)\d+", tgt) and k_ in lab and lab[k_][0] == "MATCH":
            toks = [t for t in norm(tgt).split() if len(t) > 2]
            if toks and sum(t in nq for t in toks) / len(toks) < 0.5:
                lab[k_] = ("RETARGET", lab[k_][1])
    seen_step = set()
    for k_ in sorted(lab):
        if lab[k_][0] == "MATCH":
            if lab[k_][1] in seen_step:
                lab[k_] = ("MERGE", lab[k_][1])
            seen_step.add(lab[k_][1])
    if len(lab) < n_slots:
        bad += 1
    ops = sorted({v[0] for v in lab.values() if v[0] not in ("MATCH", "REASON")} | ({"INSERT"} if miss else set()))
    rows.append(dict(qid=x["qid"], grp=x["grp"], judge=x["judge"], question=rec["question"], plan=x["plan"],
                     gold=gold_lines(rec), raw=o["content"], slot_labels={k: list(v) for k, v in lab.items()},
                     missing=miss, ops=ops, plan_ok=not ops and len(lab) >= n_slots, parsed_all=len(lab) >= n_slots))
    if (n + 1) % 100 == 0:
        print(n + 1, f"{time.time() - t0:.0f}s", flush=True)

OPS = ("RELATION", "RETARGET", "SPLIT", "MERGE", "DELETE", "INSERT")
S = dict(n=len(rows), parse_incomplete=bad, plan_ok=sum(r["plan_ok"] for r in rows))
S["acc_plan_ok"] = round(sum(r["judge"] for r in rows if r["plan_ok"]) / max(S["plan_ok"], 1), 3)
S["acc_plan_bad"] = round(sum(r["judge"] for r in rows if not r["plan_ok"]) / max(len(rows) - S["plan_ok"], 1), 3)
S["slot_labels"] = dict(Counter(v[0] for r in rows for v in r["slot_labels"].values()).most_common())
S["missing_steps"] = sum(len(r["missing"]) for r in rows)
S["questions_with_op"] = {op: sum(op in r["ops"] for r in rows) for op in OPS}
S["acc_with_op"] = {op: round(sum(r["judge"] for r in rows if op in r["ops"]) / max(c, 1), 3)
                    for op, c in S["questions_with_op"].items()}
S["only_op"] = {op: sum(r["ops"] == [op] for r in rows) for op in OPS}
S["n_ops_hist"] = dict(sorted(Counter(len(r["ops"]) for r in rows).items()))
by = defaultdict(Counter)
for r in rows:
    g = r["grp"]
    by[g]["n"] += 1
    by[g]["plan_ok"] += r["plan_ok"]
    by[g]["correct_if_ok"] += r["judge"] and r["plan_ok"]
    by[g]["correct_if_bad"] += r["judge"] and not r["plan_ok"]
    for op in r["ops"]:
        by[g][op] += 1
S["by_group"] = {g: dict(c) for g, c in sorted(by.items())}
name = "judge" if not LIMIT else "judge_smoke"
write_json(OUT / f"{name}_summary.json", S)
write_json(OUT / f"{name}_questions.json", rows)
print(json.dumps(S, indent=1, ensure_ascii=False))
