"""E2g: first end-to-end run, no training (pooled corpus = gold documents included -> optimistic upper bound).

Sample = the E2e 250 questions (same seed / procedure).
Ours  : 14B greedy plan (E2e cache, 1 call) -> slots in dependency order; per slot up to 3 tries
        try 1: pair_search (b, r) top-3   try 2: same pair, next 3 (seen excluded)   try 3: "question b r" top-3
        after each try 7B LOOKUP on that try's 3 docs (value + exact quote; R0). Exclusion is per slot. Filled -> value feeds '#k' dependents.
        Slot NONE after 3 tries -> stuck (independent slots still run). Stop = plan exhausted | stuck | step cap.
        Answer: 7B reader on all evidence + filled facts.
Baselines (7B reader, same prompt): closed book | Naive RAG (question top-5) |
        iterative question retrieval (Iter-RetGen style: query = question + previous answer guess, 3 docs/round,
        rounds = our retrieval calls for that question, max 6).
Scoring: EM / F1 (SQuAD norm), LLM judge = 14B (only when EM = 0).
Diagnostics (ours): stop reason, premature stop (plan exhausted, a gold doc missing) split into plan miss
        (E2e: 14B plan does not cover every gold hop) / judge error; wrong-answer cause = first failure in
        order plan miss -> first bad slot (stuck or value not a gold hop answer: retrieval failure if that slot's
        own retrievals contain no gold doc, else fill failure) -> answer failure; NONE count per slot.
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c1.candidates.slot_plan import LOOKUP, PLAN_EX, PLAN_SYS, _is_ref, _parse_plan  # noqa: E402
from c1.io import iter_jsonl, norm, write_json  # noqa: E402
from c1.llm import Cache, chat  # noqa: E402
from c1.loop.pipeline import em_f1  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--planner", default="qwen2.5:14b-instruct")
ap.add_argument("--filler", default="qwen2.5:7b-instruct")
ap.add_argument("--reader", default="qwen2.5:7b-instruct")
ap.add_argument("--final", default="qwen2.5:14b-instruct",
                help="big LLM for the final answer; every method also gets a '<cond>_final' row answered by it")
ap.add_argument("--judge", default="qwen2.5:14b-instruct")
ap.add_argument("--tries", type=int, default=3)
ap.add_argument("--step_cap", type=int, default=12)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--feedback", default="none", choices=["none", "t1", "random", "read", "verify", "verify_oracle", "assist", "oracle_diag"],
                help="t1: big-LLM diagnosis when a slot's first try is NONE; random: same call on random slots")
ap.add_argument("--fb_rate", type=float, default=0.0, help="random: share of slots intervened (match t1)")
ap.add_argument("--fb_actions", default="fill,query,replan")
ap.add_argument("--fb_model", default="qwen2.5:14b-instruct")
ap.add_argument("--read_on", default="all", choices=["first", "all"],
                help="read: the big LLM re-reads the same docs after a 3B NONE (first try only, or every try)")
ap.add_argument("--oracle_classes", default="READ,RETRIEVE,PLAN,UPSTREAM",
                help="oracle_diag: gold-diagnosed classes that get their fix (others are left alone)")
ap.add_argument("--verify_budget", type=int, default=2,
                help="verify: big-LLM checks per question when a slot is stuck after all normal tries")
ap.add_argument("--cache", default="data/labels/cache_e2g2.jsonl", help="v2 cache stores token/latency stats")
ap.add_argument("--out", default=str(ROOT / "runs/e2g_end_to_end"))
ap.add_argument("--plan_cache", default="data/labels/cache_plans_greedy.jsonl", help="fresh file = re-time plans")
ap.add_argument("--big", action="store_true", help="~1,000-question sample (superset of the 250)")
ap.add_argument("--reason_slots", action="store_true",
                help="a slot over >= 2 earlier answers (later(Slot 2, Slot 4)) is not looked up; the final answer decides")
ap.add_argument("--ev_window", action="store_true",
                help="LOOKUP shows the first sentence + sentences closest to 'b r' instead of the first 600 chars")
ap.add_argument("--plan_format", default="json", choices=["json", "slot", "slot2"],
                help="slot: compact 'Slot k = relation(target)' lines (no anchor/needs fields, no JSON keys)")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pcache = Cache(ROOT / args.plan_cache)
cache = Cache(ROOT / args.cache)
COST = []  # cost log of the question/condition being run
CTX = dict(num_ctx=8192)

# ---------- sample (identical to E2e)
pairs = {r["qid"]: r["pairs"] for r in iter_jsonl(ROOT / "data/labels/gold_pairs.jsonl") if r["split"] == "eval"}
rng = random.Random(13)
sample, mq, tw = [], defaultdict(list), defaultdict(list)
for r in iter_jsonl(ROOT / "data/processed/musique_eval.jsonl"):
    if r["qid"] in pairs and all(p["valid"] for p in pairs[r["qid"]]):
        mq[f"musique_{r['type'][0]}hop"].append(r)
for r in iter_jsonl(ROOT / "data/processed/2wiki_eval.jsonl"):
    if r["qid"] in pairs and all(p["valid"] for p in pairs[r["qid"]]):
        tw[f"2wiki_{r['type']}"].append(r)
for grp, n in [(g, 50) for g in sorted(mq)] + [(g, 25) for g in sorted(tw)]:
    pool = (mq | tw)[grp]
    for r in rng.sample(pool, min(n, len(pool))):
        sample.append((grp, r))

if args.big:  # extend the 250 E2h questions (kept as is) to ~1,000: MuSiQue 175 per hop type, 2Wiki 125 per type
    rng2, have, cnt = random.Random(29), {r["qid"] for _, r in sample}, defaultdict(int)
    for grp, _ in sample:
        cnt[grp] += 1
    for grp in sorted(mq) + sorted(tw):
        rest = [r for r in (mq | tw)[grp] if r["qid"] not in have]
        need = (175 if grp.startswith("musique") else 125) - cnt[grp]
        for r in rng2.sample(rest, max(0, min(need, len(rest)))):
            sample.append((grp, r))
if args.limit:
    sample = sample[::max(1, len(sample) // args.limit)][:args.limit]
gold_docs = {r["qid"]: r["hop_gold"] for r in iter_jsonl(ROOT / "data/labels/gold_chunks.jsonl")}
plan_cov = {q: v["matched"] == v["n_gold"] for q, v in
            json.load(open(ROOT / "runs/e2e_plan_quality/per_question.json", encoding="utf8"))[args.planner].items()}
print("sample", len(sample), flush=True)

from c1.retrieval.client import Retriever  # noqa: E402  (after sampling: loads the GPU matrix)
ret = Retriever()

# filler: an Ollama model name, or "hf:<adapter dir>" / "hf:base" for the HF Qwen2.5-3B-Instruct small filler
hf = None
if args.filler.startswith("hf:"):
    from c1.model.filler import HFFiller  # noqa: E402
    ad = args.filler[3:]
    hf = HFFiller(adapter=None if ad == "base" else str(ROOT / ad))


def fill(prompt):
    if hf is None:
        return llm("lookup", args.filler, prompt, json_mode=True, num_predict=120)
    k = cache.key("lookup", args.filler, prompt)
    o = cache.get(k)
    if o is None:
        t = time.time()
        c = hf(prompt)
        o = dict(content=c, gen=len(hf.tok(c, add_special_tokens=False)["input_ids"]),
                 prompt=len(hf.tok(prompt, add_special_tokens=False)["input_ids"]), sec=time.time() - t)
        cache.put(k, o)
    COST.append(dict(kind="lookup", model=args.filler, gen=o["gen"], prompt=o["prompt"], sec=o["sec"]))
    return o["content"]


def llm(tag, model, prompt, json_mode=False, num_predict=64):
    k = cache.key(tag, model, prompt)
    o = cache.get(k)
    if o is None:
        r = chat(model, [dict(role="user", content=prompt)], json_mode=json_mode, num_predict=num_predict, options=CTX)
        load = r.get("load_duration", 0) / 1e9  # model swap time (8 GB GPU) is kept apart from compute time
        o = dict(content=r["message"]["content"], gen=r.get("eval_count", 0), prompt=r.get("prompt_eval_count", 0),
                 sec=r.get("total_duration", 0) / 1e9 - load, load=load)
        cache.put(k, o)
    if tag != "judge":
        COST.append(dict(kind=tag, model=model, gen=o["gen"], prompt=o["prompt"], sec=o["sec"]))
    return o["content"]


PLAN_SYS_SLOT = (
    "Break the question into the facts (slots) that must be looked up, in order. Each slot is one lookup, "
    "written on its own line as\nSlot k = relation(target)\nRules:\n"
    "- target: an entity copied exactly from the question, or \"Slot j\" meaning the answer of slot j, "
    "or empty if the slot is a description to search for (no named entity).\n"
    "- relation: short knowledge-base phrase (1-5 words), e.g. 'director', 'date of birth', "
    "'country of citizenship', 'place of death'. Make implicit facts explicit "
    "(a comparison needs the same fact for each compared item).\n"
    "Output only the slot lines.")


PLAN_SYS_SLOT2 = (
    "Break the question into the facts (slots) that must be looked up, in order. Each slot looks up one "
    "attribute of one target, written on its own line as\nSlot k = attribute(target)\nRules:\n"
    "- target: the entity the fact is about: a name copied exactly from the question, or \"Slot j\" meaning "
    "the answer of slot j. Leave it empty only if the fact is about no named entity at all.\n"
    "- attribute: what is asked about the target. Prefer a short knowledge-base phrase ('director', "
    "'date of birth', 'country of citizenship', 'place of death'); otherwise a short phrase taken from the "
    "question ('actor who played Father', 'most common religion'). If the fact also involves a second entity "
    "or an earlier answer, put it inside the attribute, writing an earlier answer as [Slot j] "
    "(e.g. 'year it became capital of [Slot 3]').\n"
    "- One slot = one hop: do not ask two hops in one slot, and do not add lookups the question does not need.\n"
    "- Make implicit facts explicit (a comparison needs the same fact for each compared item).\n"
    "Output only the slot lines.")
PLAN_EX_SLOT2 = [  # MuSiQue *train* questions, hand-written plans
    ("Who was the last person hanged in the country of citizenship of Never in a Million Years' singer?",
     "Slot 1 = performer(Never in a Million Years)\nSlot 2 = country of citizenship(Slot 1)\nSlot 3 = last person hanged(Slot 2)"),
    ("When did the voters of the state WSME is located vote again for the party that dominated South Carolina's legislature?",
     "Slot 1 = state where located(WSME)\nSlot 2 = party that dominated the legislature(South Carolina)\n"
     "Slot 3 = year its voters voted again for [Slot 2](Slot 1)"),
    ("Who founded the chain of music-themed restaurants with its first establishment in the birthplace of a Torpedo Bay cast member?",
     "Slot 1 = cast member(Torpedo Bay)\nSlot 2 = place of birth(Slot 1)\n"
     "Slot 3 = music-themed restaurant chain first opened in(Slot 2)\nSlot 4 = founded by(Slot 3)"),
]
RREF = re.compile(r"\[?Slot\s*(\d+)\]?")


def rel_refs(rel):  # slot2: earlier answers named inside the attribute ('capital of [Slot 3]')
    return [int(x) for x in RREF.findall(rel or "")] if args.plan_format == "slot2" else []


def slot_text(a):  # PLAN_EX JSON -> compact lines (same content minus anchor/needs)
    def tg(t):
        return "" if t is None else (f"Slot {t[1:]}" if str(t).startswith("#") else t)
    return "\n".join(f"Slot {x['id']} = {x['relation']}({tg(x['target'])})" for x in a["slots"])


def parse_slot_plan(text):
    out = []
    for line in text.splitlines():
        m = re.match(r"\s*Slot\s*(\d+)\s*[=:]\s*([^()]+?)\s*\((.*)\)\s*$", line)
        if not m and args.plan_format == "slot2":  # 'Slot 1 = location of Zeevang' (no parentheses): description slot
            m = re.match(r"\s*Slot\s*(\d+)\s*[=:]\s*([^()]+?)\s*()$", line)
        if not m:
            continue
        t = m.group(3).strip().strip("\"'")
        refs = [int(x) for x in re.findall(r"(?:Slot\s*|#)(\d+)", t)]
        if refs:  # 'Slot 2, Slot 4' -> one slot over several earlier answers (JSON plans: target '#2', needs [2, 4])
            out.append(dict(id=int(m.group(1)), target=f"#{refs[0]}", relation=m.group(2).strip(), anchor="",
                            needs=list(dict.fromkeys(refs))))
        else:
            out.append(dict(id=int(m.group(1)), target=t or None, relation=m.group(2).strip(), anchor="", needs=[]))
    return _parse_plan(json.dumps(dict(slots=out)))


def plan_of(q):
    slot = args.plan_format in ("slot", "slot2")
    msgs = [dict(role="system", content=(PLAN_SYS_SLOT2 if args.plan_format == "slot2" else PLAN_SYS_SLOT) if slot else PLAN_SYS)]
    for qq, a in PLAN_EX:
        if args.plan_format == "slot2" and "Prague" in qq:  # old example teaches 'oldest bridge in Prague()' (entity hidden in attribute)
            a = json.loads(json.dumps(a))
            a["slots"][0].update(target="Prague", relation="oldest bridge")
        msgs += [dict(role="user", content=qq), dict(role="assistant", content=slot_text(a) if slot else json.dumps(a))]
    if args.plan_format == "slot2":
        for qq, a in PLAN_EX_SLOT2:
            msgs += [dict(role="user", content=qq), dict(role="assistant", content=a)]
    msgs.append(dict(role="user", content=q))
    k = pcache.key("plan_greedy", args.planner, msgs)
    o = pcache.get(k)
    called = o is None
    if called:
        t = time.time()
        r = chat(args.planner, msgs, json_mode=not slot, temperature=0.0, num_predict=400)
        load = r.get("load_duration", 0) / 1e9  # same timing as llm(): Ollama compute time, model swap kept apart
        o = dict(content=r["message"]["content"], sec=r.get("total_duration", 0) / 1e9 - load, load=load,
                 wall=time.time() - t, eval_count=r.get("eval_count"), prompt=r.get("prompt_eval_count", 0))
        pcache.put(k, o)
    COST.append(dict(kind="plan", model=args.planner, gen=o.get("eval_count") or 0, prompt=o.get("prompt", 0), sec=o.get("sec") or 0, load=o.get("load", 0)))
    return (parse_slot_plan(o["content"]) if slot else _parse_plan(o["content"])), called


def ev_text(docs, cap=600):
    return "\n".join(f"[{i + 1}] {d['title']}: {d['text'][:cap]}" for i, d in enumerate(docs)) or "(none)"


def doc_window(text, b, r, cap=600):
    """Long doc -> first sentence + the sentences closest (E5) to 'b r', in document order, within cap chars."""
    if len(text) <= cap:
        return text
    sents = [x for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]
    if len(sents) <= 1:
        return text[:cap]
    v = ret.encode([f"{b} {r}".strip()] + sents)
    score = (v[1:].float() @ v[0].float()).tolist()
    keep, used = {0}, len(sents[0])
    for i in sorted(range(1, len(sents)), key=lambda i: -score[i]):
        if used + len(sents[i]) + 5 <= cap:
            keep.add(i)
            used += len(sents[i]) + 5
    out, prev = [], -1
    for i in sorted(keep):
        out.append(("... " if i != prev + 1 else "") + sents[i])
        prev = i
    return " ".join(out)[:cap + 50]


def ev_text_win(docs, b, r, cap=600):
    return "\n".join(f"[{i + 1}] {d['title']}: {doc_window(d['text'], b, r, cap)}" for i, d in enumerate(docs)) or "(none)"


READ = ("Answer the question using the evidence. Reply with a short answer span only "
        "(a name, date, number or short phrase), no explanation.\n\nEvidence:\n{ev}\n{facts}\nQuestion: {q}\nAnswer:")
READ_FINAL = ("Answer the question using the evidence and the facts. Reply with a short answer span only "
              "(a name, date, number or short phrase), no explanation. If the evidence is incomplete, still give "
              "your best guess; never reply that the information is missing.\n\nEvidence:\n{ev}\n{facts}\nQuestion: {q}\nAnswer:")
CLOSED = ("Answer the question. Reply with a short answer span only (a name, date, number or short phrase), "
          "no explanation.\n\nQuestion: {q}\nAnswer:")


def read(q, docs, facts="", model=None):
    f = ("\nFacts found:\n" + facts + "\n") if facts else ""
    o = llm("read", model or args.reader, (READ_FINAL if model == args.final else READ).format(ev=ev_text(docs[:15]), facts=f, q=q), num_predict=32).strip()
    return o.splitlines()[0].strip() if o else ""


def is_none(v):
    return not norm(v) or norm(v) in ("none", "unknown", "n a", "null")


def value_ok(v, golds):
    v = norm(v)
    return bool(v) and any(norm(g) and (norm(g) in v or v in norm(g)) for g in golds)


# ---------- ours
DIAG = (
    "You supervise a small model that answers a multi-hop question by filling a plan of lookups (slots) "
    "from retrieved documents.\n\nQuestion: {q}\n\nPlan:\n{plan}\n\nFacts found so far:\n{facts}\n\n"
    "Current lookup: the \"{r}\" of \"{b}\". The small model's answer from the documents below: {cur}\n\n"
    "Documents retrieved for this lookup:\n{ev}\n\nChoose ONE action:\n{acts}\nOutput JSON only.")
ACT_TXT = dict(
    fill='- {"action": "fill", "value": ..., "quote": ...}: the documents state the answer of the current lookup; '
         'the quote is copied EXACTLY from them.',
    query='- {"action": "query", "target": ..., "relation": ...}: the answer is not in these documents; give a better '
          'search for the current lookup (e.g. the full name or an alias of the target, or another wording of the relation).',
    replan='- {"action": "replan", "slots": [{"id": 1, "target": ..., "relation": ..., "needs": []}, ...]}: the remaining '
           'plan is wrong; give new slots for what is still needed (target: an entity or found fact copied as text, '
           'or "#k" for the answer of another new slot).')


BIG_READ = ("Question (for context): {q}\n\nFacts found so far:\n{facts}\n\nDocuments:\n{ev}\n\n"
            "Lookup: what is the {r} of {b}?\n"
            "The documents may state the answer indirectly (e.g. \"the sitcom aired on NBC\" gives its network; "
            "\"vice president of X and secretary general of Y\" can show that Y is a member of X). "
            "If several entities share the name, use the one that fits the question and the facts. "
            "Answer NONE only if no document supports an answer.\n"
            "Output JSON {{\"value\": ..., \"quote\": ...}} with the quote copied exactly from the documents "
            "(the sentence that supports the value), or {{\"value\": \"NONE\"}}.")


def big_read(q, info, b, r, docs, win=False):
    """Fix 1+2: the big LLM itself reads the same docs (no 3B verdict shown, indirect answers allowed)."""
    facts = "\n".join(f"- {x['relation']} of {x['b'] or '?'}: {x['value']}" for x in info.values() if x["value"]) or "(none)"
    ev = ev_text_win(docs, b, r, cap=900) if win else ev_text(docs)
    o = llm("bigread", args.fb_model, BIG_READ.format(q=q, facts=facts, ev=ev, r=r, b=b or "(description)"),
            json_mode=True, num_predict=160)
    try:
        d = json.loads(o)
        v, qt = str(d.get("value", "")).strip(), str(d.get("quote", "") or "")
    except Exception:
        return "", False
    evn = norm(" ".join(x["title"] + " " + x["text"] for x in docs))
    return v, bool(norm(qt)) and norm(qt) in evn


ASSIST = ("Question (for context): {q}\n\nDocument title: {title}\nDocument: {win}\n\n"
          "Lookup: what is the {r} of \"{b}\"?\n"
          "1. Is this document about \"{b}\" (the same entity, possibly under a shorter or longer form of the "
          "name)? Answer false only if it is clearly a different entity.\n"
          "2. If yes and the document states the {r} of it, give the value (a short span) and copy the shortest "
          "part of ONE sentence that states it, exactly as written in the document.\n"
          "Output JSON {{\"same\": true or false, \"value\": ... or \"NONE\", \"quote\": ...}}.")
DATE_R = ("date", "year", "when", "time of")
NUM_R = ("number", "population", "count", "age", "height", "length", "area", "amount", "size", "capacity")


def title_match(title, b):
    nt, nb = norm(title), norm(b or "")
    if not nb:
        return 0
    if nt == nb:
        return 2
    return 1 if (len(nb) > 3 and nb in nt) or (len(nt) > 3 and nt in nb) else 0


def assist(q, b, r, docs):
    """Narrow 14B help after a 3B NONE: one title-matched doc, same-entity check, then 3 checks on the answer."""
    cand = sorted([d for d in docs if title_match(d["title"], b)], key=lambda d: -title_match(d["title"], b))
    if not cand:
        return None
    d = cand[0]
    win = doc_window(d["text"], b, r)
    o = llm("assist", args.fb_model, ASSIST.format(q=q, title=d["title"], win=win, r=r, b=b), json_mode=True,
            num_predict=256)
    res = dict(doc=d["id"], title=d["title"], title_eq=title_match(d["title"], b) == 2, same=None, value=None, ok=False, why=None, raw=o[:300])
    try:
        j = json.loads(o)
    except Exception:
        res["why"] = "parse"
        return res
    v, qt = str(j.get("value", "") or "").strip(), str(j.get("quote", "") or "")
    res.update(same=bool(j.get("same")), value=v)
    full = norm(d["title"] + " " + d["text"])
    nr = r.lower()
    if not res["same"]:
        res["why"] = "not_same"
    elif is_none(v):
        res["why"] = "none"
    elif not (norm(qt) and norm(qt) in full):  # check 1: quote copied from the doc
        res["why"] = "quote_not_in_doc"
    elif norm(v) not in norm(qt) and norm(v) not in norm(d["title"]):  # check 2: value inside the quote
        res["why"] = "value_not_in_quote"
    elif any(k in nr for k in DATE_R) and not re.search(r"\d", v):  # check 3: value type fits the relation
        res["why"] = "type"
    elif not any(k in nr for k in DATE_R + NUM_R) and re.fullmatch(r"[\d\s,./-]+", v):
        res["why"] = "type"
    else:
        res["ok"] = True
    return res


VERIFY = ("A small model answers a multi-hop question by filling a plan of lookups from retrieved documents. "
          "It is stuck on one lookup after several searches.\n\nQuestion: {q}\n\nPlan (found values with their evidence):\n"
          "{plan}\n\nStuck lookup #{sid}: the \"{r}\" of \"{b}\". {src}\n\nDocuments retrieved for it:\n{ev}\n\n"
          "Why is it stuck? Check whether the target \"{b}\" and the relation are right for the question. "
          "Output JSON only, one of:\n{opts}")
V_UP = ('- {{"verdict": "upstream", "slot": k}}: the value found for earlier lookup #k (one of {deps}) is wrong '
        '(wrong entity, or its evidence does not say it), so this search used the wrong target.')
V_RE = ('- {"verdict": "replan", "slots": [{"id": 1, "target": ..., "relation": ..., "needs": []}, ...]}: the remaining '
        'plan asks the wrong thing; new slots for what is still needed (target: an entity or a found value copied as '
        'text, or "#k" for the answer of another new slot).')
V_OK = '- {"verdict": "ok"}: target and relation are right; the documents just do not contain the answer.'


def verify(q, slots, vals, quotes, s, b, deps, docs, allow_replan=True, only_replan=False):
    """Fix for 'stuck': the big LLM checks the stuck step's query (b from earlier fills, r from the plan)."""
    plan = "\n".join(f"#{x['id']}: {x['relation']} of {x['target'] or '(description)'}"
                     + (f"  [found: {vals[x['id']]} | evidence: \"{(quotes.get(x['id']) or '')[:200]}\"]" if x["id"] in vals else "")
                     for x in slots)
    src = (f"Its target is the value found for lookup(s) {', '.join('#%d' % d for d in deps)}." if deps
           else "Its target is taken from the question.")
    opts = ([V_UP.format(deps=", ".join(f"#{d}" for d in deps))] if deps and not only_replan else []) + ([V_RE] if allow_replan else []) + [V_OK]
    o = llm("verify", args.fb_model, VERIFY.format(q=q, plan=plan, sid=s["id"], r=s["relation"], b=b or "(description)",
                                                   src=src, ev=ev_text(docs[-6:], cap=500), opts="\n".join(opts)),
            json_mode=True, num_predict=300)
    try:
        d = json.loads(o)
        v = str(d.get("verdict", "ok"))
    except Exception:
        return dict(verdict="ok")
    if v == "upstream":
        try:
            k = int(str(d.get("slot")).lstrip("#"))
        except Exception:
            k = None
        if k not in deps or k not in vals:
            return dict(verdict="ok", raw="upstream_bad_slot")
        return dict(verdict="upstream", slot=k)
    if v == "replan" and allow_replan:
        return dict(verdict="replan", slots=d.get("slots", []))
    return dict(verdict="ok")


def gold_hop_values(rec):
    g = {rec["answer"], *rec.get("aliases", [])}
    for p in pairs[rec["qid"]]:
        if p["b_kind"] == "prev_answer":
            g |= set(p["b"]) if isinstance(p["b"], list) else {p["b"]}
    return {norm(x) for x in g if x and norm(x) not in ("yes", "no")}


def gold_hit(v, g):
    v = norm(v or "")
    return bool(v) and v != "none" and any(v == x or (len(x) > 3 and x in v) or (len(v) > 3 and v in x) for x in g)


def oracle_verdict(rec, b, deps, vals):
    """Oracle localization: wrong earlier value -> upstream; wrong target or plan not covering the gold hops -> replan."""
    g, qn = gold_hop_values(rec), norm(rec["question"])
    for k in deps:
        if k in vals and not gold_hit(vals[k], g):
            return dict(verdict="upstream", slot=k)
    b_ok = (bool(b) and norm(b) in qn) or gold_hit(b, g) or (deps and all(gold_hit(vals[k], g) for k in deps if k in vals))
    if not b_ok or not plan_cov.get(rec["qid"], True):
        return dict(verdict="replan")
    return dict(verdict="ok")


def _as_set(b):
    return {norm(x) for x in (b if isinstance(b, list) else [b]) if x}


def oracle_class(rec, b, deps, vals, filled, slot_docs):
    """Gold diagnosis of one slot after its normal tries (oracle_diag): OK / READ / RETRIEVE / PLAN / UPSTREAM.
    Alignment = P1/K1 rule: the slot target b hits a gold hop's b (that hop's answer not found yet)."""
    hops, prs = rec["hops"], pairs[rec["qid"]]
    hop_ans = [h.get("answer") or (h.get("triple") or [None, None, None])[2] for h in hops]
    g = gold_hop_values(rec)
    found = [v for v in vals.values() if v]
    gd = gold_docs.get(rec["qid"], [])
    ids = {d["id"] for d in slot_docs}
    if b:
        cand = [h for h, p in enumerate(prs) if h < len(hops) and gold_hit(b, _as_set(p["b"]))
                and not any(gold_hit(v, {norm(hop_ans[h] or "")}) for v in found)]
    else:  # description slot: any hop whose answer is still missing
        cand = [h for h in range(len(hops)) if not any(gold_hit(v, {norm(hop_ans[h] or "")}) for v in found)][:1]
    if not cand:
        for k in deps:
            if k in vals and not gold_hit(vals[k], g):
                return "UPSTREAM", dict(slot=k)
        return "PLAN", {}
    h = cand[0]
    ans = {norm(hop_ans[h] or "")} | ({norm(x) for x in [rec["answer"], *rec.get("aliases", [])]}
                                      if norm(hop_ans[h] or "") == norm(rec["answer"]) else set())
    ans.discard("")
    if filled and gold_hit(filled, ans):
        return "OK", dict(hop=h)
    gdoc = gd[h] if h < len(gd) else None
    if gdoc is not None and gdoc not in ids:
        return "RETRIEVE", dict(hop=h)
    return "READ", dict(hop=h)


REWRITE = ("Question (for context): {q}\n\nFacts found so far:\n{facts}\n\nLookup: the {r} of \"{b}\".\n"
           "The searches for it returned these documents, and none of them states it:\n{titles}\n\n"
           "Write up to 2 different searches that could find a document stating it: e.g. another name or a fuller "
           "form of the entity, a related entity whose page would state it, or the relation said differently.\n"
           "Output JSON {{\"queries\": [{{\"target\": ..., \"relation\": ...}}, ...]}}.")


def rewrite_queries(q, info, b, r, docs):
    facts = "\n".join(f"- {x['relation']} of {x['b'] or '?'}: {x['value']}" for x in info.values() if x["value"]) or "(none)"
    titles = "\n".join(f"- {d['title']}" for d in docs) or "(none)"
    o = llm("rewrite", args.fb_model, REWRITE.format(q=q, facts=facts, r=r, b=b or "(description)", titles=titles),
            json_mode=True, num_predict=160)
    try:
        qs = json.loads(o).get("queries", [])
    except Exception:
        return []
    out = []
    for x in qs[:2]:
        if isinstance(x, dict) and (x.get("target") or x.get("relation")):
            out.append((str(x.get("target") or b or ""), str(x.get("relation") or r)))
    return out


def fb_trigger(qid, sid, t, filled):
    if args.feedback == "read":
        return filled is None and (args.read_on == "all" or t == 0)
    if args.feedback == "t1":
        return t == 0 and filled is None
    if args.feedback == "random":
        h = int(hashlib.md5(f"{qid}|{sid}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return t == 0 and h < args.fb_rate
    return False


def diagnose(q, slots, vals, info, s, b, docs, cur):
    plan = "\n".join(f"#{x['id']}: {x['relation']} of {x['target'] or '(description)'}"
                     + (f"  [found: {vals[x['id']]}]" if x["id"] in vals else "") for x in slots)
    facts = "\n".join(f"- {x['relation']} of {x['b'] or '?'}: {x['value']}" for x in info.values() if x["value"]) or "(none)"
    acts = "\n".join(ACT_TXT[a] for a in args.fb_actions.split(",")) + '\n- {"action": "none"}: nothing can be fixed.'
    o = llm("diag", args.fb_model, DIAG.format(q=q, plan=plan, facts=facts, r=s["relation"], b=b or "(description)",
                                               cur=cur if cur else "NONE", ev=ev_text(docs), acts=acts),
            json_mode=True, num_predict=300)
    try:
        d = json.loads(o)
        a = str(d.get("action", "none"))
    except Exception:
        return dict(action="none")
    if a not in args.fb_actions.split(","):
        return dict(action="none")
    d["action"] = a
    return d


def run_ours(rec):
    q = rec["question"]
    slots, called = plan_of(q)
    by_id = {s["id"]: s for s in slots}
    E, seen, vals, info = [], [], {}, {}
    calls, done, fbs, replanned = 0, set(), [], False

    def fetch(b, r, ex, t):
        if t < 2:
            docs = ret.pair_search([(b, r)], exclude=ex, k=3)
        else:
            docs = ret.search([f"{q} {b} {r}".strip()], 3, exclude=[ex])[0]
        docs = [{k: d[k] for k in ("id", "title", "text")} for d in docs]
        for d in docs:
            if d["id"] not in seen:
                E.append(d)
                seen.append(d["id"])
        return docs

    def try_fill(ask, docs, br=None):
        ev = ev_text_win(docs, *br) if (args.ev_window and br) else ev_text(docs)
        o = fill(LOOKUP.format(q=q, ev=ev, ask=ask))
        try:
            d = json.loads(o)
            v, qt = str(d.get("value", "")).strip(), str(d.get("quote", "") or "")
        except Exception:
            v, qt = "", ""
        evn = norm(" ".join(x["title"] + " " + x["text"] for x in docs))
        qok = bool(norm(qt)) and norm(qt) in evn
        lastq[0] = qt
        return v, qok

    def apply_replan(new_raw):
        nonlocal slots, by_id
        new = _parse_plan(json.dumps(dict(slots=new_raw or [])))
        if not new:
            return None
        off = max(x["id"] for x in slots)
        remap = {x["id"]: x["id"] + off for x in new}
        for x in new:
            x["id"] = remap[x["id"]]
            x["needs"] = [remap[n] for n in x["needs"] if n in remap]
            if _is_ref(x["target"]):
                k = int(x["target"].strip().lstrip("#")) if x["target"].strip().lstrip("#").isdigit() else None
                x["target"] = f"#{remap[k]}" if k in remap else None
        slots = [x for x in slots if x["id"] in done] + new
        by_id = {x["id"]: x for x in slots}
        return [dict(id=x["id"], target=x["target"], relation=x["relation"]) for x in new]

    lastq = [""]
    quotes, bad, reopen_docs, n_verify = {}, defaultdict(set), {}, 0
    while True:
        ready = [s for s in slots if s["id"] not in done
                 and all(d in vals for d in (s["needs"] if _is_ref(s["target"]) else []) if d in by_id)
                 and all(d in vals for d in rel_refs(s["relation"]) if d in by_id and d != s["id"])]
        if not ready or calls >= args.step_cap:
            break
        s = ready[0]
        done.add(s["id"])
        deps = [d for d in s["needs"] if d in by_id] if _is_ref(s["target"]) else []
        b = ", ".join(vals[d] for d in deps) if deps else (s["target"] or "")
        if rel_refs(s["relation"]):  # fill earlier answers into the attribute text before lookup
            s["relation"] = RREF.sub(lambda m: str(vals.get(int(m.group(1)), m.group(0))), s["relation"])
        if args.reason_slots and len(deps) >= 2:  # compares / combines earlier answers: no lookup, the final answer step decides
            info[s["id"]] = dict(relation=s["relation"], b=b, value=None, n_none=0, quote_rej=0, docs=[], tries=[],
                                 fb=None, replaced=False, quote=None, reason=True)
            continue
        ask = f"What is the {s['relation']} of {b}?" if b else f"Which entity is: {s['relation']}?"
        slot_docs, n_none, filled, quote_rej, tries, fb, replaced = list(reopen_docs.pop(s["id"], [])), 0, None, 0, [], None, False
        for t in range(args.tries):
            if calls >= args.step_cap:
                break
            calls += 1
            docs = fetch(b, s["relation"], [d["id"] for d in slot_docs], t)
            slot_docs += docs
            v, qok = try_fill(ask, docs, (b, s["relation"]))
            rej_bad = not is_none(v) and norm(v) in bad[s["id"]]
            tries.append(dict(value=v, quote_ok=qok, docs=[x["id"] for x in docs], rejected_bad=rej_bad))
            if not is_none(v) and qok and not rej_bad:
                filled = v
                quotes[s["id"]] = lastq[0]
            else:
                n_none += 1
                quote_rej += not is_none(v)
            if args.feedback == "read" and fb_trigger(rec["qid"], s["id"], t, filled):
                v4, qok4 = big_read(q, info, b, s["relation"], docs)
                ok4 = not is_none(v4) and qok4
                fbs.append(dict(slot=s["id"], action="read", before=None, ok=ok4, try_idx=t, value=v4 if ok4 else None,
                                raw=v4, quote_ok=qok4))
                tries[-1]["big_read"] = dict(value=v4, quote_ok=qok4)
                fb = fb or dict(action="read", before=None, ok=False, n=0)
                fb["n"] += 1
                if ok4:
                    filled, fb["ok"], fb["value"], fb["try_idx"] = v4, True, v4, t
                    break
                continue  # 14B also NONE -> normal retrieval goes on from here (next 3 docs, same slot)
            if args.feedback == "assist" and t == 0 and filled is None and b:
                a = assist(q, b, s["relation"], docs)
                if a is not None:
                    tries[-1]["assist"] = a
                    fb = dict(action="assist", before=None, ok=a["ok"], value=a["value"] if a["ok"] else None,
                              why=a["why"], assisted=a["ok"])
                    fbs.append(dict(slot=s["id"], **fb))
                    if a["ok"]:
                        filled = a["value"]
                        quotes[s["id"]] = "(assist)"
                        break
            if fb is None and fb_trigger(rec["qid"], s["id"], t, filled):
                d = diagnose(q, slots, vals, info, s, b, slot_docs, filled)
                fb = dict(action=d["action"], before=filled, ok=False)
                if d["action"] == "fill":
                    v2, qt2 = str(d.get("value", "")).strip(), str(d.get("quote", "") or "")
                    evn = norm(" ".join(x["title"] + " " + x["text"] for x in slot_docs))
                    if not is_none(v2) and norm(qt2) and norm(qt2) in evn:
                        filled, fb["ok"], fb["value"] = v2, True, v2
                elif d["action"] == "query":
                    b2 = str(d.get("target") or b)
                    r2 = str(d.get("relation") or s["relation"])
                    fb.update(target=b2, relation=r2)
                    ask2 = f"What is the {r2} of {b2}?"
                    for t2 in range(2):  # the new query gets up to 2 tries (top-3, then next 3)
                        if calls >= args.step_cap:
                            break
                        calls += 1
                        docs2 = fetch(b2, r2, [x["id"] for x in slot_docs], t2)
                        slot_docs += docs2
                        v3, qok3 = try_fill(ask2, docs2)
                        tries.append(dict(value=v3, quote_ok=qok3, docs=[x["id"] for x in docs2], fb_query=True))
                        if not is_none(v3) and qok3:
                            filled, fb["ok"], fb["value"] = v3, True, v3
                            break
                elif d["action"] == "replan" and not replanned:
                    new = _parse_plan(json.dumps(dict(slots=d.get("slots", []))))
                    if new:
                        replanned, replaced, fb["ok"] = True, True, True
                        off = max(x["id"] for x in slots)
                        remap = {x["id"]: x["id"] + off for x in new}
                        for x in new:
                            x["id"] = remap[x["id"]]
                            x["needs"] = [remap[n] for n in x["needs"] if n in remap]
                            if _is_ref(x["target"]):
                                k = int(x["target"].strip().lstrip("#")) if x["target"].strip().lstrip("#").isdigit() else None
                                x["target"] = f"#{remap[k]}" if k in remap else None
                        keep = [x for x in slots if x["id"] in done]
                        slots = keep + new
                        by_id = {x["id"]: x for x in slots}
                        fb["new_slots"] = [dict(id=x["id"], target=x["target"], relation=x["relation"]) for x in new]
                fbs.append(dict(slot=s["id"], **fb))
                break  # after feedback no further normal retries for this slot
            if filled is not None:
                break
        od = None
        if args.feedback == "oracle_diag" and n_verify < args.verify_budget and calls < args.step_cap:
            od, oinfo = oracle_class(rec, b, deps, vals, filled, slot_docs)
            use = set(args.oracle_classes.split(","))
            if od == "OK" or od not in use or (od == "PLAN" and replanned):
                od = None
        if od in ("READ", "RETRIEVE"):
            n_verify += 1
            fb = dict(action=od.lower(), before=filled, ok=False, n_verify=n_verify, oracle=od)
            if od == "READ":
                v4, qok4 = big_read(q, info, b, s["relation"], slot_docs[-9:], win=True)
                fb.update(raw=v4, quote_ok=qok4)
                if not is_none(v4) and qok4:
                    filled, fb["ok"], fb["value"] = v4, True, v4
                    quotes[s["id"]] = "(bigread)"
            else:
                qs2 = rewrite_queries(q, info, b, s["relation"], slot_docs)
                fb["queries"] = qs2
                for b2, r2 in qs2:
                    if calls >= args.step_cap:
                        break
                    calls += 1
                    docs2 = fetch(b2, r2, [x["id"] for x in slot_docs], 0)
                    slot_docs += docs2
                    v3, qok3 = try_fill(f"What is the {r2} of {b2}?", docs2, (b2, r2))
                    tries.append(dict(value=v3, quote_ok=qok3, docs=[x["id"] for x in docs2], fb_query=True))
                    if not is_none(v3) and qok3:
                        filled, fb["ok"], fb["value"] = v3, True, v3
                        quotes[s["id"]] = lastq[0]
                        break
            fbs.append(dict(slot=s["id"], **fb))
        if (od in ("UPSTREAM", "PLAN") or (args.feedback in ("verify", "verify_oracle") and filled is None
                                            and n_verify < args.verify_budget and calls < args.step_cap)):
            n_verify += 1
            if od == "UPSTREAM":
                d = dict(verdict="upstream", slot=oinfo["slot"], oracle=od)
            elif od == "PLAN":
                filled = None  # the slot asks the wrong thing: its value is not kept
                d = verify(q, slots, vals, quotes, s, b, deps, slot_docs, only_replan=True)
                d["oracle"] = od
            elif args.feedback == "verify":
                d = verify(q, slots, vals, quotes, s, b, deps, slot_docs, allow_replan=not replanned)
            else:  # oracle verdict from gold; the fixes themselves stay the same (reopen with 3B / 14B writes the new plan)
                d = oracle_verdict(rec, b, deps, vals)
                if d["verdict"] == "replan":
                    d = (verify(q, slots, vals, quotes, s, b, deps, slot_docs, only_replan=True) if not replanned
                         else dict(verdict="ok"))
                    d["oracle"] = "replan"
            fb = dict(action=d["verdict"], before=None, ok=False, n_verify=n_verify, oracle=d.get("oracle"))
            if d["verdict"] == "upstream":
                k = d["slot"]
                fb.update(slot_reopened=k, bad_value=vals[k])
                bad[k].add(norm(vals[k]))
                reopen_docs[k] = [x for x in E if x["id"] in set(info[k]["docs"])]
                # reopen k, every done slot that (transitively) used it, and this slot
                drop, grow = {k, s["id"]}, True
                while grow:
                    grow = False
                    for x in slots:
                        if x["id"] not in drop and any(n in drop for n in x["needs"]):
                            drop.add(x["id"])
                            grow = True
                for i in drop:
                    done.discard(i)
                    vals.pop(i, None)
                    info.pop(i, None)
                fb["ok"] = True
                fbs.append(dict(slot=s["id"], **fb))
                continue  # loop picks slot k again (its deps are still filled), then this slot with the new b
            if d["verdict"] == "replan":
                ns = apply_replan(d.get("slots"))
                if ns:
                    replanned, replaced, fb["ok"], fb["new_slots"] = True, True, True, ns
            fbs.append(dict(slot=s["id"], **fb))
        if filled is not None:
            vals[s["id"]] = filled
        info[s["id"]] = dict(relation=s["relation"], b=b, value=filled, n_none=n_none, quote_rej=quote_rej,
                             docs=[d["id"] for d in slot_docs], tries=tries, fb=fb, replaced=replaced,
                             quote=quotes.get(s["id"]) if filled is not None else None)
    stuck = [i for i, x in info.items() if x["value"] is None and not x["replaced"] and not x.get("reason")]
    if len(done) == len(slots) and not stuck:
        stop = "plan_exhausted"
    elif calls >= args.step_cap and len(done) < len(slots):
        stop = "step_cap"
    else:
        stop = "stuck"
    facts = "\n".join(f"- {x['relation']} of {x['b'] or '?'}: {x['value']}" for x in info.values() if x["value"])
    ans = read(q, E, facts)
    return dict(answer=ans, ctx=(E, facts), calls=calls, docs=seen, n_slots=len(slots), slots=info, order=list(info),
                stop=stop, big_calls=1 + len(fbs), plan_new_call=called, feedback=fbs, replanned=replanned)


def run_naive(rec):
    docs = ret.search([rec["question"]], 5)[0]
    return dict(answer=read(rec["question"], docs), ctx=(docs, ""), calls=1, docs=[d["id"] for d in docs])


def run_iter(rec, rounds):
    q, seen, E, guess = rec["question"], [], [], ""
    for t in range(rounds):
        docs = ret.search([f"{q} {guess}".strip()], 3, exclude=[seen])[0]
        E += docs
        seen += [d["id"] for d in docs]
        guess = read(q, E)
    return dict(answer=guess, ctx=(E, ""), calls=rounds, docs=seen)


def run_closed(rec):
    o = llm("closed", args.reader, CLOSED.format(q=rec["question"]), num_predict=32).strip()
    return dict(answer=o.splitlines()[0].strip() if o else "", ctx=None, calls=0, docs=[])


results = defaultdict(dict)
t0 = time.time()
for n, (grp, rec) in enumerate(sample):
    qid = rec["qid"]
    for cond, fn in (("ours", lambda: run_ours(rec)), ("naive", lambda: run_naive(rec)),
                     ("iter_q", lambda: run_iter(rec, max(1, min(6, results["ours"][qid]["calls"])))),
                     ("closed", lambda: run_closed(rec))):
        COST.clear()
        o = fn()
        o["cost"] = list(COST)
        results[cond][qid] = o
    if (n + 1) % 25 == 0:
        print(f"{n + 1}/{len(sample)} {time.time() - t0:.0f}s", flush=True)
t_run = time.time() - t0
del ret
hf = None  # free the HF filler before the 14B final answers / judge
import gc  # noqa: E402
gc.collect()
import torch  # noqa: E402
torch.cuda.empty_cache()
qtext = {rec["qid"]: rec["question"] for _, rec in sample}
# final answer by the big LLM, batched after the loop (7B and 14B never swapped per question).
# Same retrieval / evidence; only the answer step changes. closed_final = big-LLM closed book.
for cond in list(results):
    fin = {}
    for qid, o in results[cond].items():
        q = qtext[qid]
        COST.clear()
        if o["ctx"] is None:
            a = llm("closed", args.final, CLOSED.format(q=q), num_predict=32).strip()
            a = a.splitlines()[0].strip() if a else ""
        else:
            a = read(q, o["ctx"][0], o["ctx"][1], model=args.final)
        # the final row replaces the 7B answer call (last read / closed call) by the big-LLM call
        base = list(o["cost"])
        last = max([i for i, c in enumerate(base) if c["kind"] in ("read", "closed")], default=None)
        if last is not None:
            base.pop(last)
        fin[qid] = dict(o, answer=a, cost=base + list(COST))
    results[cond + "_final"] = fin
for per in results.values():
    for o in per.values():
        o.pop("ctx", None)
print("final answers done", flush=True)

# ---------- scoring
JUDGE = ("Question: {q}\nGold answer: {g}\nPredicted answer: {p}\n"
         "Does the predicted answer mean the same as the gold answer for this question "
         "(minor wording, abbreviations or extra precision are fine; a different entity, date or number is not)? "
         "Output JSON {{\"correct\": true}} or {{\"correct\": false}}.")
recs = {rec["qid"]: (grp, rec) for grp, rec in sample}
for cond, per in results.items():
    for qid, o in per.items():
        grp, rec = recs[qid]
        golds = [rec["answer"]] + list(rec.get("aliases") or [])
        em, f1 = em_f1(o["answer"], golds)
        if em == 1:
            jc = True
        elif not o["answer"]:
            jc = False
        else:
            j = llm("judge", args.judge, JUDGE.format(q=rec["question"], g=" / ".join(golds), p=o["answer"]),
                    json_mode=True, num_predict=12)
            try:
                jc = bool(json.loads(j).get("correct"))
            except Exception:
                jc = False
        gd = set(gold_docs.get(qid, []))
        o.update(grp=grp, em=em, f1=f1, judge=jc, gold_doc_recall=len(gd & set(o["docs"])) / max(len(gd), 1))
print("scored", flush=True)

closed_ok = {q for q, o in results["closed"].items() if o["judge"]}
closed_ok_final = {q for q, o in results["closed_final"].items() if o["judge"]}
def cok(cond):  # closed-book-correct set matching the answer model of the row
    return closed_ok_final if cond.endswith("_final") else closed_ok

# diagnostics for ours
diag = Counter()
none_hist = Counter()
for qid, o in [(q, o) for c in ("ours", "ours_final") for q, o in results[c].items()]:
    grp, rec = recs[qid]
    golds_hop = [h["answer"] for h in rec["hops"] if h.get("answer")] + [rec["answer"]]
    gd = set(gold_docs.get(qid, []))
    all_gold = gd <= set(o["docs"])
    o["plan_covers"] = plan_cov.get(qid)
    o["premature"] = o["stop"] == "plan_exhausted" and not all_gold
    o["premature_cause"] = (None if not o["premature"] else ("plan_miss" if not o["plan_covers"] else "judge_error"))
    for x in (o["slots"].values() if o is results["ours"][qid] else []):
        none_hist[(x["n_none"], x["value"] is not None)] += 1
    cause = None
    if not o["judge"]:
        if not o["plan_covers"]:
            cause = "plan_miss"
        else:
            for sid in o["order"]:
                x = o["slots"][sid]
                if x["value"] is None or not value_ok(x["value"], golds_hop):
                    cause = "retrieval_fail" if not (set(x["docs"]) & gd) else "fill_fail"
                    break
            else:
                cause = "retrieval_fail" if not all_gold else "answer_fail"
    o["error_cause"] = cause


def agg(xs):
    n = len(xs)
    if not n:
        return None
    return dict(n=n, em=round(sum(x["em"] for x in xs) / n, 4), f1=round(sum(x["f1"] for x in xs) / n, 4),
                judge=round(sum(x["judge"] for x in xs) / n, 4),
                retrieval_calls=round(sum(x["calls"] for x in xs) / n, 2),
                docs=round(sum(len(x["docs"]) for x in xs) / n, 2),
                gold_doc_recall=round(sum(x["gold_doc_recall"] for x in xs) / n, 4),
                llm_calls=round(sum(len(x["cost"]) for x in xs) / n, 2),
                big_calls=round(sum(sum("14b" in c["model"] or "32b" in c["model"] for c in x["cost"]) for x in xs) / n, 2),
                gen_tokens=round(sum(sum(c["gen"] for c in x["cost"]) for x in xs) / n, 1),
                prompt_tokens=round(sum(sum(c["prompt"] for c in x["cost"]) for x in xs) / n, 1),
                sec=round(sum(sum(c["sec"] for c in x["cost"]) for x in xs) / n, 2))


groups = ["all", "musique", "2wiki"] + sorted({g for g, _ in sample})
summary = dict(setting="pooled corpus (gold docs included): optimistic upper bound", planner=args.planner,
               filler=args.filler, reader=args.reader, judge=args.judge, run_seconds=round(t_run),
               final=args.final, n_closed_book_correct=len(closed_ok), n_closed_book_correct_final=len(closed_ok_final), results={}, results_closed_wrong={})
for cond, per in results.items():
    xs = list(per.values())
    summary["results"][cond] = {g: agg([x for x in xs if g == "all" or x["grp"] == g or x["grp"].startswith(g + "_")])
                                for g in groups}
    summary["results_closed_wrong"][cond] = {
        g: agg([x for q, x in per.items() if q not in cok(cond) and (g == "all" or x["grp"] == g or x["grp"].startswith(g + "_"))])
        for g in ("all", "musique", "2wiki")}
def ours_diag(cond):
    ours = list(results[cond].values())
    n = len(ours)
    return dict(
        big_llm_calls_per_q=round(sum(o["big_calls"] + cond.endswith("_final") for o in ours) / n, 3),
        plan_new_calls=sum(o["plan_new_call"] for o in ours),
        stop=dict(Counter(o["stop"] for o in ours)),
        premature=round(sum(o["premature"] for o in ours) / n, 4),
        premature_cause=dict(Counter(o["premature_cause"] for o in ours if o["premature"])),
        premature_judge_acc=round(sum(o["judge"] for o in ours if o["premature"]) / max(1, sum(o["premature"] for o in ours)), 4),
        error_cause=dict(Counter(o["error_cause"] for o in ours if not o["judge"])),
        error_cause_closed_wrong=dict(Counter(o["error_cause"] for q, o in results[cond].items()
                                              if not o["judge"] and q not in cok(cond))),
        slots_per_q=round(sum(o["n_slots"] for o in ours) / n, 2),
        slots_filled_per_q=round(sum(sum(x["value"] is not None for x in o["slots"].values()) for o in ours) / n, 2),
        quote_rejections=sum(x["quote_rej"] for o in ours for x in o["slots"].values()))


summary["ours_diag"] = ours_diag("ours")
summary["ours_diag"]["none_hist"] = {f"none={k[0]}|filled={k[1]}": v for k, v in sorted(none_hist.items())}
summary["ours_final_diag"] = ours_diag("ours_final")
fbl = [f for o in results["ours"].values() for f in o["feedback"]]
n_slots_run = sum(len(o["slots"]) for o in results["ours"].values())
summary["feedback"] = dict(
    mode=args.feedback, actions_allowed=args.fb_actions, rate_arg=args.fb_rate,
    interventions=len(fbl), per_question=round(len(fbl) / len(results["ours"]), 3),
    slot_rate=round(len(fbl) / max(1, n_slots_run), 4),
    action=dict(Counter(f["action"] for f in fbl)),
    success_by_action={a: round(sum(f["ok"] for f in fbl if f["action"] == a) / max(1, sum(f["action"] == a for f in fbl)), 4)
                       for a in set(f["action"] for f in fbl)},
    recovered=sum(f["ok"] for f in fbl),
    on_filled_slot=sum(f["before"] is not None for f in fbl),
    replanned_questions=sum(o["replanned"] for o in results["ours"].values()))
write_json(out / "summary.json", summary)
write_json(out / "per_question.json", results, indent=None)
print(json.dumps(summary, indent=1, ensure_ascii=False))
