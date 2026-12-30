"""'Plan then track' missing-requirement candidates (E2b).

plan(q):    sample n slot plans from the question only (no evidence); each slot =
            {target: question span | "#k" (answer of slot k) | null (description slot),
             relation, anchor (question span), needs: [slot ids]}.
merge:      align slots across the n plans (same relation & compatible target) ->
            merged slots with existence probability p = (#plans containing it) / n.
track(t):   one call: which merged slots are resolved by the evidence, each with a
            value AND a verbatim evidence quote; a resolution only counts if the quote
            is found in the evidence text (otherwise the slot stays unresolved).
missing:    merged slots not resolved; executable = missing slots whose needs are resolved.
sigma_t:    P(missing = empty) = prod over unresolved slots of (1 - p_slot).
"""
import json

from c1.candidates.relation_cands import same_relation
from c1.candidates.target_cands import same_target
from c1.io import norm
from c1.llm import chat

PLAN_SYS = (
    "Break the question into the facts (slots) that must be looked up, in order. Each slot is "
    "one lookup: a TARGET and a RELATION (what is asked about the target). Rules:\n"
    "- target: an entity copied exactly from the question, or \"#k\" meaning the answer of slot k, "
    "or null if the slot is a description to search for (no named entity).\n"
    "- relation: short knowledge-base phrase (1-5 words), e.g. 'director', 'date of birth', "
    "'country of citizenship', 'place of death'. Make implicit facts explicit "
    "(a comparison needs the same fact for each compared item).\n"
    "- anchor: the words of the question this slot comes from.\n"
    "- needs: ids of slots whose answers this slot needs.\n"
    "Output JSON {\"slots\": [{\"id\": 1, \"target\": ..., \"relation\": ..., \"anchor\": ..., \"needs\": []}, ...]}")
PLAN_EX = [
    ("What nationality was the director of the film Blind Shaft?",
     {"slots": [{"id": 1, "target": "Blind Shaft", "relation": "director", "anchor": "director of the film Blind Shaft", "needs": []},
                {"id": 2, "target": "#1", "relation": "country of citizenship", "anchor": "What nationality", "needs": [1]}]}),
    ("Who died first, Ann Smith or Tom Lee?",
     {"slots": [{"id": 1, "target": "Ann Smith", "relation": "date of death", "anchor": "died first", "needs": []},
                {"id": 2, "target": "Tom Lee", "relation": "date of death", "anchor": "died first", "needs": []}]}),
    ("When was the river that flows past the oldest bridge in Prague first mentioned?",
     {"slots": [{"id": 1, "target": None, "relation": "oldest bridge in Prague", "anchor": "the oldest bridge in Prague", "needs": []},
                {"id": 2, "target": "#1", "relation": "crosses", "anchor": "the river that flows past", "needs": [1]},
                {"id": 3, "target": "#2", "relation": "first mentioned", "anchor": "When was ... first mentioned", "needs": [2]}]}),
]
RESOLVE = (
    "Question: {q}\nPlanned lookups (slots):\n{slots}\n\nEvidence:\n{ev}\n\n"
    "Which slots are already answered by the evidence? For each answered slot give its value and "
    "a short quote copied EXACTLY from the evidence that states it. Only include slots whose answer "
    "is explicitly in the evidence. Output JSON {{\"resolved\": [{{\"id\": ..., \"value\": ..., \"quote\": ...}}]}}")


def _parse_plan(text):
    try:
        slots = json.loads(text).get("slots", [])
    except Exception:
        return []
    out = []
    for i, s in enumerate(slots):
        if not isinstance(s, dict) or not s.get("relation"):
            continue
        t = s.get("target")
        needs = [int(str(x).lstrip("#")) for x in s.get("needs", []) if str(x).lstrip("#").isdigit()] if isinstance(s.get("needs"), list) else []
        if t is not None and str(t).strip().lstrip("#").isdigit() and str(t).strip().startswith("#"):
            needs = list(dict.fromkeys([int(str(t).strip().lstrip("#"))] + needs))  # '#k' target implies a need
        out.append(dict(id=int(s.get("id", i + 1)) if str(s.get("id", "")).isdigit() else i + 1,
                        target=None if t in (None, "", "null") else str(t), relation=str(s["relation"]),
                        anchor=str(s.get("anchor", "")), needs=needs))
    return out


def sample_plans(question, *, model, cache, n=4, temperature=0.7):
    msgs = [dict(role="system", content=PLAN_SYS)]
    for q, a in PLAN_EX:
        msgs += [dict(role="user", content=q), dict(role="assistant", content=json.dumps(a))]
    msgs.append(dict(role="user", content=question))
    plans = []
    for seed in range(n):
        k = cache.key("plan", model, msgs, seed, temperature)
        o = cache.get(k)
        if o is None:
            o = chat(model, msgs, json_mode=True, temperature=temperature, num_predict=400, seed=seed)["message"]["content"]
            cache.put(k, o)
        plans.append(_parse_plan(o))
    return plans


def _is_ref(t):
    return t is not None and t.strip().startswith("#")


def slot_deps(m):
    """Dependencies that gate execution: only a '#k' target needs earlier values; a literal or
    description target is executable at once (the LLM 'needs' field over-constrains; E2c:
    executable-candidate recall 0.805 -> 0.84)."""
    return m["needs"] if _is_ref(m["target"]) else []


def merge_plans(plans, emb, vocab):
    """Greedy alignment -> merged slots with probability and merged dependency ids."""
    merged = []  # {relation, target, anchor, count, needs:set(merged idx)}
    n = max(len(plans), 1)
    for pj, plan in enumerate(plans):
        local = {}  # plan slot id -> merged idx
        used = set()
        for s in plan:
            hit = None
            for j, m in enumerate(merged):
                if j in used:
                    continue
                tgt_ok = (_is_ref(s["target"]) and _is_ref(m["target"])) or \
                         (s["target"] is None and m["target"] is None) or \
                         (s["target"] and m["target"] and not _is_ref(s["target"]) and not _is_ref(m["target"])
                          and same_target(s["target"], m["target"]))
                if tgt_ok and same_relation(s["relation"], m["relation"], emb, vocab):
                    hit = j
                    break
            if hit is None:
                merged.append(dict(relation=s["relation"], target=s["target"], anchor=s["anchor"],
                                   count=0, needs_raw=[], plans=[]))
                hit = len(merged) - 1
            merged[hit]["count"] += 1
            merged[hit]["plans"].append(pj)
            used.add(hit)
            local[s["id"]] = hit
            merged[hit]["needs_raw"].append([local.get(x) for x in s["needs"]])
    for m in merged:
        m["p"] = m["count"] / n
        # a dependency is kept if most occurrences of this slot carried it
        votes = {}
        for needs in m["needs_raw"]:
            for x in set(needs):
                if x is not None:
                    votes[x] = votes.get(x, 0) + 1
        m["needs"] = sorted(x for x, v in votes.items() if v * 2 >= len(m["needs_raw"]))
        del m["needs_raw"]
    return merged


def resolve(question, merged, evidence, *, model, cache):
    if not evidence or not merged:
        return {}, 0
    slots = "\n".join(f"{i + 1}. target={m['target'] or '(description)'}; relation={m['relation']}"
                      for i, m in enumerate(merged))
    ev = "\n".join(f"[{i + 1}] {d['title']}: {d['text'][:600]}" for i, d in enumerate(evidence))
    prompt = RESOLVE.format(q=question, slots=slots, ev=ev)
    k = cache.key("resolve", model, prompt)
    o = cache.get(k)
    if o is None:
        o = chat(model, [dict(role="user", content=prompt)], json_mode=True, num_predict=300)["message"]["content"]
        cache.put(k, o)
    try:
        items = json.loads(o).get("resolved", [])
    except Exception:
        items = []
    evn = norm(" ".join(d["title"] + " " + d["text"] for d in evidence))
    out, rejected = {}, 0
    for it in items if isinstance(items, list) else []:
        try:
            i = int(it.get("id")) - 1
        except Exception:
            continue
        if not (0 <= i < len(merged)):
            continue
        quote = norm(it.get("quote", ""))
        if quote and quote in evn and norm(it.get("value", "")):
            out[i] = dict(value=it.get("value"), quote=it.get("quote"))
        else:
            rejected += 1
    return out, rejected


LOOKUP = (
    "Question (for context): {q}\n\nEvidence:\n{ev}\n\n"
    "{ask}\nUse ONLY the evidence. If the evidence does not state it, answer NONE. Otherwise give the "
    "value and a short quote copied EXACTLY from the evidence that states it.\n"
    "Output JSON {{\"value\": ..., \"quote\": ...}} or {{\"value\": \"NONE\"}}.")


def resolve_iterative(question, merged, evidence, *, model, cache, max_rounds=6):
    """Resolve slots one at a time along the dependency chain.

    A slot is asked only when all its needs are resolved; a '#k' target is replaced by the
    value of its (first) need. Resolution counts only with a non-empty value and a quote
    found verbatim (normalised) in the evidence."""
    if not evidence or not merged:
        return {}, 0, 0
    ev = "\n".join(f"[{i + 1}] {d['title']}: {d['text'][:600]}" for i, d in enumerate(evidence))
    evn = norm(" ".join(d["title"] + " " + d["text"] for d in evidence))
    resolved, rejected, calls, tried = {}, 0, 0, set()
    for _ in range(max_rounds):
        progress = False
        for i, m in enumerate(merged):
            if i in resolved or i in tried or not all(d in resolved for d in slot_deps(m)):
                continue
            tried.add(i)
            if m["target"] is None:
                ask = f"Which entity is: {m['relation']}?"
            else:
                tgt = m["target"]
                if _is_ref(tgt):
                    tgt = ", ".join(resolved[d]["value"] for d in m["needs"]) or tgt
                ask = f"What is the {m['relation']} of {tgt}?"
            prompt = LOOKUP.format(q=question, ev=ev, ask=ask)
            k = cache.key("lookup", model, prompt)
            o = cache.get(k)
            if o is None:
                o = chat(model, [dict(role="user", content=prompt)], json_mode=True, num_predict=120)["message"]["content"]
                cache.put(k, o)
                calls += 1
            try:
                d = json.loads(o)
                val, quote = str(d.get("value", "")).strip(), norm(d.get("quote", ""))
            except Exception:
                continue
            if not norm(val) or norm(val) in ("none", "unknown", "n a"):
                continue
            if quote and quote in evn:
                resolved[i] = dict(value=val, quote=d.get("quote"))
                progress = True
            else:
                rejected += 1
        if not progress:
            break
    return resolved, rejected, calls


def missing_state(merged, resolved, n_plans):
    """sigma_t = share of (non-empty) sampled plans whose slots are ALL resolved.
    (A product over merged slots, prod(1-p), was tried first: paraphrase variants of one slot
    that fail to merge each keep a low-p factor and drag sigma down -> almost never stops.)"""
    missing = [i for i in range(len(merged)) if i not in resolved]
    executable = [i for i in missing if all(d in resolved for d in slot_deps(merged[i]))]
    plans = [[i for i, m in enumerate(merged) if pj in m["plans"]] for pj in range(n_plans)]
    plans = [pl for pl in plans if pl]
    sigma = sum(all(i in resolved for i in pl) for pl in plans) / len(plans) if plans else 0.0
    return missing, executable, sigma
