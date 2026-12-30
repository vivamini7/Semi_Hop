"""One question's multi-hop run (runbook §1.14, 'rollout 한 질문의 흐름').

Retrieval fixed (pair_search, exclude seen), stop when p(null) > 0.5, at most max_hops.
`call_policy(u, state) -> bool` decides when to ask the teacher; `teacher` is optional
(None = student only, used by E0 and the no-call condition).
"""
import re
import string
from collections import Counter

from c1.candidates.relation_cands import relation_candidates
from c1.candidates.target_cands import target_candidates
from c1.llm import chat

READER_PROMPT = ("Answer the question using the evidence. Reply with a short answer span only "
                 "(a name, date, number or short phrase), no explanation.\n\nEvidence:\n{ev}\n\n"
                 "Question: {q}\nAnswer:")


def run_question(q, *, scorer, retriever, cand_cfg, reader_model, max_hops=4, K=2, k=3,
                 teacher=None, call_policy=None, mask=None, log_states=True):
    H, E, seen, trace = [], [], [], []
    stop_reason = "max_hops"
    for t in range(1, max_hops + 1):
        R, _ = relation_candidates(q["question"], H, **cand_cfg)
        B = target_candidates(q["question"], E, H)
        d = scorer.pair_distribution(q["question"], H, E, R, B)
        if d["p_null"] > 0.5:
            stop_reason = "null"
            trace.append(dict(t=t, R=R, B=[b["text"] for b in B], p_null=d["p_null"], stop=True))
            break
        top = d["pairs"][:K]
        u = 1 - (top[0][2] if top else 0.0)
        source = "student"
        dt = None
        if teacher is not None and call_policy is not None and call_policy(u, t):
            dt = teacher.pair_distribution(q["question"], H, E, R, B)
            top, source = dt["pairs"][:K], "teacher"
        pairs = [(b, r) for b, r, _ in top]
        probs = [p for _, _, p in top]
        docs = retriever.pair_search(pairs, probs, exclude=seen, k=k, mask=mask)
        if log_states:
            trace.append(dict(t=t, R=R, B=[b["text"] for b in B], p_null=d["p_null"], u=u,
                              student_top=d["pairs"][:5], teacher_top=dt["pairs"][:5] if dt else None,
                              source=source, pairs=pairs, retrieved=[x["id"] for x in docs],
                              history=[dict(h) for h in H], evidence_ids=list(seen)))
        for b, r in pairs:
            H.append(dict(b=b, r=r, retrieved=[x["id"] for x in docs]))
        E += [{kk: x[kk] for kk in ("id", "title", "text")} for x in docs]
        seen += [x["id"] for x in docs]
    ev = "\n".join(f"[{i + 1}] {x['title']}: {x['text'][:800]}" for i, x in enumerate(E)) or "(none)"
    raw = chat(reader_model, [dict(role="user", content=READER_PROMPT.format(ev=ev, q=q["question"]))],
               num_predict=32)["message"]["content"].strip()
    ans = raw.splitlines()[0] if raw else ""
    return dict(qid=q["qid"], answer=ans, n_hops=len([x for x in trace if not x.get("stop")]),
                stop_reason=stop_reason, retrieved=seen, trace=trace)


# --- SQuAD-style EM / F1
def _norm_ans(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_f1(pred, golds):
    best_em, best_f1 = 0.0, 0.0
    for g in golds:
        p, gg = _norm_ans(pred).split(), _norm_ans(g).split()
        em = float(p == gg)
        common = Counter(p) & Counter(gg)
        ns = sum(common.values())
        f1 = 0.0 if ns == 0 else 2 * (ns / len(p)) * (ns / len(gg)) / (ns / len(p) + ns / len(gg))
        best_em, best_f1 = max(best_em, em), max(best_f1, f1)
    return best_em, best_f1
