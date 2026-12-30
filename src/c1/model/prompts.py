"""Student / teacher prompts with single-token option IDs (runbook §1.11).

The answer is read from the NEXT-token distribution restricted to the option letters,
right after the chat template's assistant prefix (no leading space -> 'A' not ' A';
checked in tests/test_tokenizer_ids.py).
"""
import random

LETTERS = list("ABCDEFGHIJKL")
INSUFFICIENT = "[INSUFFICIENT] the current evidence is not enough to decide"
NONE_OPT = "<none: nothing left to find>"


def _history(history):
    items = []
    for h in history:
        s = f"({h['b']}, {h['r']})"
        if s not in items:
            items.append(s)
    return " ".join(items) if items else "(nothing yet)"


def _evidence(evidence, max_chars=600):
    return "\n".join(f"[{i + 1}] {d['title']}: {d['text'][:max_chars]}" for i, d in enumerate(evidence)) \
        or "(no evidence yet)"


def relation_prompt(question, history, R, teacher=False):
    """R: list of relation strings, None = nothing left. Returns (text, option list)."""
    opts = [NONE_OPT if r is None else r for r in R]
    if teacher:
        opts = opts + [INSUFFICIENT]
    body = (f"Question: {question}\nResolved so far (target, relation): {_history(history)}\n"
            "Which relation still needs to be found to answer the question? Options:\n"
            + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
            + "\nAnswer with the option letter only.")
    return body, opts


def target_prompt(question, history, evidence, r, B, teacher=False):
    """B: list of {text, src:{doc,start,end}}. Returns (text, option list)."""
    ev_index = {d["id"]: i + 1 for i, d in enumerate(evidence)}

    def desc(c):
        doc = c["src"]["doc"]
        if doc in ev_index:
            d = evidence[ev_index[doc] - 1]
            s, e = c["src"]["start"], c["src"]["end"]
            ctx = d["text"][max(0, s - 40):e + 40].replace("\n", " ")
            return f'{c["text"]} (evidence [{ev_index[doc]}], "...{ctx}...")'
        return f'{c["text"]} ({doc})'

    opts = [desc(c) for c in B]
    if teacher:
        opts = opts + [INSUFFICIENT]
    body = (f"Question: {question}\nResolved so far (target, relation): {_history(history)}\n"
            f"Relation to find next: {r}\nEvidence:\n{_evidence(evidence)}\n"
            "Which entity should this relation be applied to? Options:\n"
            + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
            + "\nAnswer with the option letter only.")
    return body, opts


def shuffled(items, seed):
    """Random option order (training) -> (shuffled items, permutation)."""
    perm = list(range(len(items)))
    random.Random(seed).shuffle(perm)
    return [items[i] for i in perm], perm


def chat_text(tokenizer, body):
    return tokenizer.apply_chat_template([dict(role="user", content=body)], tokenize=False,
                                         add_generation_prompt=True)
