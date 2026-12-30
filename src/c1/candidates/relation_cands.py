"""Relation candidates R (runbook §1.10): input = question + history only (no evidence).

Sample the (Round-0) student n times at T=0.8, normalise, dedupe by relation
equivalence (vocab cluster or embedding cosine), keep <= max_r, then add the null option.
"""
import re
from functools import lru_cache

import numpy as np

from c1.io import norm
from c1.llm import Cache, chat

STOP = {"the", "a", "an", "of", "is", "was", "what", "which", "who", "when", "where", "did", "does",
        "do", "its", "his", "her", "their"}
PROMPT = ("Question: {q}\nAlready resolved (target, relation): {h}\n"
          "Which relation still needs to be looked up to answer the question? "
          "Write ONE short English relation phrase (1-5 words, knowledge-base style such as "
          "'place of birth', 'director', 'founded by', 'date of death'). "
          "If nothing is left to look up, write NONE. Output only the phrase.")


def norm_rel(r):
    r = norm(r)
    toks = [t for t in r.split() if t not in STOP]
    return " ".join(toks) if toks else r


class RelEmbed:
    """Sentence embedding for relation-phrase equivalence (MiniLM, CPU)."""

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model, device="cpu")
        self.enc = lru_cache(maxsize=200000)(self._enc)

    def _enc(self, text):
        return self.m.encode([text], normalize_embeddings=True)[0]

    def sim(self, a, b):
        return float(np.dot(self.enc(norm_rel(a)), self.enc(norm_rel(b))))


def same_relation(a, b, emb, vocab=None, theta=0.8):
    na, nb = norm_rel(a), norm_rel(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if vocab is not None and vocab.cluster(na) is not None and vocab.cluster(na) == vocab.cluster(nb):
        return True
    return emb.sim(na, nb) >= theta


def history_text(history):
    seen = []
    for h in history:
        item = f"({h['b']}, {h['r']})"
        if item not in seen:
            seen.append(item)
    return "; ".join(seen) if seen else "(none)"


def relation_candidates(question, history, *, model, cache: Cache, emb, vocab=None,
                        n=8, temperature=0.8, max_r=5, theta=0.8):
    prompt = PROMPT.format(q=question, h=history_text(history))
    samples = []
    for seed in range(n):
        k = cache.key("relcand", model, prompt, seed, temperature)
        out = cache.get(k)
        if out is None:
            out = chat(model, [dict(role="user", content=prompt)], temperature=temperature,
                       num_predict=16, seed=seed)["message"]["content"]
            cache.put(k, out)
        line = out.strip().splitlines()[0] if out.strip() else ""
        line = re.sub(r"^[\-\*\d\.\)\s\"']+|[\"'\.\s]+$", "", line)
        samples.append(line)
    counts = {}
    for s in samples:
        if not s or norm(s) in ("none", "nothing", "n a"):
            continue
        for rep in counts:  # merge equivalent phrases
            if same_relation(s, rep, emb, vocab, theta):
                counts[rep] += 1
                break
        else:
            counts[s] = 1
    ranked = sorted(counts, key=lambda r: -counts[r])[:max_r]
    if vocab is not None:  # canonicalise to the vocab label when one is close enough
        ranked = [vocab.canonical(r) or r for r in ranked]
        ranked = list(dict.fromkeys(ranked))
    return ranked + [None], samples  # None = "nothing left to find"
