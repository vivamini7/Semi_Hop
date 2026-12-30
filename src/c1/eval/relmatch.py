"""Gold-relation matching shared by E2 / E2b: exact -> same vocab cluster -> LLM judge (fixed model)."""
import json

from c1.candidates.relation_cands import norm_rel
from c1.llm import chat

JUDGE = ("Question: {q}\nTarget entity: {b}\nGold relation (what must be looked up about the target): "
         "\"{g}\"\nCandidate relations:\n{c}\n"
         "Which candidates ask for the SAME information about the target as the gold relation "
         "(same meaning and direction; paraphrases count, broader/narrower or different facts do not)? "
         "Answer JSON {{\"same\": [candidate numbers]}}.")


class RelMatcher:
    def __init__(self, vocab, cache, judge_model="qwen2.5:7b-instruct"):
        self.vocab, self.cache, self.model = vocab, cache, judge_model

    def judge(self, q, b, gold_r, cands):
        if not cands:
            return []
        c = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(cands))
        prompt = JUDGE.format(q=q, b=b, g=gold_r, c=c)
        k = self.cache.key("judge", self.model, prompt)
        o = self.cache.get(k)
        if o is None:
            o = chat(self.model, [dict(role="user", content=prompt)], json_mode=True,
                     num_predict=40)["message"]["content"]
            self.cache.put(k, o)
        try:
            return [cands[i - 1] for i in json.loads(o).get("same", [])
                    if isinstance(i, int) and 0 < i <= len(cands)]
        except Exception:
            return []

    def match(self, q, b, gold_r, cands):
        cands = [c for c in dict.fromkeys(cands) if c]
        gn = norm_rel(gold_r)
        cg = self.vocab.cluster(gold_r)
        for r in cands:
            if norm_rel(r) == gn:
                return r, "exact"
            if cg is not None and cg == self.vocab.cluster(r):
                return r, "cluster"
        same = self.judge(q, b, gold_r, cands)
        return (same[0], "llm") if same else (None, "none")
