"""ID-token logit scorer (runbook §1.11): p over options = softmax(logits[last, letter_ids] / T).

Pair distribution: p(r) from the relation prompt; for the top-3 non-null r,
p(b | r) from the target prompt; p(b, r) = p(r) p(b | r); p(null) = p(r = null).
Student = HF Qwen2.5-3B-Instruct (4-bit nf4 on 8GB GPU, optional LoRA adapter).
"""
import torch

from c1.model import prompts as P


def letter_ids(tokenizer):
    ids = []
    for L in P.LETTERS:
        t = tokenizer.encode(L, add_special_tokens=False)
        assert len(t) == 1, (L, t)
        ids.append(t[0])
    return ids


class HFScorer:
    def __init__(self, base, adapter=None, load_4bit=True, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.tok = AutoTokenizer.from_pretrained(base)
        self.tok.padding_side = "left"
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16) if load_4bit else None
        self.model = AutoModelForCausalLM.from_pretrained(base, quantization_config=q,
                                                          torch_dtype=torch.float16, device_map=device)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.ids = letter_ids(self.tok)
        self.T = 1.0

    @torch.inference_mode()
    def option_logits(self, bodies, n_opts, batch=4, max_len=2048):
        """Raw logits over the first n option letters for each prompt body."""
        out = []
        for s in range(0, len(bodies), batch):
            texts = [P.chat_text(self.tok, b) for b in bodies[s:s + batch]]
            x = self.tok(texts, return_tensors="pt", padding=True, truncation=True,
                         max_length=max_len).to(self.model.device)
            logits = self.model(**x).logits[:, -1, :].float()
            for row, n in zip(logits, n_opts[s:s + batch]):
                out.append(row[self.ids[:n]].cpu())
        return out

    def dist(self, logits):
        return torch.softmax(logits / self.T, -1).tolist()

    def pair_distribution(self, question, history, evidence, R, B, top_r=3):
        """Returns dict: pairs [(b_text, r, p)], p_null, p_r, p_b_given_r, raw logits."""
        body, opts = P.relation_prompt(question, history, R)
        lr = self.option_logits([body], [len(opts)])[0]
        pr = self.dist(lr)
        order = [i for i in sorted(range(len(R)), key=lambda i: -pr[i]) if R[i] is not None][:top_r]
        bodies = [P.target_prompt(question, history, evidence, R[i], B)[0] for i in order]
        lbs = self.option_logits(bodies, [len(B)] * len(bodies)) if B else []
        pairs, pbr = [], {}
        for i, lb in zip(order, lbs):
            pb = self.dist(lb)
            pbr[R[i]] = pb
            pairs += [(B[j]["text"], R[i], pr[i] * pb[j]) for j in range(len(B))]
        p_null = sum(pr[i] for i, r in enumerate(R) if r is None)
        pairs.sort(key=lambda x: -x[2])
        return dict(pairs=pairs, p_null=p_null, p_r=pr, p_b_given_r=pbr,
                    logits_r=lr.tolist(), logits_b={R[i]: lb.tolist() for i, lb in zip(order, lbs)})
