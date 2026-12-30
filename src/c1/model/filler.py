"""Small slot filler (LOOKUP prompt -> JSON {"value", "quote"} | {"value": "NONE"}) on HF Qwen2.5-3B-Instruct.

4-bit nf4 + optional LoRA adapter, greedy decoding, chat template with the LOOKUP prompt as the user turn.
Also returns p(NONE) at the value position, for the later uncertainty actions (C3).
"""
import torch

BASE = "Qwen/Qwen2.5-3B-Instruct"


def load(base=BASE, adapter=None, train=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(base)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=q, torch_dtype=torch.float16,
                                                 device_map="cuda")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    if not train:
        model.eval()
    return tok, model


def chat_ids(tok, prompt, target=None):
    msgs = [dict(role="user", content=prompt)]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pi = tok(p, add_special_tokens=False)["input_ids"]
    if target is None:
        return pi
    ti = tok(target + tok.eos_token, add_special_tokens=False)["input_ids"]  # eos = <|im_end|>
    return pi, ti


class HFFiller:
    def __init__(self, adapter=None, base=BASE):
        self.tok, self.model = load(base, adapter)
        self.name = f"hf:{base}" + (f"+{adapter}" if adapter else "")

    @torch.inference_mode()
    def __call__(self, prompt, max_new_tokens=120):
        ids = torch.tensor([chat_ids(self.tok, prompt)], device="cuda")
        out = self.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
