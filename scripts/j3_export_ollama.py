"""J3: merge the trained filler LoRA into Qwen2.5-3B-Instruct (fp16, CPU) and import it into Ollama.

The adapter was trained on the 4-bit nf4 base (QLoRA); merging into the fp16 base and quantizing to Q4_K_M
changes the numerics slightly, so the Ollama filler is re-evaluated end to end (accuracy and latency).
"""
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "D:/c1_models/filler3b_merged")
NAME = sys.argv[2] if len(sys.argv) > 2 else "c1-filler-3b"
OUT.mkdir(parents=True, exist_ok=True)

from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

base = "Qwen/Qwen2.5-3B-Instruct"
tok = AutoTokenizer.from_pretrained(base)
m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, device_map="cpu")
m = PeftModel.from_pretrained(m, str(ROOT / "runs/j2_filler_3b/adapter")).merge_and_unload()
m.save_pretrained(OUT, safe_serialization=True)
tok.save_pretrained(OUT)
print("merged ->", OUT, flush=True)

# same chat template / system prompt as qwen2.5:3b-instruct (= the HF chat template the filler was trained with)
mf = subprocess.run(["ollama", "show", "--modelfile", "qwen2.5:3b-instruct"], capture_output=True, text=True,
                    encoding="utf8").stdout
keep, skip = [], False
for line in mf.splitlines():
    if line.startswith("FROM ") or line.startswith("#"):
        continue
    if line.startswith("LICENSE"):
        skip = True
    if not skip:
        keep.append(line)
    if skip and line.rstrip().endswith('"""') and not line.startswith("LICENSE"):
        skip = False
keep += ['PARAMETER stop "<|im_end|>"', 'PARAMETER stop "<|endoftext|>"']
(OUT / "Modelfile").write_text(f"FROM {OUT.as_posix()}\n" + "\n".join(keep) + "\n", encoding="utf8")
r = subprocess.run(["ollama", "create", NAME, "-q", "q4_K_M", "-f", str(OUT / "Modelfile")], capture_output=True,
                   text=True, encoding="utf8")
print(r.stdout[-2000:], r.stderr[-2000:])
