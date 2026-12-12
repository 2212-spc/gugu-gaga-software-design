"""Idempotent LoRA merge script (preserves exact base tokenizer & non-thinking template)."""
import json, os, shutil, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base, adapter, out = sys.argv[1:4]
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, adapter)
model = model.merge_and_unload()
model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")

# Preserve exact base tokenizer files (avoids transformers version drift / regex warnings)
for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"):
    src = os.path.join(base, fn)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(out, fn))

old = "{%- if enable_thinking is defined and enable_thinking is false %}"
new = "{%- if enable_thinking is not defined or enable_thinking is false %}"
tc_path = os.path.join(out, "tokenizer_config.json")
if os.path.exists(tc_path):
    tc = json.load(open(tc_path, encoding="utf-8"))
    if old in tc.get("chat_template", ""):
        tc["chat_template"] = tc["chat_template"].replace(old, new)
        json.dump(tc, open(tc_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

jinja_path = os.path.join(out, "chat_template.jinja")
if os.path.exists(jinja_path):
    s = open(jinja_path, encoding="utf-8").read()
    if old in s:
        open(jinja_path, "w", encoding="utf-8").write(s.replace(old, new))

gc = {"bos_token_id": 151643, "eos_token_id": [151645, 151643], "pad_token_id": 151643, "do_sample": False}
json.dump(gc, open(os.path.join(out, "generation_config.json"), "w", encoding="utf-8"), indent=2)

t2 = AutoTokenizer.from_pretrained(out)
s = t2.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
assert s.endswith("<think>\n\n</think>\n\n"), f"Bad template end: {s[-80:]}"
print("merged_ok ->", out)
