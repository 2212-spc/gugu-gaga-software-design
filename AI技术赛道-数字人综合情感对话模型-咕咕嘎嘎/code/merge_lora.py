"""Merge a LoRA adapter into the base model and write a deployable directory.

usage: python merge_lora.py BASE ADAPTER OUT
- bf16 safetensors shards
- chat template patched so that *non-thinking* is the default (official run_inference.py
  does not pass enable_thinking; Qwen3's default would otherwise open a <think> block)
- generation_config made greedy-neutral
"""
import json, os, shutil, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base, adapter, out = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, adapter)
model = model.merge_and_unload()
model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
tok.save_pretrained(out)
# patch chat template default -> non-thinking
tc_path = os.path.join(out, "tokenizer_config.json")
tc = json.load(open(tc_path))
old = "{%- if enable_thinking is defined and enable_thinking is false %}"
new = "{%- if enable_thinking is not defined or enable_thinking is false %}"
assert old in tc["chat_template"], "unexpected chat template"
tc["chat_template"] = tc["chat_template"].replace(old, new)
json.dump(tc, open(tc_path, "w"), ensure_ascii=False, indent=2)
for fn in ("chat_template.jinja",):
    p = os.path.join(out, fn)
    if os.path.exists(p):
        s = open(p).read(); open(p, "w").write(s.replace(old, new))
gc = {"bos_token_id": 151643, "eos_token_id": [151645, 151643], "pad_token_id": 151643, "do_sample": False}
json.dump(gc, open(os.path.join(out, "generation_config.json"), "w"), indent=2)
# sanity: template renders the non-thinking prefix without kwargs
t2 = AutoTokenizer.from_pretrained(out)
s = t2.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
assert s.endswith("<think>\n\n</think>\n\n"), s[-80:]
print("merged ->", out)
