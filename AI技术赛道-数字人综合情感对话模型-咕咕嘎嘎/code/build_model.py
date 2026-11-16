"""Build the deployable model: base Qwen3-8B + uniform average of one or more LoRA deltas.

usage: python build_model.py BASE_DIR OUT_DIR ADAPTER_DIR [ADAPTER_DIR ...]

W = W_base + (1/K) * sum_k (alpha_k / r_k) * B_k @ A_k      (exactly the "model soup" of the merged models)
Also: patches the chat template so that non-thinking is the default (the official run_inference.py does
not pass enable_thinking), and writes a neutral greedy generation_config.json.
Only needs torch + safetensors (no peft/transformers).  Runs on CPU in ~5 minutes, peak RAM ~40 GB.
"""
import json, os, shutil, sys, glob
import torch
from safetensors.torch import load_file, save_file

base, out, adapters = sys.argv[1], sys.argv[2], sys.argv[3:]
assert adapters, "need at least one adapter"
os.makedirs(out, exist_ok=True)

deltas_src = []
for ad in adapters:
    cfg = json.load(open(os.path.join(ad, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(os.path.join(ad, "adapter_model.safetensors"))
    deltas_src.append((scale, sd))
    if len(deltas_src) > 1:
        assert set(sd) == set(deltas_src[0][1]), f"adapter {ad} has different LoRA modules than {adapters[0]}"
    print(f"adapter {ad}: r={cfg['r']} alpha={cfg['lora_alpha']} tensors={len(sd)}", flush=True)


def delta_for(base_key):
    # base key: model.layers.N.self_attn.q_proj.weight  ->  base_model.model.model.layers.N.self_attn.q_proj.lora_A.weight
    stem = base_key[: -len(".weight")]
    acc = None
    for scale, sd in deltas_src:
        ka = f"base_model.model.{stem}.lora_A.weight"; kb = f"base_model.model.{stem}.lora_B.weight"
        if ka not in sd:
            return None
        d = (sd[kb].float() @ sd[ka].float()) * scale
        acc = d if acc is None else acc + d
    return acc / len(deltas_src)


n_merged = 0
for shard in sorted(glob.glob(os.path.join(base, "*.safetensors"))):
    tensors = load_file(shard)
    for k in list(tensors):
        if k.endswith(".weight"):
            d = delta_for(k)
            if d is not None:
                tensors[k] = (tensors[k].float() + d).to(tensors[k].dtype); n_merged += 1
    save_file(tensors, os.path.join(out, os.path.basename(shard)), metadata={"format": "pt"})
    print("wrote", os.path.basename(shard), flush=True)
expected = len(deltas_src[0][1]) // 2
assert n_merged == expected, f"merged {n_merged} modules, expected {expected}"

for f in os.listdir(base):
    if not f.endswith(".safetensors") and os.path.isfile(os.path.join(base, f)):
        shutil.copy(os.path.join(base, f), os.path.join(out, f))
tc_path = os.path.join(out, "tokenizer_config.json")
tc = json.load(open(tc_path))
old = "{%- if enable_thinking is defined and enable_thinking is false %}"
new = "{%- if enable_thinking is not defined or enable_thinking is false %}"
if old in tc["chat_template"]:
    tc["chat_template"] = tc["chat_template"].replace(old, new)
assert new in tc["chat_template"], "chat template patch failed"
json.dump(tc, open(tc_path, "w"), ensure_ascii=False, indent=2)
json.dump({"bos_token_id": 151643, "eos_token_id": [151645, 151643], "pad_token_id": 151643, "do_sample": False},
          open(os.path.join(out, "generation_config.json"), "w"), indent=2)
for f in ("model_source.json", "README.md", "LICENSE"):
    pass  # keep upstream licence/readme as copied
print(f"done: merged {n_merged} LoRA modules from {len(adapters)} adapter(s) -> {out}")
