"""Pseudo-label un-labelled assistant turns with a trained adapter (labels only, stops before the reply).

usage: python pseudo_label.py --base B --lora A --inp train_aux.jsonl --out train_aux_pl.jsonl
The labels are only *context* for the reply tokens during SFT (their loss weight is 0);
they keep the label->reply conditioning consistent with the labels-first format.
"""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMOTIONS, DIMS, PROFILE_LABELS, build_messages

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--lora")
ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--gpu_util", type=float, default=0.85)
a = ap.parse_args()
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.base)
rows = [json.loads(l) for l in open(a.inp)]
rng = random.Random(3)
prompts = []
for r in rows:
    sid = f"test_{rng.randint(1, 999999):06d}_t{r['turn']}"
    order = rng.sample(EMOTIONS, 16); hist = r["history"]
    while True:
        pt = tok.apply_chat_template(build_messages(sid, hist, order), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if len(hist) <= 1 or len(tok(pt, add_special_tokens=False)["input_ids"]) <= 6000:
            break
        hist = hist[2:]
    prompts.append(pt)
kw = dict(model=a.base, gpu_memory_utilization=a.gpu_util, max_model_len=20480, enable_prefix_caching=True)
if a.lora: kw.update(enable_lora=True, max_lora_rank=64)
llm = LLM(**kw)
sp = SamplingParams(temperature=0, max_tokens=80, stop=[',"response_text"'])
outs = llm.generate(prompts, sp, lora_request=LoRARequest("a", 1, a.lora) if a.lora else None)
ok = 0
with open(a.out, "w") as f:
    for r, o in zip(rows, outs):
        t = o.outputs[0].text.strip()
        try:
            obj = json.loads(t + "}")
            emo = obj.get("emotion_label"); prof = obj.get("user_profile", {})
            if emo in EMOTIONS and all(isinstance(prof.get(d), list) and set(prof[d]) <= set(PROFILE_LABELS[d]) for d in DIMS):
                r["pseudo_emotion"] = emo; r["pseudo_profile"] = {d: prof[d] for d in DIMS}; ok += 1
        except Exception:
            pass
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("pseudo-labelled", ok, "/", len(rows))
