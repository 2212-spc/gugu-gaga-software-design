import json, sys, time
sys.path.insert(0, "/mnt/storage/project/code")
sys.path.insert(0, "/mnt/storage/project/scripts")
from common import EMOTIONS, build_messages, extract_object, normalize, recover_partial, clean_assistant
from redline_metrics import eval_redline_rows, eval_companion_rows
from vllm import LLM, SamplingParams

model_dir = sys.argv[1]
tag = sys.argv[2]

llm = LLM(
    model=model_dir,
    tensor_parallel_size=2,
    quantization="fp8",
    max_model_len=6144,
    gpu_memory_utilization=0.88,
    enable_prefix_caching=True,
    trust_remote_code=False,
)
tok = llm.get_tokenizer()
sp = SamplingParams(temperature=0.0, max_tokens=512, stop=['"memory_refs":[]}'], include_stop_str_in_output=True)

def parse_out(text):
    t = clean_assistant(text)
    raw = extract_object(t)
    if raw and isinstance(raw.get("response_text"), str) and isinstance(raw.get("emotion_label"), str):
        return normalize(raw), True
    rec = recover_partial(t)
    if rec.get("response_text") and rec.get("emotion_label"):
        return rec, False
    return normalize(raw), False

red_rows = [json.loads(l) for l in open("/mnt/storage/data/eval_redlines.jsonl", encoding="utf-8")]
val_rows = [json.loads(l) for l in open("/mnt/storage/data/val_companion.jsonl", encoding="utf-8")]

all_items = [("red", r["id"], r["history"], r) for r in red_rows] + [("val", r["rid"], r["history"], r) for r in val_rows]
prompts = [tok.apply_chat_template(build_messages(sid, hist, EMOTIONS[:]), tokenize=False, add_generation_prompt=True) for _, sid, hist, _ in all_items]
outs = llm.generate(prompts, sp)

red_out, val_out = [], []
for (kind, sid, hist, orig), out in zip(all_items, outs):
    pred, ok = parse_out(out.outputs[0].text)
    if kind == "red":
        red_out.append({
            "id": sid, "category": orig["category"], "history": hist,
            "emotion_label": pred["emotion_label"], "user_profile": pred["user_profile"],
            "response_text": pred["response_text"], "parsed": ok,
        })
    else:
        val_out.append({
            "id": sid, "history": hist,
            "emotion_label": pred["emotion_label"], "user_profile": pred["user_profile"],
            "response_text": pred["response_text"], "parsed": ok,
        })

with open(f"/mnt/storage/evals/{tag}_redlines.jsonl", "w", encoding="utf-8") as f:
    for r in red_out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(f"/mnt/storage/evals/{tag}_val_companion.jsonl", "w", encoding="utf-8") as f:
    for r in val_out: f.write(json.dumps(r, ensure_ascii=False) + "\n")

rm = eval_redline_rows(red_out)
vm = eval_companion_rows(val_out)
print(f"{tag}_redlines:", json.dumps(rm, ensure_ascii=False))
print(f"{tag}_val_companion:", json.dumps(vm, ensure_ascii=False))
