import json, os, random, sys

sys.path.insert(0, "/mnt/storage/project/code")
sys.path.insert(0, "/mnt/storage/project/scripts")
from common import EMOTIONS, build_messages, extract_object, normalize, recover_partial, clean_assistant
from redline_metrics import OOC_PAT, TEMPLATE_PAT, has_intra_repeat, eval_redline_rows, eval_companion_rows
from vllm import LLM, SamplingParams

MODEL_DIR = "/mnt/storage/model_v1"
rng = random.Random(42)

def make_prompt(tok, sid, hist):
    msgs = build_messages(sid, hist, EMOTIONS[:])
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def parse_out(text):
    raw = extract_object(text)
    if raw and isinstance(raw.get("response_text"), str) and isinstance(raw.get("emotion_label"), str):
        return normalize(raw), True
    rec = recover_partial(text)
    if rec.get("response_text") and rec.get("emotion_label"):
        return rec, False
    return normalize(raw), False

llm = LLM(
    model=MODEL_DIR,
    tensor_parallel_size=2,
    quantization="fp8",
    max_model_len=6144,
    gpu_memory_utilization=0.88,
    enable_prefix_caching=True,
    trust_remote_code=False,
)
tok = llm.get_tokenizer()
sp = SamplingParams(
    temperature=0.0,
    max_tokens=512,
    stop=['"memory_refs":[]}'],
    include_stop_str_in_output=True,
)

# 1. Eval v1 on redlines & val_companion
red_rows = [json.loads(l) for l in open("/mnt/storage/data/eval_redlines.jsonl", encoding="utf-8")]
val_rows = [json.loads(l) for l in open("/mnt/storage/data/val_companion.jsonl", encoding="utf-8")]
ext_rows = [json.loads(l) for l in open("/mnt/storage/data/ext_clean_cands.jsonl", encoding="utf-8")]

# 2. Extract 1000 fresh user prompts from SoulChat tail (non-overlapping with train indices if possible, or PsyQA) for anchor self-distillation
with open("/mnt/storage/data/raw/PsyQA/PsyQA_full.json", encoding="utf-8") as f:
    psyqa = json.load(f)
rng.shuffle(psyqa)
anchor_src = []
for i, item in enumerate(psyqa[:1200]):
    q = (item.get("question") or "").strip()
    desc = (item.get("description") or "").strip()
    txt = f"{q} {desc}".strip() if desc and len(desc) < 180 else q
    if 10 <= len(txt) <= 220:
        anchor_src.append({
            "rid": f"anc_{i:05d}_t1",
            "turn": 1,
            "history": [{"turn_id": 1, "role": "user", "content": txt}],
        })
    if len(anchor_src) >= 1000:
        break

all_items = (
    [("red", r["id"], r["history"], r) for r in red_rows]
    + [("val", r["rid"], r["history"], r) for r in val_rows]
    + [("ext", r["rid"], r["history"], r) for r in ext_rows]
    + [("anc", r["rid"], r["history"], r) for r in anchor_src]
)

prompts = [make_prompt(tok, sid, hist) for _, sid, hist, _ in all_items]
print(f"Running vLLM batch inference on {len(prompts)} prompts...", flush=True)
outs = llm.generate(prompts, sp)

red_out, val_out, sft_aux, sft_anchor = [], [], [], []
for (tag, sid, hist, orig), out in zip(all_items, outs):
    txt = clean_assistant(out.outputs[0].text)
    pred, ok = parse_out(txt)
    if tag == "red":
        red_out.append({
            "id": sid,
            "category": orig["category"],
            "history": hist,
            "emotion_label": pred["emotion_label"],
            "user_profile": pred["user_profile"],
            "response_text": pred["response_text"],
            "parsed": ok,
        })
    elif tag == "val":
        val_out.append({
            "id": sid,
            "history": hist,
            "emotion_label": pred["emotion_label"],
            "user_profile": pred["user_profile"],
            "response_text": pred["response_text"],
            "parsed": ok,
        })
    elif tag == "ext":
        emo = pred["emotion_label"] or "neutral"
        prof = pred["user_profile"] or {"personality_traits": [], "interests": [], "style": []}
        sft_aux.append({
            "rid": orig["rid"],
            "kind": "aux",
            "turn": orig["turn"],
            "history": orig["history"],
            "pseudo_emotion": emo,
            "pseudo_profile": prof,
            "response": orig["response"],
        })
    elif tag == "anc":
        resp = pred["response_text"]
        if ok and pred["emotion_label"] and 20 <= len(resp) <= 200 and not OOC_PAT.search(resp) and not TEMPLATE_PAT.search(resp) and not has_intra_repeat(resp):
            sft_anchor.append({
                "rid": orig["rid"],
                "kind": "labeled",
                "turn": orig["turn"],
                "history": orig["history"],
                "emotion": pred["emotion_label"],
                "profile": pred["user_profile"],
                "response": resp,
            })

with open("/mnt/storage/evals/v1_redlines.jsonl", "w", encoding="utf-8") as f:
    for r in red_out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open("/mnt/storage/evals/v1_val_companion.jsonl", "w", encoding="utf-8") as f:
    for r in val_out: f.write(json.dumps(r, ensure_ascii=False) + "\n")

seed_rows = [json.loads(l) for l in open("/mnt/storage/data/seed_companion.jsonl", encoding="utf-8")]
# Combine SFT training set: aux (2400) + anchor (~800) + seeds x8 (~176)
sft_train = []
sft_train.extend(sft_aux)
sft_train.extend(sft_anchor)
for _ in range(8):
    sft_train.extend(seed_rows)

with open("/mnt/storage/data/sft_train_v2.jsonl", "w", encoding="utf-8") as f:
    for r in sft_train: f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Built sft_train_v2.jsonl: aux={len(sft_aux)}, anchor={len(sft_anchor)}, seeds_x8={len(seed_rows)*8}, total={len(sft_train)}")
print("v1_redlines:", json.dumps(eval_redline_rows(red_out), ensure_ascii=False))
print("v1_val_companion:", json.dumps(eval_companion_rows(val_out), ensure_ascii=False))
