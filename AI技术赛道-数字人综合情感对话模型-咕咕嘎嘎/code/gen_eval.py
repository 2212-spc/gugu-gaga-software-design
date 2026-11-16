"""Batch generation with vLLM (+LoRA) for evaluation.

usage: python gen_eval.py --base MODEL [--lora DIR] --data val_pp.jsonl --out OUTDIR [--n N] [--emo_seed S]
       [--samples K --temperature T]   (K>1 => also stores K sampled candidates for MBR)
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMOTIONS, build_messages, extract_object, normalize, recover_partial, output_schema

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--lora"); ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=0)
ap.add_argument("--emo_seed", type=int, default=1); ap.add_argument("--max_tokens", type=int, default=1200)
ap.add_argument("--samples", type=int, default=1); ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--top_p", type=float, default=0.95)
ap.add_argument("--gpu_util", type=float, default=0.85); ap.add_argument("--max_model_len", type=int, default=20480)
ap.add_argument("--logprobs", type=int, default=0); ap.add_argument("--official_order", action="store_true")
ap.add_argument("--max_lora_rank", type=int, default=64); ap.add_argument("--eager", action="store_true")
ap.add_argument("--guided", action="store_true"); ap.add_argument("--json_stop", action="store_true"); ap.add_argument("--quant"); ap.add_argument("--rep_penalty", type=float, default=1.0); ap.add_argument("--freq_penalty", type=float, default=0.0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.base)
rows = [json.loads(l) for l in open(a.data)]
if a.n: rows = rows[: a.n]
rng = random.Random(a.emo_seed)
emo_order = rng.sample(EMOTIONS, len(EMOTIONS))  # one order per run, like the official script
prompts = []
for r in rows:
    num = r["conv"].split("_")[-1]
    sid = f"test_{num}_t{r['turn']}"
    msgs = build_messages(sid, r["history"], emo_order)
    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))

kw = dict(model=a.base, gpu_memory_utilization=a.gpu_util, max_model_len=a.max_model_len, enable_prefix_caching=True, seed=0, enforce_eager=a.eager)
if a.quant: kw['quantization'] = a.quant
if a.lora:
    kw.update(enable_lora=True, max_lora_rank=a.max_lora_rank, max_loras=1)
llm = LLM(**kw)
lr = LoRARequest("ad", 1, a.lora) if a.lora else None
gd = None
if a.guided:
    from vllm.sampling_params import GuidedDecodingParams
    gd = GuidedDecodingParams(json=output_schema())
stop_kw = dict(stop=['"memory_refs":[]}'], include_stop_str_in_output=True) if a.json_stop else {}
greedy = SamplingParams(temperature=0, max_tokens=a.max_tokens, logprobs=a.logprobs or None, repetition_penalty=a.rep_penalty, frequency_penalty=a.freq_penalty, guided_decoding=gd, **stop_kw)
t0 = time.time()
outs = llm.generate(prompts, greedy, lora_request=lr)
dt = time.time() - t0
cands = None
if a.samples > 1:
    sp = SamplingParams(n=a.samples, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, seed=1)
    souts = llm.generate(prompts, sp, lora_request=lr)
    cands = [[c.text for c in o.outputs] for o in souts]
with open(os.path.join(a.out, "preds.jsonl"), "w") as f:
    for i, (r, o) in enumerate(zip(rows, outs)):
        text = o.outputs[0].text
        obj = extract_object(text)
        rec = {"rid": r["rid"], "raw": text, "parsed": obj is not None, "pred": normalize(obj if (obj is not None and "emotion_label" in obj and "response_text" in obj) else recover_partial(text)),
               "n_out_tokens": len(o.outputs[0].token_ids), "n_prompt_tokens": len(o.prompt_token_ids)}
        if a.logprobs:
            lp = []
            for tid, d in zip(o.outputs[0].token_ids, o.outputs[0].logprobs):
                lp.append({str(k): [v.decoded_token, round(v.logprob, 4)] for k, v in d.items()})
            rec["logprobs"] = lp
        if cands is not None:
            rec["cands"] = cands[i]
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
json.dump({"n": len(rows), "gen_seconds": dt, "emo_order": emo_order, "lora": a.lora}, open(os.path.join(a.out, "gen_meta.json"), "w"), indent=1)
print("done", len(rows), f"{dt:.1f}s")
