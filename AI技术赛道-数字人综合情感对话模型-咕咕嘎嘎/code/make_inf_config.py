"""Write participant/configs/inference_config.json variants.
usage: python make_inf_config.py OUT [--guided] [--taus P,I,S] [--mbr N] [--max_tokens 768]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import output_schema
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--guided", action="store_true")
ap.add_argument("--taus"); ap.add_argument("--mbr", type=int, default=0); ap.add_argument("--max_tokens", type=int, default=768); ap.add_argument("--loop_guard", action="store_true"); ap.add_argument("--json_stop", action="store_true")
a = ap.parse_args()
api_options = {"chat_template_kwargs": {"enable_thinking": False}}
if a.json_stop:
    # stop as soon as the (labels-first) JSON object is closed; memory_refs is always [] and always last
    api_options["stop"] = ['"memory_refs":[]}']
    api_options["include_stop_str_in_output"] = True
if a.guided:
    api_options["response_format"] = {"type": "json_schema", "json_schema": {"name": "companion_prediction", "schema": output_schema()}}
cfg = {
    "backend": "openai_compatible", "model_path": "./model", "trust_remote_code": False, "device_map": "auto", "torch_dtype": "auto",
    "base_url": "http://127.0.0.1:8000/v1", "api_model": "model", "api_key": "", "request_timeout_seconds": 600,
    "api_options": api_options,
    "generation": {"max_new_tokens": a.max_tokens, "do_sample": False, "temperature": 1.0, "top_p": 1.0},
    "decoding": {"mode": "fieldwise_mbr" if a.mbr else "greedy", "n": a.mbr or 6, "temperature": 0.7, "top_p": 0.95, "seed": 1, "loop_guard": a.loop_guard, "loop_check_every": 8},
    "performance_rounds": 100, "hardware_label": "2x NVIDIA RTX 4090 24GB (official eval)",
}
if a.taus:
    t = [float(x) for x in a.taus.split(",")]
    cfg["decoding"]["profile_taus"] = {"personality_traits": t[0], "interests": t[1], "style": t[2]}
json.dump(cfg, open(a.out, "w"), ensure_ascii=False, indent=1)
print("wrote", a.out)
