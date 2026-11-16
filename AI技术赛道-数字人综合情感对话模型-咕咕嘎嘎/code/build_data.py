"""Build point-level samples from the official conversation files.

usage: python build_data.py RAW_DIR OUT_DIR
Outputs: train_pp.jsonl, val_pp.jsonl (labelled prediction points),
         train_aux.jsonl, val_aux.jsonl (un-labelled assistant turns: reply-only targets)
"""
import hashlib, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import clean_assistant, EMOTIONS, PROFILE_LABELS, DIMS

raw, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)


def hist_upto(turns, uid):
    h = []
    for t in turns:
        if t["turn_id"] > uid:
            break
        c = clean_assistant(t["content"]) if t["role"] == "assistant" else t["content"]
        h.append({"role": t["role"], "content": c})
    return h


stats = collections.Counter()
for split in ["train", "val"]:
    convs = [json.loads(l) for l in open(os.path.join(raw, f"{split}.jsonl"))]
    seen = set(); pp_rows = []; aux_rows = []
    for c in convs:
        turns = sorted(c["turns"], key=lambda t: t["turn_id"])
        tid = {t["turn_id"]: t for t in turns}
        gkey = hashlib.md5(json.dumps([[t["role"], t["content"]] for t in turns], ensure_ascii=False).encode()).hexdigest()[:12]
        pp_resp_turns = set()
        for p in c["prediction_points"]:
            u, a = p["target_user_turn_id"], p["assistant_response_turn_id"]
            if a != u + 1 or tid.get(u, {}).get("role") != "user" or tid.get(a, {}).get("role") != "assistant":
                stats[f"{split}_bad_point"] += 1; continue
            h = hist_upto(turns, u)
            if h[-1]["role"] != "user":
                stats[f"{split}_bad_hist"] += 1; continue
            tg = p["target"]
            resp = clean_assistant(tg["response_text"])
            key = hashlib.md5(json.dumps([h, tg], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            if key in seen:
                stats[f"{split}_dup_point"] += 1; continue
            seen.add(key); pp_resp_turns.add(a)
            pp_rows.append({"rid": f"{c['conversation_id']}_t{u}", "conv": c["conversation_id"], "group": gkey, "turn": u,
                            "history": h, "emotion": tg["emotion_label"],
                            "profile": {d: list(tg["user_profile"][d]) for d in DIMS}, "response": resp, "kind": "pp"})
        # un-labelled assistant turns (reply-only supervision)
        for t in turns:
            if t["role"] != "assistant" or t["turn_id"] in pp_resp_turns:
                continue
            u = t["turn_id"] - 1
            if tid.get(u, {}).get("role") != "user":
                continue
            h = hist_upto(turns, u)
            resp = clean_assistant(t["content"])
            if not resp:
                continue
            key = hashlib.md5(json.dumps([h, resp], ensure_ascii=False).encode()).hexdigest()
            if key in seen:
                stats[f"{split}_dup_aux"] += 1; continue
            seen.add(key)
            aux_rows.append({"rid": f"{c['conversation_id']}_t{u}", "conv": c["conversation_id"], "group": gkey, "turn": u,
                             "history": h, "emotion": None, "profile": None, "response": resp, "kind": "aux"})
    for name, rows in [(f"{split}_pp", pp_rows), (f"{split}_aux", aux_rows)]:
        with open(os.path.join(out, name + ".jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats[name] = len(rows)
print(json.dumps(stats, indent=1))
