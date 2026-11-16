"""Map an official submission.jsonl back to our preds format (rid) for metrics.py."""
import json, sys
inp, sub, out = sys.argv[1:4]
ids = {}
for l in open(inp):
    r = json.loads(l); ids[r["id"]] = r["_rid"]
with open(out, "w") as f:
    for l in open(sub):
        p = json.loads(l)
        f.write(json.dumps({"rid": ids[p["id"]], "pred": {k: p[k] for k in ("response_text", "emotion_label", "user_profile", "memory_refs")}}, ensure_ascii=False) + "\n")
