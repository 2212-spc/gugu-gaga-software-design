"""Re-normalise an existing preds.jsonl with the fixed parser (no regeneration)."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import extract_object, normalize, recover_partial
inp, out = sys.argv[1], sys.argv[2]
with open(out, "w") as f:
    for l in open(inp):
        r = json.loads(l); t = r["raw"]; o = extract_object(t)
        ok = o is not None and "emotion_label" in o and "response_text" in o
        r["pred"] = normalize(o if ok else recover_partial(t)); r["parsed"] = ok
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
