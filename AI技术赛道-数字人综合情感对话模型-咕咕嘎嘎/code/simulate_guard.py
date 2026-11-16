"""Offline simulation of the streaming loop guard: cut raw outputs where the guard would fire, re-parse.
usage: python simulate_guard.py PREDS OUT"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import extract_object, normalize, recover_partial

def looping(text, window=20, repeats=4, min_len=160):
    if len(text) < min_len: return False
    tail = text[-window:]; c = 0; s = 0
    while True:
        i = text.find(tail, s)
        if i < 0: return False
        c += 1
        if c >= repeats: return True
        s = i + 1

inp, out = sys.argv[1], sys.argv[2]
fired = 0; saved_chars = 0
with open(out, "w") as f:
    for l in open(inp):
        r = json.loads(l); t = r["raw"]; cut = None
        for i in range(160, len(t) + 1, 6):
            if looping(t[:i]): cut = i; break
        if cut is not None:
            fired += 1; saved_chars += len(t) - cut; t = t[:cut]
            o = None
        else:
            o = extract_object(t)
        ok = o is not None and "emotion_label" in o and "response_text" in o
        r["pred"] = normalize(o if ok else recover_partial(t)); r["raw"] = t
        r["guard_fired"] = cut is not None
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"guard fired on {fired} samples; raw chars saved {saved_chars}")
