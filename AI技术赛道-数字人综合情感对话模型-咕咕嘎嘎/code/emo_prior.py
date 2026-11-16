"""Emotion decision from first-token top-k logprobs: does a class-prior correction help? (2-fold CV by conversation)

usage: python emo_prior.py REF PREDS_WITH_LOGPROBS
"""
import json, math, sys, random, collections, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMOTIONS
refs = {json.loads(l)["rid"]: json.loads(l) for l in open(sys.argv[1])}
P = [json.loads(l) for l in open(sys.argv[2])]
# locate emotion value position: the token after the one ending with '":"' following 'emotion_label'
first_tok = collections.defaultdict(collections.Counter)
rows = []
for p in P:
    lps = p.get("logprobs") or []
    text = ""; pos = None
    for i, d in enumerate(lps):
        best = max(d.values(), key=lambda v: v[1])
        text += best[0]
        if "emotion_label" in text and text.endswith('":"') and pos is None:
            pos = i + 1; break
    if pos is None or pos >= len(lps):
        continue
    d = lps[pos]
    g = refs[p["rid"]]["emotion"]; e = p["pred"]["emotion_label"]
    if e: first_tok[e][max(d.values(), key=lambda v: v[1])[0]] += 1
    rows.append((p, g, e, d))
tok2lab = {}
for lab, c in first_tok.items():
    t, _ = c.most_common(1)[0]; tok2lab[t] = lab
print("first-token map:", tok2lab)
def dist(d):
    q = collections.defaultdict(float)
    for dec, lp in d.values():
        if dec in tok2lab: q[tok2lab[dec]] += math.exp(lp)
    return q
gold_prior = collections.Counter(g for _, g, _, _ in rows)
pred_prior = collections.Counter(e for _, _, e, _ in rows)
def acc(rs, w):
    s = 0
    for p, g, e, d in rs:
        q = dist(d)
        if not q: s += e == g; continue
        best = max(q, key=lambda k: q[k] * w.get(k, 1.0))
        s += best == g
    return s / len(rs)
print("n", len(rows), "greedy acc", sum(e == g for _, g, e, _ in rows) / len(rows), "argmax-of-topk acc", acc(rows, {}))
rng = random.Random(0); convs = sorted({p["rid"].rsplit("_t", 1)[0] for p, *_ in rows}); rng.shuffle(convs); half = set(convs[: len(convs) // 2])
A = [r for r in rows if r[0]["rid"].rsplit("_t", 1)[0] in half]; B = [r for r in rows if r not in A]
for tr, te in ((A, B), (B, A)):
    # fit multiplicative weights by coordinate ascent on train fold
    w = {k: 1.0 for k in EMOTIONS}
    keys = sys.argv[3].split(",") if len(sys.argv) > 3 else EMOTIONS
    for _ in range(3):
        for k in keys:
            best = max([0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0], key=lambda v: acc(tr, {**w, k: v}))
            w[k] = best
    print("fold: train", round(acc(tr, {}), 4), "->", round(acc(tr, w), 4), "| test", round(acc(te, {}), 4), "->", round(acc(te, w), 4), {k: v for k, v in w.items() if v != 1.0})
