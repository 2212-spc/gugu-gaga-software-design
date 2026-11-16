"""Profile 'empty-vs-nonempty' decision calibration from vLLM top-k logprobs (labels-first outputs).

usage: python calib.py REF.jsonl PREDS_WITH_LOGPROBS.jsonl [--apply T1,T2,T3 --out OUT]
For each profile dimension we locate the generated token right after "<dim>" (the token that
opens the list) and compute p_nonempty = P(token == '":["').  If the greedy output is non-empty
but p_nonempty < tau_dim, we replace the set with [] (only this direction is possible post-hoc).
Reports exact-set accuracy vs tau with a 2-fold split (tune on one half, test on the other).
"""
import argparse, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIMS

ap = argparse.ArgumentParser(); ap.add_argument("ref"); ap.add_argument("pred")
ap.add_argument("--apply"); ap.add_argument("--out")
a = ap.parse_args()
refs = {json.loads(l)["rid"]: json.loads(l) for l in open(a.ref)}
P = [json.loads(l) for l in open(a.pred)]
KEY = {"personality_traits": "_traits", "interests": "s", "style": "style"}


def dim_pne(rec):
    """returns {dim: p_nonempty or None} using the logprob dicts."""
    out = {}
    lps = rec.get("logprobs") or []
    toks = []
    for d in lps:
        # each d: {token_id: [decoded, logprob]}; the sampled token is the max-logprob one under greedy
        best = max(d.values(), key=lambda v: v[1]); toks.append((best[0], d))
    text = ""
    pos = {}
    for i, (t, d) in enumerate(toks):
        text += t
        for dim, anchor in (("personality_traits", "personality_traits"), ("interests", "interests"), ("style", "style")):
            if dim not in pos and text.endswith(anchor) and '"user_profile"' in text and '"response_text"' not in text:
                pos[dim] = i + 1
    for dim in DIMS:
        i = pos.get(dim)
        if i is None or i >= len(toks):
            out[dim] = None; continue
        d = toks[i][1]
        tot = 0.0; ne = 0.0
        for dec, lp in d.values():
            p = math.exp(lp); tot += p
            if dec.startswith('":["') or dec == '["':
                ne += p
        out[dim] = ne / max(tot, 1e-9) if tot > 0 else None
    return out


rows = []
for rec in P:
    r = refs[rec["rid"]]
    rows.append((rec, r, dim_pne(rec)))


def acc(rows_, taus):
    s = {d: 0 for d in DIMS}
    for rec, r, pne in rows_:
        for d in DIMS:
            pred = set(rec["pred"]["user_profile"][d])
            if pred and pne[d] is not None and pne[d] < taus[d]:
                pred = set()
            s[d] += pred == set(r["profile"][d])
    return {d: s[d] / len(rows_) for d in DIMS}

grid = [0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
base = acc(rows, {d: 0.0 for d in DIMS})
print("greedy exact:", {d: round(v, 4) for d, v in base.items()}, "mean", round(sum(base.values()) / 3, 4))
print("found decision positions:", {d: sum(1 for _, _, p in rows if p[d] is not None) for d in DIMS}, "of", len(rows))
for d in DIMS:
    line = []
    for t in grid:
        taus = {x: 0.0 for x in DIMS}; taus[d] = t
        line.append(f"{t}:{acc(rows, taus)[d]:.4f}")
    print(d, " ".join(line))
# 2-fold honest estimate
rng = random.Random(0); convs = sorted({r["conv"] for _, r, _ in rows}); rng.shuffle(convs)
half = set(convs[: len(convs) // 2])
A = [x for x in rows if x[1]["conv"] in half]; B = [x for x in rows if x[1]["conv"] not in half]
tot_gain = []
for tr, te in ((A, B), (B, A)):
    best = {}
    for d in DIMS:
        best[d] = max(grid, key=lambda t: acc(tr, {**{x: 0.0 for x in DIMS}, d: t})[d])
    g0 = acc(te, {d: 0.0 for d in DIMS}); g1 = acc(te, best)
    tot_gain.append(sum(g1.values()) / 3 - sum(g0.values()) / 3)
    print("fold taus", best, "test mean exact", round(sum(g0.values()) / 3, 4), "->", round(sum(g1.values()) / 3, 4))
print("2-fold mean gain", round(sum(tot_gain) / 2, 4))
if a.apply and a.out:
    ts = [float(x) for x in a.apply.split(",")]; taus = dict(zip(DIMS, ts))
    with open(a.out, "w") as f:
        for rec, r, pne in rows:
            pr = dict(rec["pred"]); pr["user_profile"] = dict(pr["user_profile"])
            for d in DIMS:
                if pr["user_profile"][d] and pne[d] is not None and pne[d] < taus[d]:
                    pr["user_profile"][d] = []
            f.write(json.dumps({"rid": rec["rid"], "pred": pr, "n_out_tokens": rec.get("n_out_tokens", 0), "parsed": rec.get("parsed", True)}, ensure_ascii=False) + "\n")
