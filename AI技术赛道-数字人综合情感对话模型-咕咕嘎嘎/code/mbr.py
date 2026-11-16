"""Field-wise Bayes decision from K sampled candidates (+ greedy).

usage: python mbr.py PREDS_WITH_CANDS OUT [--util rougeL|chrf|mix] [--emo vote|greedy] [--prof mode|greedy|jaccard] [--resp mbr|greedy] [--k K]
Each field gets the decision rule that is optimal for *its own* metric:
  emotion (0/1 acc)        -> mode of the sampled labels (MBR under 0/1 utility)
  profile (exact-set acc)  -> mode of the sampled sets, per dimension
  reply (BLEU/ROUGE/BERTS) -> candidate with the highest expected similarity to the others
"""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import extract_object, normalize, DIMS, recover_partial

ap = argparse.ArgumentParser(); ap.add_argument("inp"); ap.add_argument("out")
ap.add_argument("--util", default="rougeL"); ap.add_argument("--emo", default="vote"); ap.add_argument("--prof", default="mode")
ap.add_argument("--resp", default="mbr"); ap.add_argument("--k", type=int, default=0); ap.add_argument("--no_greedy_in_pool", action="store_true")
a = ap.parse_args()


def lcs(x, y):
    if not x or not y: return 0
    prev = [0] * (len(y) + 1)
    for c in x:
        cur = [0] * (len(y) + 1)
        for j, d in enumerate(y, 1):
            cur[j] = prev[j - 1] + 1 if c == d else (prev[j] if prev[j] > cur[j - 1] else cur[j - 1])
        prev = cur
    return prev[-1]


def rougeL(h, r):
    L = lcs(h, r)
    if not L: return 0.0
    p, q = L / len(h), L / len(r); return 2 * p * q / (p + q)


def ngr(s, n):
    return collections.Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(h, r, N=4, beta=1.0):
    ps = []; rs = []
    for n in range(1, N + 1):
        hn, rn = ngr(h, n), ngr(r, n)
        m = sum(min(c, rn[g]) for g, c in hn.items())
        ps.append(m / max(1, sum(hn.values()))); rs.append(m / max(1, sum(rn.values())))
    p, r_ = sum(ps) / N, sum(rs) / N
    return 0.0 if p + r_ == 0 else (1 + beta ** 2) * p * r_ / (beta ** 2 * p + r_)


U = {"rougeL": rougeL, "chrf": chrf, "mix": lambda h, r: 0.5 * rougeL(h, r) + 0.5 * chrf(h, r)}[a.util]

with open(a.out, "w") as fo:
    for l in open(a.inp):
        rec = json.loads(l)
        g = rec["pred"]
        pool_raw = rec.get("cands", [])
        if a.k: pool_raw = pool_raw[: a.k]
        pool = [normalize(o if (o := extract_object(t)) and "emotion_label" in o and "response_text" in o else recover_partial(t)) for t in pool_raw]
        pool = [p for p in pool if p["response_text"] and p["emotion_label"]]
        full = ([] if a.no_greedy_in_pool else [g]) + pool
        out = {"response_text": g["response_text"], "emotion_label": g["emotion_label"], "user_profile": dict(g["user_profile"]), "memory_refs": []}
        if len(full) >= 2:
            if a.emo == "vote":
                c = collections.Counter(p["emotion_label"] for p in full)
                best = max(c.values()); tops = [e for e, v in c.items() if v == best]
                out["emotion_label"] = g["emotion_label"] if g["emotion_label"] in tops else tops[0]
            for d in DIMS:
                if a.prof == "mode":
                    c = collections.Counter(tuple(sorted(p["user_profile"][d])) for p in full)
                    best = max(c.values()); tops = [s for s, v in c.items() if v == best]
                    gs = tuple(sorted(g["user_profile"][d]))
                    out["user_profile"][d] = list(gs if gs in tops else tops[0])
                elif a.prof == "jaccard":
                    sets = [frozenset(p["user_profile"][d]) for p in full]
                    def ej(s):
                        return sum((1.0 if not s and not t else len(s & t) / len(s | t)) for t in sets)
                    out["user_profile"][d] = sorted(max(set(sets), key=ej))
            if a.resp == "mbr":
                texts = [p["response_text"] for p in full]
                scores = []
                for i, h in enumerate(texts):
                    s = sum(U(h, texts[j]) for j in range(len(texts)) if j != i)
                    scores.append(s)
                out["response_text"] = texts[max(range(len(texts)), key=lambda i: scores[i])]
        fo.write(json.dumps({"rid": rec["rid"], "pred": out, "n_out_tokens": rec.get("n_out_tokens", 0), "parsed": rec.get("parsed", True)}, ensure_ascii=False) + "\n")
print("ok")
