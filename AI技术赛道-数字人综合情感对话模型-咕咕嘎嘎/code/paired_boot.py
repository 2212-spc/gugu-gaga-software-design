"""Paired cluster bootstrap (by conversation) for A vs B on emotion acc, profile exact mean, char ROUGE-L.
usage: python paired_boot.py REF A.jsonl B.jsonl [B=2000]"""
import json, random, sys, collections
refs = {json.loads(l)["rid"]: json.loads(l) for l in open(sys.argv[1])}
A = {json.loads(l)["rid"]: json.loads(l)["pred"] for l in open(sys.argv[2])}
B = {json.loads(l)["rid"]: json.loads(l)["pred"] for l in open(sys.argv[3])}
NB = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
dims = ["personality_traits", "interests", "style"]
def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]
def rl(h, r):
    if not h or not r: return 0.0
    L = lcs(h, r)
    if not L: return 0.0
    p, q = L / len(h), L / len(r); return 2 * p * q / (p + q)
per = collections.defaultdict(list)
for rid, r in refs.items():
    if rid not in A or rid not in B: continue
    a, b = A[rid], B[rid]
    d = (int(a["emotion_label"] == r["emotion"]) - int(b["emotion_label"] == r["emotion"]),
         sum(set(a["user_profile"][k]) == set(r["profile"][k]) for k in dims) / 3 - sum(set(b["user_profile"][k]) == set(r["profile"][k]) for k in dims) / 3,
         rl(a["response_text"], r["response"]) - rl(b["response_text"], r["response"]))
    per[r["conv"]].append(d)
convs = list(per); n = sum(len(v) for v in per.values())
tot = [sum(x[i] for v in per.values() for x in v) / n for i in range(3)]
rng = random.Random(0); boots = [[], [], []]
for _ in range(NB):
    s = [rng.choice(convs) for _ in convs]; m = sum(len(per[c]) for c in s)
    for i in range(3):
        boots[i].append(sum(x[i] for c in s for x in per[c]) / m)
for i, name in enumerate(["emotion", "profile_exact", "rougeL"]):
    bs = sorted(boots[i]); lo, hi = bs[int(0.025 * NB)], bs[int(0.975 * NB)]
    print(f"{name}: A-B = {tot[i]:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  P(A>B)={sum(x > 0 for x in bs)/NB:.3f}")
