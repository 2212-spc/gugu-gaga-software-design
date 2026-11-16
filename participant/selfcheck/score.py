#!/usr/bin/env python3
"""Self-check scorer for the platform instance (no GPU, no extra deps).

usage: python3 score.py REFS.jsonl RESULT_DIR
Compares RESULT_DIR/submission.jsonl against reference labels/replies and prints
emotion accuracy, per-dimension exact-set profile accuracy, char-level BLEU-4 / ROUGE-L,
plus the latency summary from performance_report.json.  These are local proxies only.
"""
import collections, json, math, sys
from pathlib import Path

refs = {}
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line); refs[r["id"]] = r
res_dir = Path(sys.argv[2])
subs = [json.loads(l) for l in open(res_dir / "submission.jsonl", encoding="utf-8")]
subs = [s for s in subs if s["id"] in refs]
n = len(subs)
dims = ["personality_traits", "interests", "style"]
emo = sum(s["emotion_label"] == refs[s["id"]]["emotion_label"] for s in subs) / n
prof = {d: sum(set(s["user_profile"][d]) == set(refs[s["id"]]["user_profile"][d]) for s in subs) / n for d in dims}


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


num = [0] * 4; den = [0] * 4; hl = rl = 0; rouge = 0.0
for s in subs:
    h = list(s["response_text"].replace(" ", "")); r = list(refs[s["id"]]["response_text"].replace(" ", ""))
    hl += len(h); rl += len(r)
    for k in range(1, 5):
        hn = collections.Counter(tuple(h[i:i + k]) for i in range(len(h) - k + 1))
        rn = collections.Counter(tuple(r[i:i + k]) for i in range(len(r) - k + 1))
        num[k - 1] += sum(min(c, rn[g]) for g, c in hn.items()); den[k - 1] += max(0, len(h) - k + 1)
    L = lcs(h, r) if h and r else 0
    if L:
        p, q = L / len(h), L / len(r); rouge += 2 * p * q / (p + q)
bp = 1.0 if hl > rl else math.exp(1 - rl / max(1, hl))
bleu = bp * math.exp(sum(math.log(max(num[k], 1e-9) / max(den[k], 1)) for k in range(4)) / 4)
print(json.dumps({"n": n, "emotion_acc": round(emo, 4), "profile_exact": {d: round(v, 4) for d, v in prof.items()},
                  "profile_exact_mean": round(sum(prof.values()) / 3, 4), "bleu4_char": round(bleu, 4),
                  "rougeL_char": round(rouge / n, 4), "hyp_len_mean": round(hl / n, 1), "ref_len_mean": round(rl / n, 1)},
                 ensure_ascii=False, indent=1))
rep = res_dir / "performance_report.json"
if rep.exists():
    r = json.loads(rep.read_text())
    print({k: r.get(k) for k in ["rounds", "average_latency_ms", "median_latency_ms", "p95_latency_ms", "max_latency_ms", "parse_failure_count"]})
