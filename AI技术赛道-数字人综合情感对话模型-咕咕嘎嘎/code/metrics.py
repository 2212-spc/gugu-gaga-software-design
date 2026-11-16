"""Local proxy metrics.  usage: python metrics.py REF.jsonl PREDS.jsonl [--bert MODEL_DIR] [--field pred]

Emotion: accuracy.  Profile: per-dimension exact-set accuracy (main), Jaccard, per-label binary acc,
plus the all-empty baseline.  Reply: char-level BLEU-4 (corpus + sentence-avg w/ smoothing),
char-level ROUGE-L F1 (avg), optional BERTScore-F1 (bert-base-chinese, layer 8, no idf, no baseline).
"""
import argparse, collections, json, math, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DIMS, PROFILE_LABELS

ap = argparse.ArgumentParser(); ap.add_argument("ref"); ap.add_argument("pred")
ap.add_argument("--bert"); ap.add_argument("--field", default="pred"); ap.add_argument("--out")
ap.add_argument("--bert_layer", type=int, default=8)
a = ap.parse_args()
refs = {}
for l in open(a.ref):
    r = json.loads(l); refs[r["rid"]] = r
preds = [json.loads(l) for l in open(a.pred)]
P = []; R = []
for p in preds:
    if p["rid"] in refs:
        P.append(p[a.field]); R.append(refs[p["rid"]])
n = len(P)
res = {"n": n}
# ---------- emotion
res["emotion_acc"] = sum(p["emotion_label"] == r["emotion"] for p, r in zip(P, R)) / n
# ---------- profile
for d in DIMS:
    ex = sum(set(p["user_profile"][d]) == set(r["profile"][d]) for p, r in zip(P, R)) / n
    emp = sum(len(r["profile"][d]) == 0 for r in R) / n
    jac = 0.0; lab = 0.0
    for p, r in zip(P, R):
        a_, b_ = set(p["user_profile"][d]), set(r["profile"][d])
        jac += 1.0 if not a_ and not b_ else len(a_ & b_) / len(a_ | b_)
        L = PROFILE_LABELS[d]
        lab += sum((x in a_) == (x in b_) for x in L) / len(L)
    res[f"prof_{d}_exact"] = ex; res[f"prof_{d}_empty_baseline"] = emp
    res[f"prof_{d}_jaccard"] = jac / n; res[f"prof_{d}_labelacc"] = lab / n
for k in ["exact", "empty_baseline", "jaccard", "labelacc"]:
    res[f"prof_mean_{k}"] = sum(res[f"prof_{d}_{k}"] for d in DIMS) / 3

# ---------- reply
def ngrams(s, k):
    return collections.Counter(tuple(s[i:i + k]) for i in range(len(s) - k + 1))

def lcs(a, b):
    if not a or not b: return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]

hyp = [list(p["response_text"].replace(" ", "")) for p in P]
ref = [list(r["response"].replace(" ", "")) for r in R]
num = [0] * 4; den = [0] * 4; hl = rl = 0; sbleu = 0.0; rouge = 0.0
for h, rr in zip(hyp, ref):
    hl += len(h); rl += len(rr)
    lp = 0.0
    for k in range(1, 5):
        hn, rn = ngrams(h, k), ngrams(rr, k)
        m = sum(min(c, rn[g]) for g, c in hn.items()); t = max(0, len(h) - k + 1)
        num[k - 1] += m; den[k - 1] += t
        lp += math.log((m + 1) / (t + 1)) if k > 1 else math.log(max(m, 1e-9) / max(t, 1)) if t else math.log(1e-9)
    bp = 1.0 if len(h) > len(rr) else math.exp(1 - len(rr) / max(1, len(h)))
    sbleu += bp * math.exp(lp / 4)
    L = lcs(h, rr)
    if L:
        pr, rc = L / len(h), L / len(rr); rouge += 2 * pr * rc / (pr + rc)
cb = 1.0 if hl > rl else math.exp(1 - rl / max(1, hl))
res["bleu4_corpus_char"] = cb * math.exp(sum(math.log(max(num[k], 1e-9) / max(den[k], 1)) for k in range(4)) / 4)
res["bleu4_sent_char"] = sbleu / n
res["rougeL_f_char"] = rouge / n
res["len_hyp_mean"] = hl / n; res["len_ref_mean"] = rl / n
res["len_ratio"] = hl / max(1, rl)
if "n_out_tokens" in preds[0]:
    res["out_tokens_mean"] = sum(p["n_out_tokens"] for p in preds) / len(preds)
    res["parse_fail"] = sum(not p.get("parsed", True) for p in preds)

if a.bert:
    import torch
    from transformers import AutoTokenizer, AutoModel
    bt = AutoTokenizer.from_pretrained(a.bert); bm = AutoModel.from_pretrained(a.bert).cuda().eval()
    def emb(texts):
        out = []
        for i in range(0, len(texts), 64):
            enc = bt(texts[i:i + 64], return_tensors="pt", padding=True, truncation=True, max_length=510).to("cuda")
            with torch.no_grad():
                hs = bm(**enc, output_hidden_states=True).hidden_states[a.bert_layer]
            for j in range(hs.size(0)):
                m = enc["attention_mask"][j].bool().clone(); m[0] = False
                last = int(enc["attention_mask"][j].sum()) - 1; m[last] = False
                v = hs[j][m]; out.append(torch.nn.functional.normalize(v.float(), dim=-1))
        return out
    H = emb([p["response_text"] or "。" for p in P]); Rr = emb([r["response"] for r in R])
    f = 0.0
    for h, rr in zip(H, Rr):
        s = h @ rr.T
        pr = s.max(1).values.mean().item(); rc = s.max(0).values.mean().item(); f += 2 * pr * rc / (pr + rc)
    res["bertscore_f"] = f / n
print(json.dumps(res, indent=1, ensure_ascii=False))
if a.out: json.dump(res, open(a.out, "w"), indent=1)
