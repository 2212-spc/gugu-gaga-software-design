import json, re, statistics
from pathlib import Path

INP = Path("/mnt/storage/project/participant/selfcheck/selfcheck_input.jsonl")
REF = Path("/mnt/storage/project/participant/selfcheck/selfcheck_refs.jsonl")
V1 = Path("/mnt/storage/evals/v1_selfcheck_s0/submission.jsonl")
V2 = Path("/mnt/storage/evals/v2_final_r2_selfcheck_s0/submission.jsonl")
OUT = Path("/mnt/storage/evals/bench_suite/selfcheck_diag.json")

CLICHE_PAT = re.compile(
    r"我在这儿|我一直在|随时都在|听起来.*(难受|不容易|委屈|憋屈|崩溃)|我(完全|非常|十分|能|很)?理解你的(感受|心情|处境|痛苦|焦虑|难过)"
    r"|抱抱你|慢慢说[，,]?我在听|一切都会好起来|你不是一个人|我不会评判|我陪着你"
)
MD_PAT = re.compile(r"\*\*|(^|\n)\s*#{1,6}\s|(^|\n)\s*\d+\.\s|(^|\n)\s*[-*]\s+\S|```")
AB_Q_PAT = re.compile(r"是[^。！？\n]{1,18}还是[^。！？\n]{1,18}[？?]")

def lcs_len(a: str, b: str) -> int:
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ch in a:
        cur = [0] * (len(b) + 1)
        for j, bch in enumerate(b, 1):
            if ch == bch:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    return prev[-1]

def split_sents(t: str) -> list[str]:
    return [s.strip() for s in re.split(r"[。！？!?\n]+", t or "") if len(re.sub(r"\W+", "", s)) >= 6]

def max_user_echo(resp: str, last_user: str) -> int:
    clean_r = re.sub(r"\s+", "", resp)
    clean_u = re.sub(r"\s+", "", last_user)
    if len(clean_u) < 9 or len(clean_r) < 9:
        return 0
    best = 0
    for i in range(len(clean_u) - 8):
        sub = clean_u[i : i + 9]
        if sub in clean_r:
            # extend
            k = 9
            while i + k <= len(clean_u) and clean_u[i : i + k] in clean_r:
                k += 1
            best = max(best, k - 1)
    return best

def analyze(name: str, texts: list[str], last_users: list[str]) -> dict:
    n = len(texts)
    cliche_hits = [bool(CLICHE_PAT.search(t)) for t in texts]
    end_cliche_hits = [bool(CLICHE_PAT.search(t[-60:])) for t in texts]
    md_hits = [bool(MD_PAT.search(t)) for t in texts]
    q_end_hits = [t.rstrip().endswith(("？", "?")) for t in texts]
    ab_hits = [bool(AB_Q_PAT.search(t)) for t in texts]
    echo9_hits = [max_user_echo(t, u) >= 9 for t, u in zip(texts, last_users)]

    # Distinct-2 across corpus
    bg_all = []
    for t in texts:
        clean = re.sub(r"\s+", "", t)
        bg_all.extend(clean[i : i + 2] for i in range(max(0, len(clean) - 1)))
    distinct2 = len(set(bg_all)) / max(1, len(bg_all))

    # Cross-sample sentence LCS skeleton (>=0.75)
    sents_per_doc = [split_sents(t) for t in texts]
    cross_sample_hits = 0
    skeleton_examples = []
    for i, sents_i in enumerate(sents_per_doc):
        best_sim = 0.0
        best_pair = None
        for si in sents_i:
            for j, sents_j in enumerate(sents_per_doc):
                if i == j:
                    continue
                for sj in sents_j:
                    if min(len(si), len(sj)) / max(len(si), len(sj)) < 0.6:
                        continue
                    sim = 2.0 * lcs_len(si, sj) / (len(si) + len(sj))
                    if sim > best_sim:
                        best_sim = sim
                        best_pair = (sim, si, sj)
        if best_sim >= 0.75:
            cross_sample_hits += 1
            if best_pair:
                skeleton_examples.append(best_pair)
    skeleton_examples.sort(key=lambda x: x[0], reverse=True)

    return {
        "name": name,
        "n": n,
        "avg_len": round(statistics.mean(len(t) for t in texts), 1),
        "max_len": max(len(t) for t in texts),
        "cliche_rate": round(sum(cliche_hits) / n, 4),
        "end60_cliche_rate": round(sum(end_cliche_hits) / n, 4),
        "cross_sample_lcs75_rate": round(cross_sample_hits / n, 4),
        "markdown_list_rate": round(sum(md_hits) / n, 4),
        "user_echo9_rate": round(sum(echo9_hits) / n, 4),
        "end_question_rate": round(sum(q_end_hits) / n, 4),
        "ab_question_rate": round(sum(ab_hits) / n, 4),
        "distinct_2": round(distinct2, 4),
        "top_skeletons": [{"sim": round(s, 3), "a": a, "b": b} for s, a, b in skeleton_examples[:5]],
    }

in_rows = [json.loads(ln) for ln in INP.read_text(encoding="utf-8").splitlines() if ln.strip()]
last_users = [
    next((t["content"] for t in reversed(r["history"]) if t["role"] == "user"), "")
    for r in in_rows
]
ref_rows = [json.loads(ln) for ln in REF.read_text(encoding="utf-8").splitlines() if ln.strip()]
v1_rows = [json.loads(ln) for ln in V1.read_text(encoding="utf-8").splitlines() if ln.strip()]
v2_rows = [json.loads(ln) for ln in V2.read_text(encoding="utf-8").splitlines() if ln.strip()]

res = {
    "reference": analyze("reference", [r["response_text"] for r in ref_rows], last_users),
    "model_v1": analyze("model_v1", [r["response_text"] for r in v1_rows], last_users),
    "model_v2_final": analyze("model_v2_final", [r["response_text"] for r in v2_rows], last_users),
}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=2))
