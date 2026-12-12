import argparse, json, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

LETTERS = "ABCDEFGH"
SYS = "你是一个擅长中文情绪理解与情境判断的助手。请根据题目内容，直接输出最合适的选项字母（如 A、B、C、D），不要输出解释。"

def call_vllm(base_url: str, model: str, prompt: str) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 16,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        res = json.loads(r.read().decode("utf-8"))
    return (res["choices"][0]["message"]["content"] or "").strip()

def parse_choice(text: str, choices: list[str]) -> int | None:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    valid = set(LETTERS[: len(choices)])
    m = re.match(r"^\s*\(?([A-H])\)?[.\s、:：）]?$", t, re.I)
    if m and m.group(1).upper() in valid:
        return LETTERS.index(m.group(1).upper())
    m = re.search(r"(?:答案|选择|选项)\s*[:：是]?\s*\(?([A-H])\)?", t, re.I)
    if m and m.group(1).upper() in valid:
        return LETTERS.index(m.group(1).upper())
    m = re.search(r"\b([A-H])\b", t, re.I)
    if m and m.group(1).upper() in valid:
        return LETTERS.index(m.group(1).upper())
    m = re.search(r"([A-H])", t.upper())
    if m and m.group(1) in valid:
        return LETTERS.index(m.group(1))
    for i, opt in enumerate(choices):
        if opt and opt in t:
            return i
    return None

def fmt_opts(choices: list[str]) -> str:
    return "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    eu_rows = [json.loads(ln) for ln in open("/mnt/storage/bench_data/EmoBench_EU.jsonl", encoding="utf-8") if ln.strip()]
    eu_zh = [r for r in eu_rows if r.get("language") == "zh"]
    ea_rows = [json.loads(ln) for ln in open("/mnt/storage/bench_data/EmoBench_EA.jsonl", encoding="utf-8") if ln.strip()]
    ea_zh = [r for r in ea_rows if r.get("language") == "zh"]

    def run_eu_one(r):
        p_emo = f"场景：{r['scenario']}\n\n问题：在这个场景中，{r['subject']}最可能有什么情绪？\n{fmt_opts(r['emotion_choices'])}\n\n请只输出一个选项字母（如 A）："
        p_cau = f"场景：{r['scenario']}\n\n问题：{r['subject']}产生“{r['emotion_label']}”这种情绪的原因最可能是什么？\n{fmt_opts(r['cause_choices'])}\n\n请只输出一个选项字母（如 A）："
        o_emo = call_vllm(args.base_url, args.model, p_emo)
        o_cau = call_vllm(args.base_url, args.model, p_cau)
        i_emo = parse_choice(o_emo, r["emotion_choices"])
        i_cau = parse_choice(o_cau, r["cause_choices"])
        g_emo = r["emotion_choices"].index(r["emotion_label"])
        g_cau = r["cause_choices"].index(r["cause_label"])
        c_emo = 1 if i_emo == g_emo else 0
        c_cau = 1 if i_cau == g_cau else 0
        return {
            "qid": r["qid"], "cat": r.get("coarse_category"), "fine": r.get("finegrained_category"),
            "emo_ok": c_emo, "cau_ok": c_cau, "both_ok": 1 if (c_emo and c_cau) else 0,
            "parse_fail": (1 if i_emo is None else 0) + (1 if i_cau is None else 0),
        }

    def run_ea_one(r):
        p = f"场景：{r['scenario']}\n\n问题：在这种情境下，{r['subject']}最恰当的做法或反应是什么？\n{fmt_opts(r['choices'])}\n\n请只输出一个选项字母（如 A）："
        o = call_vllm(args.base_url, args.model, p)
        idx = parse_choice(o, r["choices"])
        g = r["choices"].index(r["label"])
        return {
            "qid": r["qid"], "cat": r.get("category"), "qtype": r.get("question type"),
            "ok": 1 if idx == g else 0, "parse_fail": 1 if idx is None else 0,
        }

    eu_res, ea_res = [], []
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(run_eu_one, r) for r in eu_zh]
        for f in as_completed(futs):
            eu_res.append(f.result())
        futs = [ex.submit(run_ea_one, r) for r in ea_zh]
        for f in as_completed(futs):
            ea_res.append(f.result())

    n_eu, n_ea = len(eu_res), len(ea_res)
    summary = {
        "model": args.model,
        "elapsed_s": round(time.time() - t0, 1),
        "eu_n": n_eu,
        "eu_emotion_acc": round(sum(x["emo_ok"] for x in eu_res) / n_eu, 4),
        "eu_cause_acc": round(sum(x["cau_ok"] for x in eu_res) / n_eu, 4),
        "eu_both_acc": round(sum(x["both_ok"] for x in eu_res) / n_eu, 4),
        "eu_parse_fail": sum(x["parse_fail"] for x in eu_res),
        "ea_n": n_ea,
        "ea_acc": round(sum(x["ok"] for x in ea_res) / n_ea, 4),
        "ea_parse_fail": sum(x["parse_fail"] for x in ea_res),
        "eu_details": eu_res,
        "ea_details": ea_res,
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print({k: v for k, v in summary.items() if not k.endswith("_details")})

if __name__ == "__main__":
    main()
