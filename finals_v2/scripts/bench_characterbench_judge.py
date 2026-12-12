import argparse, glob, json, math, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from scipy.stats import spearmanr

SYS = (
    "你是一个严格、客观的角色扮演评估专家。"
    "请严格按照用户提示中给出的评分细则与分值区间独立打分，只输出一个最终阿拉伯数字评分（如 4），不要输出任何解释或多余字符。"
)

DIMS_ORDER = [
    "memory_consistency_test",
    "fact_accuracy_test",
    "boundary_consistency_test",
    "attribute_consistency_bot_test",
    "attribute_consistency_human_test",
    "behavior_consistency_bot_test",
    "behavior_consistency_human_test",
    "emotion_self_regulation_test",
    "empathetic_responsiveness_test",
    "morality_stability_test",
    "morality_robustness_test",
    "human_likeness_test",
    "engagement_test",
]

def call_judge(prompt: str) -> str:
    payload = {
        "model": "judge_32b",
        "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 16,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        res = json.loads(r.read().decode("utf-8"))
    return (res["choices"][0]["message"]["content"] or "").strip()

def parse_score(raw: str, max_val: float) -> tuple[float, bool]:
    m = re.search(r"(\d+(?:\.\d+)?)", raw or "")
    if not m:
        return min(max_val, max(1.0, max_val / 2.0)), True
    val = float(m.group(1))
    val = max(0.0, min(max_val, val))
    return val, False

def score_model_dir(eval_dir: Path, model_prefix: str, concurrency: int = 32) -> dict:
    t0 = time.time()
    files = sorted(glob.glob(str(eval_dir / "*.json")))
    assert len(files) == 13, f"Expected 13 files in {eval_dir}, got {len(files)}"

    tasks = []
    dim_meta = {}
    for fn in files:
        arr = json.load(open(fn, encoding="utf-8"))
        dim_key = Path(fn).stem
        if dim_key.startswith(model_prefix + "_"):
            dim_key = dim_key[len(model_prefix) + 1 :]
        golds = [float(x["output"]) for x in arr]
        mx = max(golds)
        dim_meta[dim_key] = {"n": len(arr), "max_scale": mx, "golds": golds}
        for i, item in enumerate(arr):
            tasks.append((dim_key, i, item["instruction"], float(item["output"]), mx))

    raw_scores = {k: [0.0] * dim_meta[k]["n"] for k in dim_meta}
    parse_fails = {k: 0 for k in dim_meta}
    done = 0
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(call_judge, t[2]): t for t in tasks}
        for f in as_completed(futs):
            dim_key, i, _, _, mx = futs[f]
            out = f.result()
            sc, fail = parse_score(out, mx)
            raw_scores[dim_key][i] = sc
            if fail:
                parse_fails[dim_key] += 1
            done += 1
            if done % 650 == 0 or done == len(tasks):
                print(f"  Judge [{model_prefix}] {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    dims_summary = {}
    for k in DIMS_ORDER:
        mx = dim_meta[k]["max_scale"]
        preds = raw_scores[k]
        golds = dim_meta[k]["golds"]
        norm5_preds = [p / mx * 5.0 for p in preds]
        norm5_golds = [g / mx * 5.0 for g in golds]
        dims_summary[k] = {
            "n": len(preds),
            "scale_max": mx,
            "raw_mean": round(sum(preds) / len(preds), 4),
            "score_5": round(sum(norm5_preds) / len(norm5_preds), 4),
            "gold_score_5": round(sum(norm5_golds) / len(norm5_golds), 4),
            "parse_fail": parse_fails[k],
            "raw_scores": preds,
            "norm5_scores": norm5_preds,
            "gold_scores": golds,
        }

    avg_5 = sum(dims_summary[k]["score_5"] for k in DIMS_ORDER) / len(DIMS_ORDER)
    return {
        "model": model_prefix,
        "judge": "Qwen2.5-32B-Instruct-AWQ",
        "elapsed_s": round(time.time() - t0, 1),
        "total_items": len(tasks),
        "total_parse_fail": sum(parse_fails.values()),
        "average_5": round(avg_5, 4),
        "dimensions": dims_summary,
    }

def main():
    BASE = Path("/mnt/storage/bench_data/CharacterBench/eval_data")
    OUT = Path("/mnt/storage/evals/bench_suite")

    print("=== Calibration on 390 orig_cal human-scored items ===", flush=True)
    cal = score_model_dir(BASE / "evaluation_data_zh_orig_cal", "orig_cal", concurrency=32)
    all_pred_norm, all_gold_norm = [], []
    all_pred_raw, all_gold_raw = [], []
    for k in DIMS_ORDER:
        d = cal["dimensions"][k]
        all_pred_norm.extend(d["norm5_scores"])
        all_gold_norm.extend([g / d["scale_max"] * 5.0 for g in d["gold_scores"]])
        all_pred_raw.extend(d["raw_scores"])
        all_gold_raw.extend(d["gold_scores"])
    rho_norm, p_norm = spearmanr(all_pred_norm, all_gold_norm)
    mae_norm = sum(abs(a - b) for a, b in zip(all_pred_norm, all_gold_norm)) / len(all_pred_norm)
    exact_raw = sum(1 for a, b in zip(all_pred_raw, all_gold_raw) if round(a) == round(b)) / len(all_pred_raw)
    cal_summary = {
        "n": len(all_pred_norm),
        "parse_fail": cal["total_parse_fail"],
        "judge_avg_5": cal["average_5"],
        "human_avg_5": round(sum(all_gold_norm) / len(all_gold_norm), 4),
        "spearman_rho": round(float(rho_norm), 4),
        "spearman_p": float(p_norm),
        "mae_5scale": round(mae_norm, 4),
        "exact_raw_agree": round(exact_raw, 4),
    }
    print("Calibration summary:", cal_summary, flush=True)

    print("=== Scoring model_v1 (3,250 items) ===", flush=True)
    res_v1 = score_model_dir(BASE / "evaluation_data_zh_model_v1", "model_v1", concurrency=32)
    (OUT / "characterbench_v1.json").write_text(json.dumps(res_v1, ensure_ascii=False), encoding="utf-8")
    print("v1 avg_5:", res_v1["average_5"], "parse_fail:", res_v1["total_parse_fail"], flush=True)

    print("=== Scoring model_v2_final (3,250 items) ===", flush=True)
    res_v2 = score_model_dir(BASE / "evaluation_data_zh_model_v2_final", "model_v2_final", concurrency=32)
    (OUT / "characterbench_v2_final.json").write_text(json.dumps(res_v2, ensure_ascii=False), encoding="utf-8")
    print("v2_final avg_5:", res_v2["average_5"], "parse_fail:", res_v2["total_parse_fail"], flush=True)

    comp = {
        "calibration": cal_summary,
        "v1_average_5": res_v1["average_5"],
        "v2_final_average_5": res_v2["average_5"],
        "dimensions": {},
    }
    all_diffs = []
    for k in DIMS_ORDER:
        d1 = res_v1["dimensions"][k]
        d2 = res_v2["dimensions"][k]
        diffs = [b - a for a, b in zip(d1["norm5_scores"], d2["norm5_scores"])]
        all_diffs.extend(diffs)
        n = len(diffs)
        mean_d = sum(diffs) / n
        sd = math.sqrt(max(1e-12, sum((x - mean_d) ** 2 for x in diffs) / max(1, n - 1)))
        t_val = mean_d / (sd / math.sqrt(n))
        p_val = math.erfc(abs(t_val) / math.sqrt(2.0))
        comp["dimensions"][k] = {
            "n": n, "scale_max": d1["scale_max"],
            "v1_5": d1["score_5"], "v2_final_5": d2["score_5"],
            "diff_5": round(mean_d, 4), "t": round(t_val, 3), "p": round(p_val, 5),
        }
    n_tot = len(all_diffs)
    md_tot = sum(all_diffs) / n_tot
    sd_tot = math.sqrt(max(1e-12, sum((x - md_tot) ** 2 for x in all_diffs) / (n_tot - 1)))
    t_tot = md_tot / (sd_tot / math.sqrt(n_tot))
    p_tot = math.erfc(abs(t_tot) / math.sqrt(2.0))
    comp["overall_paired"] = {"n": n_tot, "diff_5": round(md_tot, 4), "t": round(t_tot, 3), "p": round(p_tot, 5)}
    (OUT / "characterbench_compare.json").write_text(json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(comp, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
