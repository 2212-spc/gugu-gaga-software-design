import argparse, csv, json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, "/mnt/storage/bench_data/Multi-IF")
import metrics  # type: ignore

SYS = "你是一个严格遵循指令的中文助手。请仔细满足用户每一轮提出的所有格式、长度、关键词、语言与标点要求。"

def call_vllm(base_url: str, model: str, messages: list[dict[str, str]]) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "repetition_penalty": 1.05,
        "max_tokens": 1024,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read().decode("utf-8"))
    txt = res["choices"][0]["message"]["content"] or ""
    return re.sub(r"<think>.*?</think>\s*", "", txt, flags=re.S).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    with open("/mnt/storage/bench_data/multiIF_20241018.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if str(r.get("language", "")).lower() == "chinese"]

    def run_conv(r):
        msgs = [{"role": "system", "content": SYS}]
        turn_res = {}
        for t in ("1", "2", "3"):
            p_obj = json.loads(r[f"turn_{t}_prompt"])
            msgs.append({"role": "user", "content": p_obj["content"]})
            rep = call_vllm(args.base_url, args.model, msgs)
            msgs.append({"role": "assistant", "content": rep})
            item = {
                "instruction_id_list": json.loads(r[f"turn_{t}_instruction_id_list"]),
                "kwargs": [json.loads(k) for k in json.loads(r[f"turn_{t}_kwargs"])],
                "prompt": p_obj["content"],
                "response": rep,
            }
            s_out = metrics.gen_acc_strict(item)["follow_instruction_list"]
            l_out = metrics.gen_acc_loose(item)["follow_instruction_list"]
            turn_res[t] = {
                "strict_prompt": 1 if all(s_out) else 0,
                "loose_prompt": 1 if all(l_out) else 0,
                "strict_inst_ok": sum(1 for x in s_out if x),
                "loose_inst_ok": sum(1 for x in l_out if x),
                "inst_total": len(s_out),
            }
        return r["key"], turn_res

    all_res = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(run_conv, r) for r in rows]
        for f in as_completed(futs):
            all_res.append(f.result())
            done += 1
            if done % 100 == 0:
                print(f"Multi-IF progress: {done}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)

    n = len(all_res)
    turns_summary = {}
    for t in ("1", "2", "3"):
        sp = sum(x[1][t]["strict_prompt"] for x in all_res)
        lp = sum(x[1][t]["loose_prompt"] for x in all_res)
        si = sum(x[1][t]["strict_inst_ok"] for x in all_res)
        li = sum(x[1][t]["loose_inst_ok"] for x in all_res)
        it = sum(x[1][t]["inst_total"] for x in all_res)
        turns_summary[f"turn_{t}"] = {
            "n": n,
            "strict_prompt_ok": sp,
            "strict_prompt_acc": round(sp / n, 4),
            "loose_prompt_ok": lp,
            "loose_prompt_acc": round(lp / n, 4),
            "strict_inst_acc": round(si / max(1, it), 4),
            "loose_inst_acc": round(li / max(1, it), 4),
        }

    summary = {
        "model": args.model,
        "elapsed_s": round(time.time() - t0, 1),
        "n_conversations": n,
        "turns": turns_summary,
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
