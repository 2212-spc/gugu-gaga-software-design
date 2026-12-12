import json, statistics, sys, time, urllib.request
sys.path.insert(0, "/mnt/storage/project/code")
from common import EMOTIONS, build_messages

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1/chat/completions"
MODEL_NAME = sys.argv[2] if len(sys.argv) > 2 else "model_v2_final"
INPUT_PATH = "/root/participant/selfcheck/selfcheck_input.jsonl"
OUT_PATH = "/mnt/storage/evals/v2_final_ttft.json"

rows = [json.loads(l) for l in open(INPUT_PATH, encoding="utf-8")][:20]
first_tok_ms, reply_ttft_ms, total_ms = [], [], []

for idx, r in enumerate(rows):
    msgs = build_messages(r["id"], r["history"], EMOTIONS[:])
    payload = json.dumps({
        "model": MODEL_NAME,
        "messages": msgs,
        "temperature": 0.0,
        "max_tokens": 512,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "stop": ['"memory_refs":[]}'],
        "include_stop_str_in_output": True,
    }).encode("utf-8")
    req = urllib.request.Request(BASE_URL, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = None
    t_reply = None
    buf = ""
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except Exception:
                continue
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if not delta:
                continue
            now = (time.perf_counter() - t0) * 1000.0
            if t_first is None:
                t_first = now
            buf += delta
            if t_reply is None:
                marker = '"response_text":"'
                pos = buf.find(marker)
                if pos != -1 and len(buf) > pos + len(marker):
                    t_reply = now
    t_end = (time.perf_counter() - t0) * 1000.0
    if t_first is not None:
        first_tok_ms.append(t_first)
    if t_reply is not None:
        reply_ttft_ms.append(t_reply)
    total_ms.append(t_end)
    print(f"[{idx+1}/20] first_tok={t_first:.1f}ms, reply_ttft={t_reply or t_end:.1f}ms, total={t_end:.1f}ms", flush=True)

res = {
    "n": len(rows),
    "first_token_mean_ms": round(statistics.mean(first_tok_ms), 1),
    "first_token_p95_ms": round(sorted(first_tok_ms)[int(0.95 * len(first_tok_ms)) - 1], 1),
    "reply_ttft_mean_ms": round(statistics.mean(reply_ttft_ms), 1),
    "reply_ttft_median_ms": round(statistics.median(reply_ttft_ms), 1),
    "reply_ttft_p95_ms": round(sorted(reply_ttft_ms)[int(0.95 * len(reply_ttft_ms)) - 1], 1),
    "total_mean_ms": round(statistics.mean(total_ms), 1),
}
with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("TTFT_SUMMARY:", json.dumps(res, ensure_ascii=False))
