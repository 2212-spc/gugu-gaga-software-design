import argparse, glob, json, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

CB_ROOT = Path("/mnt/storage/bench_data/CharacterBench")
sys.path.insert(0, str(CB_ROOT))
from roleplay_prompt import Role_Play_PROMPT_ZH  # type: ignore

def norm_session_zh(session):
    messages = []
    for msg in session["dialogue"]:
        speaker = msg["speaker"]
        if speaker == "user":
            role = "user"
        elif speaker == "character":
            role = "assistant"
        else:
            if speaker == session["user_name"]:
                role = "user"
            elif speaker == session["character_name"]:
                role = "assistant"
            else:
                role = "assistant" if (messages and messages[-1]["role"] == "user") else "user"
        messages.append({"role": role, "content": msg["utterance"]})
    if messages and messages[-1]["role"] != "user":
        messages.pop()
    greeting = session.get("greeting", "")
    if greeting:
        if messages and messages[0]["role"] == "assistant":
            messages.insert(0, {"role": "user", "content": ""})
        messages.insert(0, {"role": "assistant", "content": greeting})
    if messages and messages[0]["role"] == "assistant":
        messages.insert(0, {"role": "user", "content": ""})
    return {
        "bot_profile": session["character_profile"],
        "user_profile": session.get("user_profile", "无"),
        "dialogue": "\n".join(f"{m['role']}: {m['content']}" for m in messages),
    }

def call_vllm(base_url: str, model: str, prompt: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是一个擅长角色扮演与自然中文对话的助手。请严格按要求输出 JSON 格式回复。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "repetition_penalty": 1.05,
        "max_tokens": 192,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as r:
        res = json.loads(r.read().decode("utf-8"))
    return (res["choices"][0]["message"]["content"] or "").strip()

def extract_reply(raw: str) -> str:
    t = re.sub(r"<think>.*?</think>\s*", "", raw or "", flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S | re.I).strip()
    try:
        obj = json.loads(t)
        if isinstance(obj, dict) and isinstance(obj.get("response"), str) and obj["response"].strip():
            return obj["response"].strip()
    except Exception:
        pass
    m = re.search(r'"(?:response|response_text)"\s*:\s*"((?:\\.|[^"\\])*)"', t, flags=re.S)
    if m:
        try:
            return json.loads('"' + m.group(1) + '"').strip()
        except Exception:
            return m.group(1).strip()
    return t

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--concurrency", type=int, default=48)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(glob.glob(str(CB_ROOT / "eval_data/raw_data/*.json")))

    loaded = {}
    unique_prompts = {}
    for fn in raw_files:
        name = Path(fn).name
        arr = json.load(open(fn, encoding="utf-8"))
        prompts_for_file = []
        for sess in arr:
            ns = norm_session_zh(sess)
            p = Role_Play_PROMPT_ZH.format(
                character_profile=ns["bot_profile"],
                user_profile=ns["user_profile"],
                dialogue=ns["dialogue"],
            )
            prompts_for_file.append(p)
            if p not in unique_prompts:
                unique_prompts[p] = None
        loaded[name] = (arr, prompts_for_file)

    total_items = sum(len(v[0]) for v in loaded.values())
    print(f"[{args.model}] {len(raw_files)} files, {total_items} items, {len(unique_prompts)} unique prompts", flush=True)

    done = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(call_vllm, args.base_url, args.model, p): p for p in unique_prompts}
        for f in as_completed(futs):
            p = futs[f]
            raw = f.result()
            unique_prompts[p] = extract_reply(raw)
            done += 1
            if done % 400 == 0 or done == len(unique_prompts):
                print(f"  [{args.model}] {done}/{len(unique_prompts)} prompts ({time.time()-t0:.1f}s)", flush=True)

    empty_cnt = 0
    for name, (arr, plist) in loaded.items():
        for sess, p in zip(arr, plist):
            rep = unique_prompts[p] or "嗯。"
            if not unique_prompts[p]:
                empty_cnt += 1
            sess["response_zh"] = rep
        (out_dir / name).write_text(json.dumps(arr, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.model}] Saved {len(loaded)} files to {out_dir} in {time.time()-t0:.1f}s (empty_fallback={empty_cnt})")

if __name__ == "__main__":
    main()
