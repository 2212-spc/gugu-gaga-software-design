#!/usr/bin/env python3
"""Run local Transformers or OpenAI-compatible inference and timing in one pass.

Public CLI contract: python run_inference.py TEST_FILE RESULT_DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "inference_config.json"
EMOTIONS = {
    "joy", "gratitude", "relaxed", "care", "pride", "neutral", "surprise",
    "mixed", "sadness", "loneliness", "anxiety", "anger", "fear", "disgust",
    "shame", "helplessness",
}
PROFILE_LABELS = {
    "personality_traits": {"extroverted", "introverted", "open", "conservative", "high_conscientiousness", "casual", "agreeable", "assertive", "emotionally_stable", "sensitive"},
    "interests": {"study_exam", "programming_technology", "reading_writing", "film_animation", "music", "games", "sports_fitness", "travel_outdoor", "pets", "social", "career_development", "art_design"},
    "style": {"brief", "detailed", "colloquial", "formal", "direct", "indirect", "humorous", "rational", "high_emotional_expression", "low_emotional_expression", "emoji_user"},
}
MEMORY_RE = re.compile(r"^mem_[0-9]{6}$")
# team addition: used only if the reply field itself is missing from a truncated output
FALLBACK_REPLY = "听起来这件事让你挺不好受的，我在这儿陪着你。你愿意多说一点现在最让你在意的是什么吗？"
SYSTEM_PROMPT = """你正在参加数字情感陪伴比赛。根据截止到最新用户消息的对话历史，完成下一轮 Assistant 回复预测。

只输出一个 JSON object，不要输出 Markdown 或解释。object 必须且只能包含：
- response_text: 非空中文回复，应自然、贴合上下文和用户偏好；
- emotion_label: 最新用户消息的情绪，只能从 {emotions} 中选择；
- user_profile: object，包含 personality_traits、interests、style 三个字符串数组；
- memory_refs: 固定输出 []，因为测试集没有公开 memory bank。

画像标签只能使用以下枚举；没有充分证据时宁可输出空数组：
personality_traits: {personality}
interests: {interests}
style: {styles}
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地模型单轮推理并计时")
    parser.add_argument("test_file", type=Path, help="具体测试 JSONL 文件")
    parser.add_argument("result_dir", type=Path, help="结果输出目录")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: JSON 解析失败: {exc.msg}") from exc
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not isinstance(row.get("history"), list):
                raise ValueError(f"{path}:{number}: 必须包含字符串 id 和数组 history")
            rows.append(row)
    if not rows:
        raise ValueError(f"测试文件为空: {path}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("测试文件包含重复 id")
    return rows


def validate_test_file(test_file: Path) -> Path:
    if not test_file.is_file():
        raise ValueError(f"测试文件不存在或不是文件: {test_file}")
    if test_file.suffix.lower() != ".jsonl":
        raise ValueError(f"测试文件必须使用 .jsonl 扩展名: {test_file}")
    return test_file


def prepare_result_dir(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise ValueError(f"结果路径已存在但不是目录: {path}")
    path.mkdir(parents=True, exist_ok=True)


def load_config() -> dict[str, Any]:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    environment_overrides = {
        "EVALUATION_BACKEND": "backend",
        "EVALUATION_BASE_URL": "base_url",
        "EVALUATION_API_MODEL": "api_model",
        "EVALUATION_API_KEY": "api_key",
    }
    for environment_name, config_name in environment_overrides.items():
        if environment_name in os.environ and (
            config_name == "api_key" or os.environ[environment_name]
        ):
            config[config_name] = os.environ[environment_name]
    if os.environ.get("EVALUATION_MODEL_PATH"):
        config["model_path"] = os.environ["EVALUATION_MODEL_PATH"]
    if os.environ.get("EVALUATION_HARDWARE_LABEL"):
        config["hardware_label"] = os.environ["EVALUATION_HARDWARE_LABEL"]
    config.setdefault("backend", "transformers")
    required = {"backend", "generation", "performance_rounds", "hardware_label"}
    if not required <= set(config):
        raise ValueError(f"推理配置缺少字段: {sorted(required - set(config))}")
    if config["backend"] not in {"transformers", "openai_compatible"}:
        raise ValueError("backend 必须为 transformers 或 openai_compatible")
    if config["backend"] == "transformers" and not config.get("model_path"):
        raise ValueError("transformers 模式必须配置 model_path")
    if config["backend"] == "openai_compatible":
        missing = [name for name in ("base_url", "api_model") if not config.get(name)]
        if missing:
            raise ValueError(f"openai_compatible 模式缺少字段: {missing}")
        api_endpoint(config["base_url"])
        timeout = config.get("request_timeout_seconds", 600)
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("request_timeout_seconds 必须为正数")
        if not isinstance(config.get("api_options", {}), dict):
            raise ValueError("api_options 必须为 JSON object")
    if not isinstance(config["performance_rounds"], int) or config["performance_rounds"] <= 0:
        raise ValueError("performance_rounds 必须为正整数")
    return config


def model_path(config: dict[str, Any]) -> Path:
    path = Path(config["model_path"])
    resolved = path if path.is_absolute() else ROOT / path
    if not resolved.exists():
        raise FileNotFoundError(f"本地模型目录不存在: {resolved}")
    return resolved.resolve()


def api_endpoint(base_url: str) -> str:
    if not isinstance(base_url, str):
        raise ValueError("base_url 必须为字符串")
    normalized = base_url.rstrip("/")
    parsed = urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"base_url 必须是有效的 HTTP(S) URL: {base_url}")
    if normalized.endswith("/chat/completions"):
        return normalized
    return normalized + "/chat/completions"


def api_generation_options(generation: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "temperature", "top_p", "stop", "seed", "frequency_penalty",
        "presence_penalty", "min_p", "top_k",
    }
    options = {name: value for name, value in generation.items() if name in allowed}
    if "max_new_tokens" in generation:
        options["max_tokens"] = generation["max_new_tokens"]
    elif "max_tokens" in generation:
        options["max_tokens"] = generation["max_tokens"]
    if generation.get("do_sample") is False:
        options["temperature"] = 0
    return options


def response_content(payload: Any) -> str:
    try:
        choice = payload["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("API 响应缺少 choices[0].message.content") from exc
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        if parts:
            return "".join(parts)
    raise ValueError("API 响应的 message.content 必须为字符串或文本片段数组")


def _looping(text: str, window: int = 20, repeats: int = 4, min_len: int = 160) -> bool:
    """True if the last `window` characters already occurred >= `repeats` times (overlaps allowed),
    i.e. the generation has entered a degenerate repetition loop."""
    if len(text) < min_len:
        return False
    tail = text[-window:]
    if len(set(tail)) <= 2:
        # runs of one or two characters (哈哈哈…, ～～～, ----) only count as a loop when very long
        return len(text) - len(text.rstrip(tail[-1])) >= 80 or text.endswith(tail[-2:] * 40)
    count, start = 0, 0
    while True:
        i = text.find(tail, start)
        if i < 0:
            return False
        count += 1
        if count >= repeats:
            return True
        start = i + 1


def request_chat_completion_guarded(
    config: dict[str, Any],
    messages: list[dict[str, str]],
    generation: dict[str, Any],
) -> str:
    """Team addition: streaming request that aborts a degenerate repetition loop early.
    Closing the connection makes vLLM abort the request, so a runaway no longer costs
    max_tokens of decoding time; the partial output is parsed by the truncation-safe parser."""
    api_options = dict(config.get("api_options", {}))
    payload = {"model": config["api_model"], "messages": messages, **api_generation_options(generation), **api_options, "stream": True}
    headers = {"Content-Type": "application/json"}
    if config.get("api_key"):
        headers["Authorization"] = f"Bearer {config['api_key']}"
    request = urllib.request.Request(api_endpoint(config["base_url"]), data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
    pieces: list[str] = []
    text = ""
    check_every = int(config.get("decoding", {}).get("loop_check_every", 8))
    n = 0
    response = urllib.request.urlopen(request, timeout=float(config.get("request_timeout_seconds", 600)))
    try:
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
                delta = chunk["choices"][0].get("delta", {}).get("content") or ""
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            if delta:
                pieces.append(delta)
                n += 1
                if n % check_every == 0:
                    text = "".join(pieces)
                    if _looping(text):
                        break
    finally:
        response.close()
    return "".join(pieces)


def request_chat_completion(
    config: dict[str, Any],
    messages: list[dict[str, str]],
    generation: dict[str, Any],
    extra: dict[str, Any] | None = None,
    all_choices: bool = False,
) -> Any:
    reserved = {"model", "messages"}
    api_options = dict(config.get("api_options", {}))
    if reserved & set(api_options):
        raise ValueError(f"api_options 不得覆盖字段: {sorted(reserved & set(api_options))}")
    payload = {
        "model": config["api_model"],
        "messages": messages,
        **api_generation_options(generation),
        **api_options,
        **(extra or {}),
    }
    headers = {"Content-Type": "application/json"}
    api_key = config.get("api_key", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        api_endpoint(config["base_url"]),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(
            request,
            timeout=float(config.get("request_timeout_seconds", 600)),
        ) as response:
            raw_response = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"API 请求失败: HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接本地 Base URL: {exc.reason}") from exc
    try:
        payload_out = json.loads(raw_response)
        if all_choices:
            return [response_content({"choices": [c]}) for c in payload_out["choices"]]
        if (extra or {}).get("logprobs"):
            lp = ((payload_out.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
            return response_content(payload_out), lp
        return response_content(payload_out)
    except json.JSONDecodeError as exc:
        raise ValueError("API 响应不是有效 JSON") from exc


def conversation_text(sample: dict[str, Any]) -> str:
    rendered = []
    for turn in sample["history"]:
        if not isinstance(turn, dict) or turn.get("role") not in {"user", "assistant"} or not isinstance(turn.get("content"), str):
            raise ValueError(f"样本 {sample['id']} 的 history 格式无效")
        rendered.append(f"{turn['role']}: {turn['content']}")
    return "样本 ID: " + sample["id"] + "\n对话历史:\n" + "\n".join(rendered)


def extract_object(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    candidate = fenced.group(1) if fenced else text
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", candidate):
        try:
            value, _ = decoder.raw_decode(candidate[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("模型输出中没有可解析的 JSON object")



def trim_repetition(text: str, min_repeats: int = 3) -> str:
    """Cut a degenerate repetition loop (used only on outputs that were truncated by max_tokens).
    Sentence level first (split on newline / 。！？), then a periodic-suffix check."""
    if not text:
        return text
    parts = re.split(r"(?<=[\n。！？!?])", text)
    seen = {}
    out = []
    for p in parts:
        key = p.strip()
        if len(key) >= 4:
            seen[key] = seen.get(key, 0) + 1
            if seen[key] >= 2:
                break
        out.append(p)
    cut = "".join(out)
    # periodic suffix (e.g. "ABCABCABC..." without sentence punctuation)
    s = cut
    n = len(s)
    for period in range(2, min(200, n // min_repeats) + 1):
        unit = s[n - period:]
        if not any(ch.isalnum() for ch in unit):
            continue
        k = 1
        while n - (k + 1) * period >= 0 and s[n - (k + 1) * period: n - k * period] == unit:
            k += 1
        if k >= min_repeats:
            s = s[: n - (k - 1) * period]
            break
    return s.rstrip()


def recover_response_text(text: str) -> str:
    """Preserve useful model text when its surrounding JSON is malformed."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    match = re.search(
        r'"response_text"\s*:\s*"((?:\\.|[^"\\])*)',
        cleaned,
        flags=re.S,
    )
    if match:
        try:
            recovered = json.loads(f'"{match.group(1)}"')
            if isinstance(recovered, str):
                return recovered.strip()
        except json.JSONDecodeError:
            pass
    return cleaned


def normalize_prediction(sample_id: str, raw: dict[str, Any]) -> dict[str, Any]:
    response = raw.get("response_text")
    emotion = raw.get("emotion_label")
    profile = raw.get("user_profile")
    memories = raw.get("memory_refs")
    clean_response = response.strip() if isinstance(response, str) else ""
    clean_emotion = emotion if isinstance(emotion, str) and emotion in EMOTIONS else ""
    profile = profile if isinstance(profile, dict) else {}
    clean_profile: dict[str, list[str]] = {}
    for name, allowed in PROFILE_LABELS.items():
        values = profile.get(name)
        valid = (
            isinstance(values, list)
            and all(isinstance(value, str) for value in values)
            and len(values) == len(set(values))
            and set(values) <= allowed
        )
        clean_profile[name] = values if valid else []
    valid_memories = (
        isinstance(memories, list)
        and all(isinstance(value, str) and MEMORY_RE.fullmatch(value) for value in memories)
        and len(memories) == len(set(memories))
    )
    return {
        "id": sample_id,
        "response_text": clean_response,
        "emotion_label": clean_emotion,
        "user_profile": clean_profile,
        "memory_refs": memories if valid_memories else [],
    }


def parse_prediction(sample_id: str, decoded: str) -> tuple[dict[str, Any], bool]:
    try:
        raw_prediction = extract_object(decoded)
        if "response_text" not in raw_prediction or "emotion_label" not in raw_prediction:
            # team fix: a truncated output can make extract_object return an inner
            # object (e.g. the user_profile dict); treat it as a parse failure.
            raise ValueError("inner object only")
        parse_failed = False
    except ValueError:
        raw_prediction = {
            "response_text": recover_response_text(decoded),
            "emotion_label": "",
            "user_profile": {},
            "memory_refs": [],
        }
        if '"response_text"' not in decoded and decoded.lstrip().startswith("{"):
            raw_prediction["response_text"] = FALLBACK_REPLY
        raw_prediction["response_text"] = trim_repetition(raw_prediction["response_text"]) or FALLBACK_REPLY
        # team addition: the model emits labels first, so even if the reply is cut
        # off (e.g. max_tokens) the label fields are complete and can be recovered.
        emo = re.search(r'"emotion_label"\s*:\s*"([a-z_]+)"', decoded)
        if emo:
            raw_prediction["emotion_label"] = emo.group(1)
        prof = re.search(r'"user_profile"\s*:\s*(\{[^{}]*\})', decoded)
        if prof:
            try:
                raw_prediction["user_profile"] = json.loads(prof.group(1))
            except json.JSONDecodeError:
                pass
        parse_failed = True
    prediction = normalize_prediction(sample_id, raw_prediction)
    if not prediction["response_text"]:
        prediction["response_text"] = FALLBACK_REPLY
    return prediction, parse_failed


def synchronize(torch_module: Any) -> None:
    if torch_module.cuda.is_available():
        torch_module.cuda.synchronize()


def percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Field-wise Bayes decoding (team addition).  Each output field is decided by
# the rule that is optimal for its own metric:  emotion -> mode (0/1 acc),
# profile dims -> mode of sets (exact-set acc), reply -> MBR candidate that
# maximises expected char-level ROUGE-L against the other candidates.
# Enabled only when configs/inference_config.json has decoding.mode=fieldwise_mbr.
# ---------------------------------------------------------------------------
def _lcs(a: str, b: str) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else (prev[j] if prev[j] > cur[j - 1] else cur[j - 1])
        prev = cur
    return prev[-1]


def _rouge_l(a: str, b: str) -> float:
    m = _lcs(a, b)
    if not m:
        return 0.0
    p, r = m / len(a), m / len(b)
    return 2 * p * r / (p + r)


# ---------------------------------------------------------------------------
# Profile decision calibration (team addition).  The profile metric is an
# exact-set accuracy, whose Bayes-optimal decision is the joint mode; an empty
# set is the single most frequent answer.  We read the probability that the
# model opens a NON-empty list for each dimension (top-k logprobs at the token
# right after the dimension key) and fall back to [] when it is below a
# per-dimension threshold that was tuned on held-out validation data.
# ---------------------------------------------------------------------------
def nonempty_probs(logprob_content: list[dict[str, Any]]) -> dict[str, float]:
    import math
    text = ""
    found: dict[str, float] = {}
    anchors = {"personality_traits": "personality_traits", "interests": "interests", "style": "style"}
    pending: str | None = None
    for item in logprob_content:
        token = item.get("token", "")
        if pending is not None:
            alts = item.get("top_logprobs") or [{"token": token, "logprob": item.get("logprob", 0.0)}]
            total = sum(math.exp(a.get("logprob", -1e9)) for a in alts)
            ne = sum(math.exp(a.get("logprob", -1e9)) for a in alts if a.get("token", "").startswith('":["') or a.get("token", "") == '["')
            found[pending] = ne / total if total > 0 else 1.0
            pending = None
        text += token
        if '"user_profile"' in text and '"response_text"' not in text:
            for dim, anchor in anchors.items():
                if dim not in found and text.endswith(anchor):
                    pending = dim
        if len(found) == 3 or '"response_text"' in text:
            break
    return found


def calibrate_profile(prediction: dict[str, Any], logprob_content: list[dict[str, Any]], taus: dict[str, float]) -> dict[str, Any]:
    probs = nonempty_probs(logprob_content)
    for dim, tau in taus.items():
        if prediction["user_profile"].get(dim) and dim in probs and probs[dim] < tau:
            prediction["user_profile"][dim] = []
    return prediction


def _chrf(a: str, b: str, order: int = 4) -> float:
    from collections import Counter
    if not a or not b:
        return 0.0
    ps, rs = [], []
    for n in range(1, order + 1):
        an = Counter(a[i:i + n] for i in range(len(a) - n + 1))
        bn = Counter(b[i:i + n] for i in range(len(b) - n + 1))
        m = sum(min(c, bn[g]) for g, c in an.items())
        ps.append(m / max(1, sum(an.values()))); rs.append(m / max(1, sum(bn.values())))
    p, r = sum(ps) / order, sum(rs) / order
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def fieldwise_decide(sample_id: str, texts: list[str], util: str = "chrf") -> tuple[dict[str, Any], bool]:
    from collections import Counter
    parsed = [parse_prediction(sample_id, t) for t in texts]
    greedy, greedy_failed = parsed[0]
    pool = [p for p, failed in parsed if not failed and p["response_text"] and p["emotion_label"]]
    if greedy_failed or len(pool) < 2:
        return greedy, greedy_failed
    out = dict(greedy)
    votes = Counter(p["emotion_label"] for p in pool)
    top = max(votes.values())
    winners = [e for e, v in votes.items() if v == top]
    out["emotion_label"] = greedy["emotion_label"] if greedy["emotion_label"] in winners else winners[0]
    prof = {}
    for dim in ("personality_traits", "interests", "style"):
        sets = Counter(tuple(sorted(p["user_profile"][dim])) for p in pool)
        top = max(sets.values())
        winners = [k for k, v in sets.items() if v == top]
        g = tuple(sorted(greedy["user_profile"][dim]))
        prof[dim] = list(g if g in winners else winners[0])
    out["user_profile"] = prof
    replies = [p["response_text"] for p in pool]
    sim = _rouge_l if util == "rougeL" else _chrf
    scores = [sum(sim(h, replies[j]) for j in range(len(replies)) if j != i) for i, h in enumerate(replies)]
    out["response_text"] = replies[max(range(len(replies)), key=lambda i: scores[i])]
    return out, False


def _request_with_mode(config: dict[str, Any], messages: list[dict[str, str]], generation: dict[str, Any], decoding: dict[str, Any]) -> Any:
    """Team addition: dispatch one sample's request according to configs['decoding'].
    Returns a string (greedy), a list of strings (field-wise MBR) or (string, logprobs) (profile calibration)."""
    if decoding.get("mode") == "fieldwise_mbr":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool_exec:
            f_greedy = pool_exec.submit(request_chat_completion, config, messages, generation)
            f_samples = pool_exec.submit(
                request_chat_completion, config, messages, generation,
                {"n": int(decoding.get("n", 6)), "temperature": float(decoding.get("temperature", 0.7)),
                 "top_p": float(decoding.get("top_p", 0.95)), "seed": int(decoding.get("seed", 1))},
                True,
            )
            return [f_greedy.result()] + list(f_samples.result())
    if decoding.get("profile_taus"):  # needs logprobs -> non-streaming request (loop guard not applied)
        return request_chat_completion(config, messages, generation, {"logprobs": True, "top_logprobs": 5})
    if decoding.get("loop_guard"):
        return request_chat_completion_guarded(config, messages, generation)
    return request_chat_completion(config, messages, generation)


def main() -> None:
    args = parse_args()
    test_file = validate_test_file(args.test_file.resolve())
    result_dir = args.result_dir.resolve()
    prepare_result_dir(result_dir)
    config = load_config()
    backend = config["backend"]
    backend_report: dict[str, Any]

    if backend == "transformers":
        local_model = model_path(config)
        try:
            import torch
            from transformers import (
                AutoConfig,
                AutoModelForCausalLM,
                AutoModelForImageTextToText,
                AutoTokenizer,
            )
            from transformers.models.auto.modeling_auto import (
                MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES,
            )
        except ImportError as exc:
            raise RuntimeError("请先安装 participant/requirements.txt") from exc

        trust_remote_code = bool(config.get("trust_remote_code", False))
        model_config = AutoConfig.from_pretrained(
            local_model,
            trust_remote_code=trust_remote_code,
            local_files_only=True,
        )
        model_loader = (
            AutoModelForImageTextToText
            if model_config.model_type in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
            else AutoModelForCausalLM
        )
        tokenizer = AutoTokenizer.from_pretrained(local_model, trust_remote_code=trust_remote_code, local_files_only=True)
        model = model_loader.from_pretrained(
            local_model,
            trust_remote_code=trust_remote_code,
            local_files_only=True,
            device_map=config.get("device_map", "auto"),
            torch_dtype=config.get("torch_dtype", "auto"),
        )
        model.eval()
        backend_report = {
            "version": "transformers_inference_v2",
            "timing_scope": "tokenize+generate+decode+parse+validate; model loading excluded",
            "model_path_name": local_model.name,
            "model_type": model_config.model_type,
            "model_loader": model_loader.__name__,
        }
    else:
        backend_report = {
            "version": "openai_compatible_inference_v2",
            "timing_scope": "HTTP request+server inference+response decode+parse+validate; server startup excluded",
            "api_model": config["api_model"],
            "base_url": config["base_url"],
        }

    samples = read_jsonl(test_file)
    submission_path = result_dir / "submission.jsonl"
    submission_path.write_text("", encoding="utf-8")
    latencies: list[float] = []
    predictions: list[dict[str, Any]] = []
    parse_failure_ids: list[str] = []
    request_failures = 0
    generation = dict(config["generation"])

    system_prompt = SYSTEM_PROMPT.format(
        emotions=", ".join(EMOTIONS),
        personality=", ".join(sorted(PROFILE_LABELS["personality_traits"])),
        interests=", ".join(sorted(PROFILE_LABELS["interests"])),
        styles=", ".join(sorted(PROFILE_LABELS["style"])),
    )

    for index, sample in enumerate(samples, 1):
        logprob_content: list[dict[str, Any]] = []
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": conversation_text(sample)}]
        if backend == "transformers":
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            synchronize(torch)
            started = time.perf_counter()
            inputs = tokenizer(prompt, return_tensors="pt")
            input_device = next(model.parameters()).device
            inputs = {name: tensor.to(input_device) for name, tensor in inputs.items()}
            with torch.inference_mode():
                output_ids = model.generate(**inputs, **generation)
            generated = output_ids[0, inputs["input_ids"].shape[1]:]
            decoded = tokenizer.decode(generated, skip_special_tokens=True)
        else:
            started = time.perf_counter()
            decoding = config.get("decoding", {})
            decoded = None
            for attempt in range(2):
                try:
                    decoded = _request_with_mode(config, messages, generation, decoding)
                    break
                except Exception as exc:  # team addition: one bad request must not abort the whole run
                    print(f"[warn] request failed for {sample['id']} (attempt {attempt + 1}): {exc}", flush=True)
            if decoded is None:
                request_failures += 1
                decoded = ""
            if isinstance(decoded, tuple):
                decoded, logprob_content = decoded
        if isinstance(decoded, list):
            prediction, parse_failed = fieldwise_decide(sample["id"], decoded, config.get("decoding", {}).get("mbr_util", "chrf"))
        else:
            prediction, parse_failed = parse_prediction(sample["id"], decoded)
        if backend != "transformers" and config.get("decoding", {}).get("profile_taus") and logprob_content:
            prediction = calibrate_profile(prediction, logprob_content, config["decoding"]["profile_taus"])
        if parse_failed:
            parse_failure_ids.append(sample["id"])
        if backend == "transformers":
            synchronize(torch)
        elapsed_ms = (time.perf_counter() - started) * 1000
        if index <= config["performance_rounds"]:
            latencies.append(elapsed_ms)
        predictions.append(prediction)
        with submission_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(prediction, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(f"[{index}/{len(samples)}] {sample['id']}: {elapsed_ms:.3f} ms", flush=True)

    report = {
        **backend_report,
        "backend": backend,
        "complete": len(latencies) == config["performance_rounds"],
        "required_rounds": config["performance_rounds"],
        "rounds": len(latencies),
        "average_latency_ms": round(statistics.fmean(latencies), 6),
        "median_latency_ms": round(statistics.median(latencies), 6),
        "p95_latency_ms": round(percentile95(latencies), 6),
        "min_latency_ms": round(min(latencies), 6),
        "max_latency_ms": round(max(latencies), 6),
        "latencies_ms": [round(value, 6) for value in latencies],
        "hardware_label": config["hardware_label"],
        "test_file_sha256": sha256(test_file),
        "submission_sha256": sha256(submission_path),
        "samples": len(predictions),
        "parse_failure_count": len(parse_failure_ids),
        "parse_failure_ids": parse_failure_ids,
    }
    report["request_failure_count"] = request_failures
    (result_dir / "performance_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # team addition: a run where most outputs are unparseable (e.g. a broken quantised kernel) should be
    # reported as FAILED (non-zero exit) instead of silently replacing a previous good submission.
    bad = len(parse_failure_ids)  # request failures are also recorded as parse failures
    if len(samples) >= 20 and bad >= 0.5 * len(samples):
        print(f"ERROR: {bad}/{len(samples)} samples failed to produce a parseable prediction; treating run as failed")
        raise SystemExit(1)
    print(f"PASS: {submission_path}")
    print(f"PASS: {result_dir / 'performance_report.json'}")


if __name__ == "__main__":
    main()
