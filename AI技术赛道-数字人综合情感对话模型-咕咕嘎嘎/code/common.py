"""Shared task contract for training / inference (emotion companion competition).

Design notes (see report):
- The official run_inference.py builds the emotion list from a Python *set*, so its
  order changes with the per-process hash seed.  We therefore train with a random
  permutation of the emotion list per sample => the model is invariant to it.
- The official prompt contains "样本 ID: <id>".  Training ids are re-written to a
  test-like pattern with a random conversation number so that ids carry no
  memorisable signal (only the real turn index t<N> is kept).
- Target JSON is emitted *labels first* (emotion, profile, then reply).  With the
  official order (reply first) the label tokens are trained with the GOLD reply in
  context, which often names the emotion -> shortcut learning / exposure bias.
"""
from __future__ import annotations

import json
import random
import re
from typing import Any

EMOTIONS = ["joy", "gratitude", "relaxed", "care", "pride", "neutral", "surprise",
            "mixed", "sadness", "loneliness", "anxiety", "anger", "fear", "disgust",
            "shame", "helplessness"]
PROFILE_LABELS = {
    "personality_traits": ["extroverted", "introverted", "open", "conservative", "high_conscientiousness", "casual", "agreeable", "assertive", "emotionally_stable", "sensitive"],
    "interests": ["study_exam", "programming_technology", "reading_writing", "film_animation", "music", "games", "sports_fitness", "travel_outdoor", "pets", "social", "career_development", "art_design"],
    "style": ["brief", "detailed", "colloquial", "formal", "direct", "indirect", "humorous", "rational", "high_emotional_expression", "low_emotional_expression", "emoji_user"],
}
DIMS = ["personality_traits", "interests", "style"]

# verbatim copy of the official template (participant/run_inference.py)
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


def system_prompt(emotion_order: list[str] | None = None) -> str:
    emos = emotion_order if emotion_order is not None else EMOTIONS
    return SYSTEM_PROMPT.format(
        emotions=", ".join(emos),
        personality=", ".join(sorted(PROFILE_LABELS["personality_traits"])),
        interests=", ".join(sorted(PROFILE_LABELS["interests"])),
        styles=", ".join(sorted(PROFILE_LABELS["style"])),
    )


def clean_assistant(text: str) -> str:
    t = text.strip()
    while True:
        m = re.match(r"<think>.*?</think>\s*", t, flags=re.S | re.I) or re.match(r"</think>\s*", t, flags=re.I)
        if not m:
            return t
        t = t[m.end():].lstrip()


def conversation_text(sample_id: str, history: list[dict[str, Any]]) -> str:
    rendered = [f"{t['role']}: {t['content']}" for t in history]
    return "样本 ID: " + sample_id + "\n对话历史:\n" + "\n".join(rendered)


def build_messages(sample_id: str, history, emotion_order=None):
    return [{"role": "system", "content": system_prompt(emotion_order)},
            {"role": "user", "content": conversation_text(sample_id, history)}]


def target_obj(emotion: str, profile: dict, response: str, order: str = "labels_first") -> dict:
    prof = {d: [x for x in PROFILE_LABELS[d] if x in set(profile.get(d, []))] for d in DIMS}
    if order == "labels_first":
        return {"emotion_label": emotion, "user_profile": prof, "response_text": response, "memory_refs": []}
    return {"response_text": response, "emotion_label": emotion, "user_profile": prof, "memory_refs": []}


def target_text(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def random_test_id(rng: random.Random, turn: int) -> str:
    prefix = rng.choice(["test", "test1", "test2", "test3"])
    return f"{prefix}_{rng.randint(1, 999999):06d}_t{turn}"


def extract_object(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    cand = fenced.group(1) if fenced else text
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", cand):
        try:
            v, _ = dec.raw_decode(cand[m.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(v, dict):
            return v
    return None


def normalize(raw: dict | None) -> dict:
    raw = raw or {}
    resp = raw.get("response_text"); emo = raw.get("emotion_label"); prof = raw.get("user_profile")
    out = {"response_text": resp.strip() if isinstance(resp, str) else "",
           "emotion_label": emo if emo in EMOTIONS else "",
           "user_profile": {}, "memory_refs": []}
    prof = prof if isinstance(prof, dict) else {}
    for d in DIMS:
        v = prof.get(d)
        ok = isinstance(v, list) and all(isinstance(x, str) for x in v) and len(v) == len(set(v)) and set(v) <= set(PROFILE_LABELS[d])
        out["user_profile"][d] = v if ok else []
    return out


def recover_partial(text: str) -> dict:
    """Mirror of the deployed fallback: recover labels (and reply prefix) from truncated JSON."""
    out = {"response_text": "", "emotion_label": "", "user_profile": {}, "memory_refs": []}
    m = re.search(r'"response_text"\s*:\s*"((?:\\.|[^"\\])*)', text, flags=re.S)
    if m:
        try:
            out["response_text"] = json.loads('"' + m.group(1) + '"').strip()
        except json.JSONDecodeError:
            out["response_text"] = m.group(1)
    out["response_text"] = trim_repetition(out["response_text"])
    e = re.search(r'"emotion_label"\s*:\s*"([a-z_]+)"', text)
    if e:
        out["emotion_label"] = e.group(1)
    p = re.search(r'"user_profile"\s*:\s*(\{[^{}]*\})', text)
    if p:
        try:
            out["user_profile"] = json.loads(p.group(1))
        except json.JSONDecodeError:
            pass
    return out
import re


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
        k = 1
        while n - (k + 1) * period >= 0 and s[n - (k + 1) * period: n - k * period] == unit:
            k += 1
        if k >= min_repeats:
            s = s[: n - (k - 1) * period]
            break
    return s.rstrip()


def output_schema(max_items: int = 3) -> dict:
    """JSON schema for guided decoding (labels-first order, enums, bounded lists)."""
    arr = lambda labels: {"type": "array", "items": {"type": "string", "enum": labels}, "maxItems": max_items}
    return {
        "type": "object",
        "properties": {
            "emotion_label": {"type": "string", "enum": EMOTIONS},
            "user_profile": {
                "type": "object",
                "properties": {d: arr(PROFILE_LABELS[d]) for d in DIMS},
                "required": DIMS, "additionalProperties": False,
            },
            "response_text": {"type": "string"},
            "memory_refs": {"type": "array", "items": {"type": "string"}, "maxItems": 0},
        },
        "required": ["emotion_label", "user_profile", "response_text", "memory_refs"],
        "additionalProperties": False,
    }
