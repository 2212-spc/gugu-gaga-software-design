"""Layer 1: Engine (vLLM TP2+FP8 SSE client + stateful labels-first JSON stream parser)."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any, AsyncGenerator

import httpx

sys.path.insert(0, "/mnt/storage/project/code")
from common import DIMS, EMOTIONS, PROFILE_LABELS, extract_object, normalize, recover_partial, trim_repetition  # type: ignore

VLLM_URL = os.environ.get("DEMO_VLLM_URL", "http://127.0.0.1:8000/v1/chat/completions")
VLLM_MODEL = os.environ.get("DEMO_VLLM_MODEL", "model_v2_final")


def _norm_clause(s: str) -> str:
    return re.sub(r"\W+", "", s or "")


def _ngram3_jaccard(a: str, b: str) -> float:
    sa = {a[i : i + 3] for i in range(max(0, len(a) - 2))}
    sb = {b[i : i + 3] for i in range(max(0, len(b) - 2))}
    if not sa or not sb:
        return 1.0 if a == b and a else 0.0
    return len(sa & sb) / len(sa | sb)


def dedup_response_text(text: str) -> str:
    """Remove immediate repeats, duplicate/near-duplicate sentences, and trailing partial echoes."""
    if not text:
        return text
    # 1. Collapse immediate back-to-back repeated substrings (4..100 chars), keeping 2-char reduplications
    s = re.sub(r"(.{4,100}?)\1+", r"\1", text.strip())

    # 2. Split sentences preserving punctuation delimiters and filter duplicate/near-duplicate sentences
    raw_parts = re.split(r"(?<=[\n。！？!?])", s)
    accepted_parts: list[str] = []
    accepted_norms: list[str] = []

    for idx, part in enumerate(raw_parts):
        if not part:
            continue
        norm = _norm_clause(part)
        is_trailing_fragment = idx == len(raw_parts) - 1 and part[-1] not in "\n。！？!?"
        if is_trailing_fragment:
            if len(norm) >= 6 and any(norm in prev or _ngram3_jaccard(norm, prev) >= 0.72 for prev in accepted_norms):
                continue
            accepted_parts.append(part)
            continue

        if len(norm) >= 4:
            dup = any(
                norm == prev or (len(norm) >= 6 and _ngram3_jaccard(norm, prev) >= 0.68)
                for prev in accepted_norms
            )
            if dup:
                continue
            accepted_norms.append(norm)
        accepted_parts.append(part)

    cleaned = "".join(accepted_parts).strip()
    return trim_repetition(cleaned)


def _has_looping(text: str) -> bool:
    if not text:
        return False
    # 1. Single/2-char tail run exceeding 24 chars (e.g. 哈哈哈哈...)
    if len(text) >= 24:
        tail_ch = text[-1]
        if len(text) - len(text.rstrip(tail_ch)) >= 24:
            return True
        if text.endswith(text[-2:] * 12):
            return True

    # 2. Periodic suffix: 3..5 chars x3, or 6..120 chars x2
    n = len(text)
    for period in range(3, min(6, n // 3) + 1):
        unit = text[n - period :]
        if text[n - 3 * period :] == unit * 3:
            return True
    for period in range(6, min(121, n // 2) + 1):
        unit = text[n - period :]
        if text[n - 2 * period :] == unit * 2:
            return True

    # 3. Completed sentence duplicates (exact >=4 chars, or fuzzy >=6 chars)
    parts = [p for p in re.split(r"[。！？!?\n]+", text) if p.strip()]
    if text[-1] not in "。！？!?\n" and parts:
        completed = parts[:-1]
    else:
        completed = parts
    seen_norms: list[str] = []
    for p in completed:
        norm = _norm_clause(p)
        if len(norm) < 4:
            continue
        if any(
            norm == prev or (len(norm) >= 6 and _ngram3_jaccard(norm, prev) >= 0.72)
            for prev in seen_norms
        ):
            return True
        seen_norms.append(norm)
    return False


def _try_extract_early_meta(buf: str) -> tuple[str | None, dict[str, list[str]] | None]:
    emo = None
    prof = None
    m_emo = re.search(r'"emotion_label"\s*:\s*"([^"]*)"', buf)
    if m_emo and m_emo.group(1) in EMOTIONS:
        emo = m_emo.group(1)
    m_prof = re.search(r'"user_profile"\s*:\s*(\{.*?\})\s*(?:,|})', buf, flags=re.S)
    if m_prof:
        try:
            raw_p = json.loads(m_prof.group(1))
            if isinstance(raw_p, dict):
                prof = {
                    d: [x for x in (raw_p.get(d) or []) if isinstance(x, str) and x in PROFILE_LABELS[d]]
                    for d in DIMS
                }
        except json.JSONDecodeError:
            pass
    return emo, prof


class _JsonStrStreamer:
    """Incrementally decodes characters inside `"response_text":"..."` without leaking JSON escapes."""

    def __init__(self) -> None:
        self.started = False
        self.finished = False
        self._escaped = False
        self._u_buf: str | None = None
        self._search_buf = ""

    def feed(self, chunk: str) -> str:
        if self.finished or not chunk:
            return ""
        out: list[str] = []
        idx = 0
        if not self.started:
            self._search_buf += chunk
            marker = '"response_text"'
            m_pos = self._search_buf.find(marker)
            if m_pos == -1:
                return ""
            rest = self._search_buf[m_pos + len(marker) :]
            # Find opening quote after colon
            q_match = re.match(r'\s*:\s*"', rest)
            if not q_match:
                return ""
            self.started = True
            chunk = rest[q_match.end() :]
            self._search_buf = ""

        while idx < len(chunk):
            ch = chunk[idx]
            idx += 1
            if self._u_buf is not None:
                self._u_buf += ch
                if len(self._u_buf) == 4:
                    try:
                        out.append(chr(int(self._u_buf, 16)))
                    except ValueError:
                        pass
                    self._u_buf = None
                continue
            if self._escaped:
                self._escaped = False
                if ch == "n":
                    out.append("\n")
                elif ch == "t":
                    out.append("\t")
                elif ch == "r":
                    out.append("")
                elif ch in ('"', "\\", "/"):
                    out.append(ch)
                elif ch == "u":
                    self._u_buf = ""
                else:
                    out.append(ch)
                continue
            if ch == "\\":
                self._escaped = True
                continue
            if ch == '"':
                self.finished = True
                break
            out.append(ch)
        return "".join(out)


async def stream_vllm_labels_first(
    messages: list[dict[str, str]],
    temperature: float = 0.55,
    max_tokens: int = 512,
    repetition_penalty: float = 1.06,
    frequency_penalty: float = 0.30,
    presence_penalty: float = 0.15,
    seed: int | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """Stream events: {"type": "meta"|"delta"|"raw_done", ...}."""
    payload: dict[str, Any] = {
        "model": VLLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.9,
        "repetition_penalty": repetition_penalty,
        "frequency_penalty": frequency_penalty,
        "presence_penalty": presence_penalty,
        "max_tokens": max_tokens,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "stop": ['"memory_refs":[]}'],
        "include_stop_str_in_output": True,
    }
    if seed is not None:
        payload["seed"] = seed
    t0 = time.perf_counter()
    first_tok_ms: float | None = None
    reply_ttft_ms: float | None = None
    raw_buf = ""
    meta_sent = False
    streamer = _JsonStrStreamer()
    decoded_reply = ""
    loop_aborted = False

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        async with client.stream("POST", VLLM_URL, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
                if not delta:
                    continue
                now_ms = (time.perf_counter() - t0) * 1000.0
                if first_tok_ms is None:
                    first_tok_ms = now_ms
                raw_buf += delta

                if not meta_sent:
                    emo, prof = _try_extract_early_meta(raw_buf)
                    if emo is not None and prof is not None:
                        meta_sent = True
                        yield {
                            "type": "meta",
                            "emotion_label": emo,
                            "user_profile": prof,
                            "first_token_ms": round(first_tok_ms, 1),
                            "meta_ms": round(now_ms, 1),
                        }

                text_piece = streamer.feed(delta)
                if text_piece:
                    decoded_reply += text_piece
                    if reply_ttft_ms is None:
                        reply_ttft_ms = now_ms
                    if _has_looping(decoded_reply):
                        loop_aborted = True
                        break
                    yield {
                        "type": "delta",
                        "text": text_piece,
                        "reply_ttft_ms": round(reply_ttft_ms, 1),
                    }
                if streamer.finished:
                    break

    total_ms = (time.perf_counter() - t0) * 1000.0
    parsed = extract_object(raw_buf)
    if parsed and isinstance(parsed.get("emotion_label"), str) and isinstance(parsed.get("response_text"), str):
        norm = normalize(parsed)
    else:
        norm = recover_partial(raw_buf)
        if not norm.get("response_text") and decoded_reply:
            norm["response_text"] = decoded_reply
    cleaned_reply = dedup_response_text(norm.get("response_text") or decoded_reply.strip())

    yield {
        "type": "raw_done",
        "emotion_label": norm.get("emotion_label") or "neutral",
        "user_profile": norm.get("user_profile") or {d: [] for d in DIMS},
        "response_text": cleaned_reply,
        "first_token_ms": round(first_tok_ms or total_ms, 1),
        "reply_ttft_ms": round(reply_ttft_ms or total_ms, 1),
        "total_ms": round(total_ms, 1),
        "loop_aborted": loop_aborted,
        "meta_sent": meta_sent,
    }


async def check_vllm_health() -> bool:
    health_url = VLLM_URL.replace("/v1/chat/completions", "/health")
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(health_url)
            return r.status_code == 200
    except Exception:
        return False
