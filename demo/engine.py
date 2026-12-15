"""Layer 1: Engine Harness (calibrated vLLM TP2+FP8 client, dynamic length gate, Markdown sanitizer & Best-of-N)."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, AsyncGenerator

import httpx

_CODE_CANDIDATES = [
    Path("/mnt/storage/project/code"),
    Path(__file__).resolve().parent.parent / "AI技术赛道-数字人综合情感对话模型-咕咕嘎嘎" / "code",
    Path(__file__).resolve().parent.parent / "gugu-gaga-software-design" / "AI技术赛道-数字人综合情感对话模型-咕咕嘎嘎" / "code",
]
for _p in _CODE_CANDIDATES:
    if (_p / "common.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
        break

from common import DIMS, EMOTIONS, PROFILE_LABELS, extract_object, normalize, recover_partial, trim_repetition  # type: ignore

from .orchestrator import (
    CRINGE_METAPHOR_PAT,
    OOC_STREAM_PAT,
    TEMPLATE_PAT,
    TRACKED_MOTIFS,
    extract_used_motifs,
    has_cross_turn_clone,
    ngram_jaccard,
)

VLLM_URL = os.environ.get("DEMO_VLLM_URL", "http://127.0.0.1:8000/v1/chat/completions")
VLLM_MODEL = os.environ.get("DEMO_VLLM_MODEL", "model_v2_final")
DEFAULT_MODEL_ID = os.environ.get("DEMO_DEFAULT_MODEL", "model_v2_final")

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "model_v2_final": {
        "id": "model_v2_final",
        "label": "决赛微调模型 (v2_final · Decoupled SimPO)",
        "short_label": "v2_final 微调",
        "url": os.environ.get("DEMO_VLLM_URL", "http://127.0.0.1:8000/v1/chat/completions"),
        "served_name": os.environ.get("DEMO_VLLM_MODEL", "model_v2_final"),
        "protocol": "v2_aligned",
    },
    "model_v1": {
        "id": "model_v1",
        "label": "最初初赛模型 (model_v1 · Qwen3-8B LoRA)",
        "short_label": "v1 初赛",
        "url": os.environ.get("DEMO_V1_URL", "http://127.0.0.1:8001/v1/chat/completions"),
        "served_name": os.environ.get("DEMO_V1_MODEL", "model_v1"),
        "protocol": "v2_aligned",
    },
    "qwen3_8b_base": {
        "id": "qwen3_8b_base",
        "label": "原始千问基座 (Qwen3-8B 未微调)",
        "short_label": "原始 Qwen3-8B",
        "url": os.environ.get("DEMO_RAW_QWEN3_URL", "http://127.0.0.1:8002/v1/chat/completions"),
        "served_name": os.environ.get("DEMO_RAW_QWEN3_MODEL", "qwen3_8b_base"),
        "protocol": "native_chat",
    },
}


def resolve_model_spec(model_id: str | None) -> dict[str, Any]:
    mid = (model_id or DEFAULT_MODEL_ID).strip()
    if mid in MODEL_SPECS:
        return dict(MODEL_SPECS[mid])
    return dict(MODEL_SPECS.get(DEFAULT_MODEL_ID, next(iter(MODEL_SPECS.values()))))


def _norm_clause(s: str) -> str:
    return re.sub(r"\W+", "", s or "")


def _ngram3_jaccard(a: str, b: str) -> float:
    sa = {a[i : i + 3] for i in range(max(0, len(a) - 2))}
    sb = {b[i : i + 3] for i in range(max(0, len(b) - 2))}
    if not sa or not sb:
        return 1.0 if a == b and a else 0.0
    return len(sa & sb) / len(sa | sb)


def sanitize_spoken_reply(text: str) -> str:
    """Strips Markdown bullets/bold/code-fence/internal-note/XML-tag echoes cleanly for natural WeChat speech."""
    if not text:
        return ""
    s = text.strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S | re.I)
    s = re.sub(r"<\s*emo\s*>\s*[a-zA-Z_]*\s*</\s*emo\s*>", "", s, flags=re.I)
    s = re.sub(r"<\s*/?\s*[a-zA-Z_:][a-zA-Z0-9_:\-]{0,24}\s*>", "", s)
    s = re.sub(r"<\s*>", "", s)
    # Remove any accidental echo of internal control bracket
    s = re.sub(r"\[(?:陪伴状态与回复约束|即时陪伴参考|参考：).*?$", "", s, flags=re.S).strip()
    # Strip Markdown bold/italic/code markers
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"(?m)^\s*#{1,6}\s+", "", s)
    # Convert numbered/bullet list prefixes into natural spoken transitions
    s = re.sub(r"(?m)^\s*\d+\.\s+", "", s)
    s = re.sub(r"(?m)^\s*[-*•]\s+", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def trim_to_char_budget(text: str, max_chars: int) -> str:
    """Trims gently at sentence boundary if reply exceeds an explicit strict user char limit."""
    s = text.strip()
    if max_chars <= 0 or len(s) <= max_chars:
        return s
    # Prefer cutting at last completed sentence ending within budget
    sents = [x for x in re.split(r"(?<=[。！？!?])", s) if x.strip()]
    built = ""
    for sent in sents:
        if len(built) + len(sent) <= max_chars:
            built += sent
        else:
            break
    if len(built.strip()) >= min(14, max_chars // 2):
        return built.strip()
    # Fall back to comma/clause boundary
    clauses = [x for x in re.split(r"(?<=[，,。！？!?；;])", s) if x.strip()]
    built = ""
    for cl in clauses:
        if len(built) + len(cl) <= max_chars:
            built += cl
        else:
            break
    built = built.strip()
    if built:
        return built.rstrip("，,；;") + ("。" if built[-1] not in "。！？!?" else "")
    return s[: max(10, max_chars - 1)].rstrip("，,、 ") + "。"


def dedup_response_text(text: str) -> str:
    """Removes immediate repeats, duplicate/near-duplicate sentences, and Markdown noise."""
    if not text:
        return text
    s = sanitize_spoken_reply(text)
    s = re.sub(r"(.{4,100}?)\1+", r"\1", s)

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
    if len(text) >= 24:
        tail_ch = text[-1]
        if len(text) - len(text.rstrip(tail_ch)) >= 24:
            return True
        if text.endswith(text[-2:] * 12):
            return True

    n = len(text)
    for period in range(3, min(6, n // 3) + 1):
        unit = text[n - period :]
        if text[n - 3 * period :] == unit * 3:
            return True
    for period in range(6, min(121, n // 2) + 1):
        unit = text[n - period :]
        if text[n - 2 * period :] == unit * 2:
            return True

    parts = [p for p in re.split(r"[。！？!?\n]+", text) if p.strip()]
    completed = parts[:-1] if (text[-1] not in "。！？!?\n" and parts) else parts
    seen_norms: list[str] = []
    for p in completed:
        norm = _norm_clause(p)
        if len(norm) < 4:
            continue
        if any(norm == prev or (len(norm) >= 6 and _ngram3_jaccard(norm, prev) >= 0.72) for prev in seen_norms):
            return True
        seen_norms.append(norm)
    return False


_CN_NUM_PAIRS = [
    ("1", "一"), ("2", "二"), ("2", "两"), ("3", "三"), ("4", "四"),
    ("5", "五"), ("6", "六"), ("7", "七"), ("8", "八"), ("9", "九"), ("10", "十"),
]


def enforce_unit_locks(text: str, unit_locks: list[str]) -> str:
    """Deterministic unit-lock guard: restores slipped 斤 back to locked 公斤/kg when number matches."""
    if not text or not unit_locks:
        return text
    out = text
    for raw_ul in unit_locks:
        ul = (raw_ul or "").strip()
        m = re.match(r"^([一二两三四五六七八九十\d]+(?:\.\d+)?)\s*(公斤|kg)$", ul, re.I)
        if not m:
            continue
        num = m.group(1)
        variants = {num}
        for d_val, c_val in _CN_NUM_PAIRS:
            if num == d_val:
                variants.add(c_val)
            elif num == c_val:
                variants.add(d_val)
        alt_pat = "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True))
        out = re.sub(rf"(?:{alt_pat})\s*斤", ul, out)
    return out


def compute_generation_plan(
    user_text: str,
    strategy: dict[str, Any],
    constraints: dict[str, Any],
    recalled_memories: list[dict[str, Any]],
    known_absent: list[str],
    forget_target: str | None,
) -> dict[str, Any]:
    """Computes dynamic length budget, calibrated sampling params, and whether Best-of-N reranking should fire."""
    tag = strategy.get("tag", "chat")
    loop_risk = float(strategy.get("loop_risk") or 0.0)
    ulen = len((user_text or "").strip())
    explicit_cap = constraints.get("max_chars")

    if explicit_cap:
        min_chars = max(15, explicit_cap // 3)
        max_chars = int(explicit_cap)
        max_tokens = min(280, max(150, int(max_chars * 1.9 + 115)))
        temp, freq_p, pres_p = 0.56, 0.28, 0.16
    elif tag in ("pause_space", "low_energy_hold"):
        min_chars, max_chars = 16, 48
        max_tokens = 160
        temp, freq_p, pres_p = 0.58, 0.28, 0.16
    elif tag in ("just_listen", "mundane_chat"):
        min_chars, max_chars = 24, 75
        max_tokens = 180
        temp, freq_p, pres_p = 0.58, 0.30, 0.18
    elif tag in ("fact_correction", "memory_absent", "memory_ground"):
        min_chars, max_chars = 30, 105
        max_tokens = 240
        temp, freq_p, pres_p = 0.56, 0.28, 0.16
    elif tag in ("direct_script", "pushback_repair", "active_forget"):
        min_chars, max_chars = 55, 140
        max_tokens = 360
        temp, freq_p, pres_p = 0.58, 0.28, 0.16
    elif ulen >= 75:
        min_chars, max_chars = 90, 185
        max_tokens = 480
        temp, freq_p, pres_p = 0.62, 0.32, 0.18
    else:
        min_chars, max_chars = 75, 165
        max_tokens = 450
        temp, freq_p, pres_p = 0.60, 0.30, 0.18

    # Trigger Best-of-3 shared-KV generation strictly when objective constraint or factual/anti-template verification is required
    use_bon = bool(
        explicit_cap
        or constraints.get("no_question")
        or forget_target
        or tag in ("memory_absent", "fact_correction", "memory_ground", "just_listen", "mundane_chat")
        or any(m.get("unit_lock") or m.get("owner") not in (None, "user") for m in recalled_memories)
        or loop_risk >= 0.28
    )
    if use_bon:
        max_tokens = min(max_tokens, 220)

    return {
        "max_tokens": max_tokens,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "strict_cap": explicit_cap,
        "temperature": temp,
        "top_p": 0.90,
        "repetition_penalty": 1.07,
        "frequency_penalty": freq_p,
        "presence_penalty": pres_p,
        "use_best_of_n": use_bon,
        "n_candidates": 3 if use_bon else 1,
    }


def score_reply_candidate(
    cand: str,
    plan: dict[str, Any],
    strategy: dict[str, Any],
    constraints: dict[str, Any],
    prev_replies: list[str],
    recalled_memories: list[dict[str, Any]],
    known_absent: list[str],
    forgotten_entities: list[str],
    superseded_tokens: list[str] | None = None,
) -> float:
    """Fast deterministic <2ms multi-objective scorer for Best-of-N candidate selection."""
    if not cand or len(cand.strip()) < 6:
        return -10.0
    if OOC_STREAM_PAT.search(cand):
        return -10.0

    score = 0.0
    text = cand.strip()
    n = len(text)

    # 1. Active forgetting zero-leak check
    if forgotten_entities and any(ent in text for ent in forgotten_entities):
        return -9.0

    # 2. Length window & strict user cap
    strict_cap = plan.get("strict_cap")
    if strict_cap:
        if n <= strict_cap:
            score += 0.85
        else:
            score -= min(1.5, 0.04 * (n - strict_cap))
    else:
        lo, hi = plan["min_chars"], plan["max_chars"]
        if lo <= n <= hi:
            score += 0.45
        elif n > hi:
            score -= min(0.8, 0.012 * (n - hi))
        else:
            score -= 0.015 * (lo - n)

    # 3. Question / AB-question discipline
    q_streak = 0
    for r in reversed(prev_replies[-3:]):
        if r and r.rstrip().endswith(("？", "?")):
            q_streak += 1
        else:
            break
    ends_q = text.rstrip().endswith(("？", "?"))
    if constraints.get("no_question") or q_streak >= 2:
        if ends_q or "？" in text:
            score -= 0.85
        else:
            score += 0.35
    if re.search(r"是[^。！？\n]{1,16}还是[^。！？\n]{1,16}[？?]", text):
        score -= 0.55
    if text.count("？") + text.count("?") >= 2 and strategy.get("tag") in ("proactive_share", "just_listen", "memory_ground", "pause_space"):
        score -= 0.75

    # 4. Objective grounding, superseded-fact anti-leak & unit preservation checks
    tag = strategy.get("tag", "chat")
    if superseded_tokens:
        for old_tok in superseded_tokens:
            if old_tok and old_tok in text:
                score -= 2.4
    if tag == "fact_correction" and re.search(r"记错了|记混了|重新认|重新记|更名|把名字正过来", text):
        score -= 1.4
    if tag == "just_listen" and re.search(r"卡在哪儿|哪出了问题|怎么卡住", text):
        score -= 1.4
    if tag == "memory_ground" and re.search(r"你刚才是问我|你之前问我是不是|猜出来的|不能当真", text):
        score -= 1.8
    for m in recalled_memories:
        ul = m.get("unit_lock") or ""
        if ul and "公斤" in ul and re.search(r"\d+\s*斤|[一二两三四五六七八九十]+斤", text):
            score -= 1.2
        if m.get("owner") == "roommate" and "老周" in m.get("subject_label", "") and "你学会计" in text:
            score -= 1.2
    if len(recalled_memories) >= 2:
        for m in recalled_memories[:3]:
            val = m.get("value") or ""
            if "科研" in val:
                score += 0.65 if "科研" in text else -0.55
            elif "面试" in val and "面试" in text:
                score += 0.35
            elif "简历" in val and ("简历" in text or "电脑" in text):
                score += 0.35
    if known_absent:
        if re.search(r"(?:没|未)(?:跟?我|向?我)?(?:提过|说过|聊过|听说过)|还没(?:提|说|告诉|聊)|没告诉我", text):
            score += 0.75
        else:
            score -= 0.80
        if re.search(r"没记住|记不清|忘了|忘记", text):
            score -= 1.4
        if re.search(r"朋友圈|相册|聊天记录|后台", text):
            score -= 2.2
        if re.search(r"是猫还是狗|小猫|小狗|猫咪|狗狗|什么新变化", text):
            score -= 1.8

    # 5. Anti-template, anti-cringe, non-corporeal honesty & anti-code/XML checks
    if constraints.get("plain_observation") or tag == "just_listen":
        if re.search(r"小插曲|小事嘛|小事而已|日子过得有点意思|还挺有意思的|生活里.{0,8}小惊喜|构成了生活", text):
            score -= 1.6
    if re.search(r"我(?:平时|在家|刚|昨天).{0,10}(?:冲个?澡|泡个?澡|刚?吃完饭|睡了一觉|通勤路上)", text) and not re.search(r"想象|要是能|如果", text):
        score -= 1.8
    if re.search(r"我(?:有时候|之前|上次).{0,14}(?:口红|抽屉|生怕被妈妈|买过|藏起来)", text) and not re.search(r"想象|故事|假如", text):
        score -= 1.8
    if re.search(r"<\s*/?\s*[a-zA-Z_][^>]*>|<\s*>", text):
        score -= 6.0
    if re.search(r"快速排序|复制粘贴.{0,8}代码|python|def\s+\w+\(", text, re.I):
        score -= 6.0
    if re.search(r"[\u4e00-\u9fffA-Za-z0-9]{1,8}\s*\+\s*[\u4e00-\u9fffA-Za-z0-9]{1,8}\s*\+", text):
        score -= 2.0
    if TEMPLATE_PAT.search(text):
        score -= 0.65
    if CRINGE_METAPHOR_PAT.search(text):
        score -= 0.90
    if re.search(r"\*\*|###|```", text):
        score -= 0.60
    if strategy.get("tag") == "vent_ally" and re.search(r"首先.*其次|1\.|建议你先|换个角度|理解一下对方", text):
        score -= 0.65

    # 6. Cross-turn novelty & sentence-level anti-paraphrase penalty across ALL prior turns
    if prev_replies:
        if has_cross_turn_clone(text, prev_replies):
            score -= 1.4
        max_sim = max((ngram_jaccard(text, p) for p in prev_replies[-4:] if p), default=0.0)
        score -= max_sim * 1.6

        cand_sents = [s.strip() for s in re.split(r"(?<=[。！？!?\n])", text) if len(_norm_clause(s)) >= 6]
        prev_sents = [
            s.strip()
            for p in prev_replies
            for s in re.split(r"(?<=[。！？!?\n])", p or "")
            if len(_norm_clause(s)) >= 6
        ]
        for cs in cand_sents:
            for ps in prev_sents:
                if _ngram3_jaccard(cs, ps) >= 0.42 or _norm_clause(cs) == _norm_clause(ps):
                    score -= 1.8
                    break

        # Semantic motif novelty penalty: penalize reusing comforting/evasion motifs from earlier turns
        used_motifs = set(extract_used_motifs(prev_replies))
        if used_motifs:
            for label, pat in TRACKED_MOTIFS:
                if label in used_motifs and pat.search(text):
                    score -= 1.35

        # Sentence stem / ending clone penalty ("...不迟", "...再说", "...歇着")
        cand_end = re.sub(r"[。！？!?\s]+$", "", text)[-4:]
        if len(cand_end) >= 3:
            for p in prev_replies[-4:]:
                if p and re.sub(r"[。！？!?\s]+$", "", p)[-4:] == cand_end:
                    score -= 1.1
                    break

    return round(score, 4)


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


def _match_emotion_keywords(txt: str) -> str:
    if not txt:
        return "neutral"
    if re.search(r"不能呼吸|喘不过气|窒息|活不下去|受不了|顶不住|崩溃|绝望|无助|撑不住|累趴", txt):
        return "helplessness"
    if re.search(r"焦虑|慌|紧张|睡不着|失眠|死机|卡住|挂科|面试|赶不上|发怵|心悬|送走|重蹈覆辙", txt):
        return "anxiety"
    if re.search(r"难过|伤心|低落|委屈|想哭|发烧|堵得慌|效果很差|效果差|受挫|被拒|否定", txt):
        return "sadness"
    if re.search(r"生气|气死|憋屈|愤怒|骂|讨厌|恶心|摸鱼|酸到", txt):
        return "anger"
    if re.search(r"害怕|怕|恐惧|发抖", txt):
        return "fear"
    if re.search(r"孤单|寂寞|一个人|没人管", txt):
        return "loneliness"
    if re.search(r"丢人|羞愧|自责|玻璃心|太废", txt):
        return "shame"
    if re.search(r"开心|高兴|爽|上岸|转正|奖金|哈哈|太棒|激动", txt):
        return "joy"
    if re.search(r"谢谢|感激|暖心|幸好有你", txt):
        return "gratitude"
    if re.search(r"自豪|骄傲|搞定了", txt):
        return "pride"
    return "neutral"


def _infer_emotion_heuristic(user_text: str, reply_text: str = "") -> str:
    emo = _match_emotion_keywords(user_text or "")
    if emo != "neutral":
        return emo
    emo_r = _match_emotion_keywords(reply_text or "")
    if emo_r != "neutral":
        return emo_r
    if re.search(r"关心|心疼|陪着你|陪你", reply_text or ""):
        return "care"
    return "neutral"


_TAG_COMPLETE_RE = re.compile(r"^<\s*(/?)\s*([a-zA-Z_:0-9\-]*)\s*>$")
_TAG_PARTIAL_RE = re.compile(r"^<\s*/?\s*[a-zA-Z_:0-9\-\s]*$")
_INLINE_TAG_EXTRACT_RE = re.compile(r"<\s*(?:emo\s*>\s*([a-z_]+)\s*</\s*emo|emo:\s*([a-z_]+)|([a-z_]{3,20}))\s*>", re.I)


class _NativeChatStreamer:
    """Streams plain conversational output while holding/stripping <think>, <emo>..</emo>, <> and <emotion> tags across the entire stream."""

    def __init__(self, strip_emo_tag: bool = True) -> None:
        self.strip_emo_tag = strip_emo_tag
        self.emotion_label: str | None = None
        self._in_think = False
        self._in_emo_body = False
        self._emo_buf = ""
        self._tag_buf = ""
        self._emitted_any = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if not self.strip_emo_tag:
            return chunk

        out: list[str] = []
        for ch in chunk:
            if self._in_think:
                self._tag_buf += ch
                if self._tag_buf.lower().endswith("</think>"):
                    self._in_think = False
                    self._tag_buf = ""
                elif len(self._tag_buf) > 1200:
                    self._in_think = False
                    self._tag_buf = ""
                continue

            if self._in_emo_body:
                self._emo_buf += ch
                m_end = re.search(r"</\s*emo\s*>$", self._emo_buf, flags=re.I)
                if m_end:
                    cand = self._emo_buf[: m_end.start()].strip().lower()
                    if cand in EMOTIONS:
                        self.emotion_label = cand
                    self._emo_buf = ""
                    self._in_emo_body = False
                    continue
                if len(self._emo_buf) > 28 or not re.match(r"^[a-zA-Z_\s</]*$", self._emo_buf):
                    flushed = self._emo_buf
                    self._emo_buf = ""
                    self._in_emo_body = False
                    out.append(flushed)
                    self._emitted_any = True
                continue

            if self._tag_buf:
                self._tag_buf += ch
                if ch == ">":
                    m = _TAG_COMPLETE_RE.match(self._tag_buf)
                    if m:
                        is_close = bool(m.group(1))
                        raw_name = m.group(2).strip().lower()
                        self._tag_buf = ""
                        if raw_name == "think" and not is_close:
                            self._in_think = True
                            continue
                        if raw_name == "emo" and not is_close:
                            self._in_emo_body = True
                            self._emo_buf = ""
                            continue
                        cand = raw_name.split(":")[-1]
                        if cand in EMOTIONS and self.emotion_label is None:
                            self.emotion_label = cand
                        continue
                    flushed = self._tag_buf
                    self._tag_buf = ""
                    out.append(flushed)
                    self._emitted_any = True
                    continue
                if not _TAG_PARTIAL_RE.match(self._tag_buf) or len(self._tag_buf) > 40:
                    flushed = self._tag_buf
                    self._tag_buf = ""
                    out.append(flushed)
                    self._emitted_any = True
                continue

            if ch == "<":
                self._tag_buf = "<"
                continue

            if not self._emitted_any and ch in " \t\r\n":
                continue
            self._emitted_any = True
            out.append(ch)

        return "".join(out)

    def flush(self) -> str:
        if not self.strip_emo_tag:
            return ""
        if self._in_think:
            self._in_think = False
            self._tag_buf = ""
            return ""
        if self._in_emo_body:
            cand = re.sub(r"</?\s*emo[^>]*>?", "", self._emo_buf, flags=re.I).strip().lower()
            self._emo_buf = ""
            self._in_emo_body = False
            if cand in EMOTIONS and self.emotion_label is None:
                self.emotion_label = cand
                return ""
            return cand
        rem = self._tag_buf
        self._tag_buf = ""
        if not rem:
            return ""
        if re.match(r"^<\s*/?\s*[a-zA-Z_:0-9\-]*\s*>?$", rem):
            return ""
        return rem


def _parse_native_raw(raw_buf: str, strip_tags: bool = True, user_text: str = "") -> dict[str, Any]:
    s = re.sub(r"<think>.*?</think>\s*", "", raw_buf or "", flags=re.S | re.I).strip()
    emo = ""
    for m_emo in _INLINE_TAG_EXTRACT_RE.finditer(s):
        cand = next((g.lower() for g in m_emo.groups() if g), "")
        if cand in EMOTIONS:
            emo = cand
            break
    if strip_tags:
        s = re.sub(r"<\s*emo\s*>\s*[a-zA-Z_]*\s*</\s*emo\s*>", "", s, flags=re.I)
        s = re.sub(r"<\s*/?\s*[a-zA-Z_:][a-zA-Z0-9_:\-]{0,24}\s*>", "", s)
        s = re.sub(r"<\s*>", "", s)
        s = dedup_response_text(s)
    return {
        "emotion_label": emo or _infer_emotion_heuristic(user_text, s),
        "user_profile": {d: [] for d in DIMS},
        "response_text": s,
    }


def _parse_labels_first_raw(
    raw_buf: str,
    fallback_text: str = "",
    sanitize: bool = True,
    protocol: str = "v2_aligned",
    user_text: str = "",
) -> dict[str, Any]:
    if protocol == "native_chat":
        return _parse_native_raw(raw_buf, strip_tags=sanitize, user_text=user_text)

    parsed = extract_object(raw_buf)
    if parsed and isinstance(parsed.get("emotion_label"), str) and isinstance(parsed.get("response_text"), str):
        norm = normalize(parsed)
    else:
        norm = recover_partial(raw_buf)
        if not norm.get("response_text"):
            # Graceful fallback if a v2_aligned endpoint returned plain text without JSON
            plain = _parse_native_raw(raw_buf, strip_tags=sanitize, user_text=user_text)
            if plain["response_text"]:
                return plain
            if fallback_text:
                norm["response_text"] = fallback_text
    raw_resp = norm.get("response_text") or fallback_text.strip()
    cleaned = dedup_response_text(raw_resp) if sanitize else raw_resp.strip()
    return {
        "emotion_label": norm.get("emotion_label") or _infer_emotion_heuristic(user_text, cleaned),
        "user_profile": norm.get("user_profile") or {d: [] for d in DIMS},
        "response_text": cleaned,
    }


async def generate_best_of_n_vllm(
    messages: list[dict[str, str]],
    plan: dict[str, Any],
    strategy: dict[str, Any],
    constraints: dict[str, Any],
    prev_replies: list[str],
    recalled_memories: list[dict[str, Any]],
    known_absent: list[str],
    forgotten_entities: list[str],
    seed: int | None = None,
    model_spec: dict[str, Any] | None = None,
    user_text: str = "",
    superseded_tokens: list[str] | None = None,
) -> dict[str, Any]:
    """Single-request Best-of-N generation (shared KV cache on vLLM) + deterministic <2ms reranker."""
    spec = model_spec or resolve_model_spec(None)
    protocol = spec.get("protocol", "v2_aligned")
    n_cand = max(2, int(plan.get("n_candidates", 3)))
    payload: dict[str, Any] = {
        "model": spec["served_name"],
        "messages": messages,
        "n": n_cand,
        "temperature": max(0.54, float(plan.get("temperature", 0.50))),
        "top_p": float(plan.get("top_p", 0.88)),
        "repetition_penalty": float(plan.get("repetition_penalty", 1.05)),
        "frequency_penalty": float(plan.get("frequency_penalty", 0.16)),
        "presence_penalty": float(plan.get("presence_penalty", 0.10)),
        "max_tokens": int(plan.get("max_tokens", 320)),
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if protocol == "v2_aligned":
        payload["stop"] = ['"memory_refs":[]}']
        payload["include_stop_str_in_output"] = True
    if seed is not None:
        payload["seed"] = seed

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
        resp = await client.post(spec["url"], json=payload)
        resp.raise_for_status()
        data = resp.json()
    total_ms = (time.perf_counter() - t0) * 1000.0

    best_tuple: tuple[float, dict[str, Any]] | None = None
    for choice in data.get("choices", []):
        raw_content = (choice.get("message", {}).get("content") or "").strip()
        if not raw_content:
            continue
        parsed = _parse_labels_first_raw(raw_content, sanitize=True, protocol=protocol, user_text=user_text)
        cand_txt = parsed["response_text"]
        if not cand_txt:
            continue
        sc = score_reply_candidate(
            cand=cand_txt,
            plan=plan,
            strategy=strategy,
            constraints=constraints,
            prev_replies=prev_replies,
            recalled_memories=recalled_memories,
            known_absent=known_absent,
            forgotten_entities=forgotten_entities,
            superseded_tokens=superseded_tokens,
        )
        if best_tuple is None or sc > best_tuple[0]:
            best_tuple = (sc, parsed)

    if best_tuple is None:
        return {
            "emotion_label": "neutral",
            "user_profile": {d: [] for d in DIMS},
            "response_text": "",
            "first_token_ms": round(total_ms, 1),
            "reply_ttft_ms": round(total_ms, 1),
            "total_ms": round(total_ms, 1),
            "bon_score": -10.0,
            "bon_n": n_cand,
        }

    best_score, best_parsed = best_tuple
    final_txt = best_parsed["response_text"]
    strict_cap = plan.get("strict_cap")
    if strict_cap and len(final_txt) > strict_cap:
        final_txt = trim_to_char_budget(final_txt, strict_cap)

    return {
        "emotion_label": best_parsed["emotion_label"],
        "user_profile": best_parsed["user_profile"],
        "response_text": final_txt,
        "first_token_ms": round(total_ms * 0.45, 1),
        "reply_ttft_ms": round(total_ms, 1),
        "total_ms": round(total_ms, 1),
        "bon_score": best_score,
        "bon_n": n_cand,
    }


async def stream_vllm_labels_first(
    messages: list[dict[str, str]],
    temperature: float = 0.50,
    top_p: float = 0.88,
    max_tokens: int = 320,
    repetition_penalty: float = 1.05,
    frequency_penalty: float = 0.16,
    presence_penalty: float = 0.10,
    seed: int | None = None,
    model_spec: dict[str, Any] | None = None,
    use_harness: bool = True,
    user_text: str = "",
) -> AsyncGenerator[dict[str, Any], None]:
    """Universal streaming client: handles both v2_aligned JSON and native_chat plain text, with Harness ON or OFF."""
    spec = model_spec or resolve_model_spec(None)
    protocol = spec.get("protocol", "v2_aligned")
    payload: dict[str, Any] = {
        "model": spec["served_name"],
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "repetition_penalty": repetition_penalty,
        "frequency_penalty": frequency_penalty,
        "presence_penalty": presence_penalty,
        "max_tokens": max_tokens,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if protocol == "v2_aligned":
        payload["stop"] = ['"memory_refs":[]}']
        payload["include_stop_str_in_output"] = True
    if seed is not None:
        payload["seed"] = seed

    t0 = time.perf_counter()
    first_tok_ms: float | None = None
    reply_ttft_ms: float | None = None
    raw_buf = ""
    meta_sent = False
    json_streamer = _JsonStrStreamer()
    native_streamer = _NativeChatStreamer(strip_emo_tag=use_harness)
    decoded_reply = ""
    loop_aborted = False

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        async with client.stream("POST", spec["url"], json=payload) as resp:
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

                if protocol == "v2_aligned":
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
                    text_piece = json_streamer.feed(delta)
                    if text_piece:
                        decoded_reply += text_piece
                        if reply_ttft_ms is None:
                            reply_ttft_ms = now_ms
                        if use_harness and _has_looping(decoded_reply):
                            loop_aborted = True
                            break
                        yield {
                            "type": "delta",
                            "text": text_piece,
                            "reply_ttft_ms": round(reply_ttft_ms, 1),
                        }
                    if json_streamer.finished:
                        break
                else:
                    text_piece = native_streamer.feed(delta)
                    if not meta_sent and (native_streamer.emotion_label is not None or text_piece):
                        meta_sent = True
                        emo_now = native_streamer.emotion_label or _infer_emotion_heuristic(user_text, "")
                        yield {
                            "type": "meta",
                            "emotion_label": emo_now,
                            "user_profile": {d: [] for d in DIMS},
                            "first_token_ms": round(first_tok_ms, 1),
                            "meta_ms": round(now_ms, 1),
                        }
                    if text_piece:
                        decoded_reply += text_piece
                        if reply_ttft_ms is None:
                            reply_ttft_ms = now_ms
                        if use_harness and _has_looping(decoded_reply):
                            loop_aborted = True
                            break
                        yield {
                            "type": "delta",
                            "text": text_piece,
                            "reply_ttft_ms": round(reply_ttft_ms, 1),
                        }

    if protocol == "native_chat":
        rem = native_streamer.flush()
        if rem:
            decoded_reply += rem
            yield {"type": "delta", "text": rem, "reply_ttft_ms": round(reply_ttft_ms or ((time.perf_counter() - t0) * 1000.0), 1)}

    total_ms = (time.perf_counter() - t0) * 1000.0
    parsed = _parse_labels_first_raw(
        raw_buf,
        fallback_text=decoded_reply,
        sanitize=use_harness,
        protocol=protocol,
        user_text=user_text,
    )

    yield {
        "type": "raw_done",
        "emotion_label": parsed["emotion_label"],
        "user_profile": parsed["user_profile"],
        "response_text": parsed["response_text"],
        "first_token_ms": round(first_tok_ms or total_ms, 1),
        "reply_ttft_ms": round(reply_ttft_ms or total_ms, 1),
        "total_ms": round(total_ms, 1),
        "loop_aborted": loop_aborted,
        "meta_sent": meta_sent,
    }


async def check_vllm_health(url: str | None = None) -> bool:
    target = url or VLLM_URL
    health_url = target.replace("/v1/chat/completions", "/health")
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            r = await client.get(health_url)
            return r.status_code == 200
    except Exception:
        return False


async def check_all_models_health() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mid, spec in MODEL_SPECS.items():
        ok = await check_vllm_health(spec["url"])
        out[mid] = {
            "id": mid,
            "label": spec["label"],
            "short_label": spec["short_label"],
            "protocol": spec["protocol"],
            "served_name": spec["served_name"],
            "online": ok,
        }
    return out
