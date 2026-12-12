"""Layer 3: Memory Bus (dynamic user profile accumulation + grounded episodic memory)."""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

EMOTION_ZH = {
    "joy": "开心愉悦",
    "gratitude": "感激温暖",
    "relaxed": "放松平静",
    "care": "关切牵挂",
    "pride": "自豪欣慰",
    "neutral": "平和中性",
    "surprise": "惊讶意外",
    "mixed": "复杂纠结",
    "sadness": "低落难过",
    "loneliness": "孤单寂寞",
    "anxiety": "焦虑紧张",
    "anger": "烦躁生气",
    "fear": "害怕担忧",
    "disgust": "反感厌倦",
    "shame": "羞愧自责",
    "helplessness": "无助疲惫",
}

EMOTION_VALENCE = {
    "joy": 0.9, "pride": 0.85, "gratitude": 0.8, "relaxed": 0.65, "care": 0.55,
    "surprise": 0.25, "neutral": 0.05, "mixed": -0.25,
    "anxiety": -0.55, "loneliness": -0.60, "sadness": -0.68, "shame": -0.70,
    "fear": -0.75, "disgust": -0.65, "anger": -0.78, "helplessness": -0.88,
}

PROFILE_ZH = {
    "personality_traits": {
        "extroverted": "外向健谈",
        "introverted": "内向慢热",
        "open": "开放好奇",
        "conservative": "稳重谨慎",
        "high_conscientiousness": "认真自律",
        "casual": "随性松弛",
        "agreeable": "温和友善",
        "assertive": "主见果断",
        "emotionally_stable": "情绪平稳",
        "sensitive": "细腻敏感",
    },
    "interests": {
        "study_exam": "学习考试",
        "programming_technology": "编程技术",
        "reading_writing": "阅读写作",
        "film_animation": "影视动漫",
        "music": "音乐听歌",
        "games": "游戏娱乐",
        "sports_fitness": "运动健身",
        "travel_outdoor": "旅行户外",
        "pets": "宠物陪伴",
        "social": "社交互动",
        "career_development": "求职职场",
        "art_design": "艺术设计",
    },
    "style": {
        "brief": "偏好简短",
        "detailed": "偏好细致",
        "colloquial": "口语自然",
        "formal": "偏正式",
        "direct": "直接坦率",
        "indirect": "委婉含蓄",
        "humorous": "幽默轻松",
        "rational": "偏理性分析",
        "high_emotional_expression": "情感浓烈",
        "low_emotional_expression": "表达克制",
        "emoji_user": "习惯表情符号",
    },
}

FACT_CUE_PAT = re.compile(
    r"我叫|养了|猫|狗|橘猫|柯基|团子|雪球|面试|考研|期末|高数|答辩|工作|加班|室友|领导|对象|分手|喜欢|老家|出差|杭州|北京|上海|成都|青岛|简短"
)
RECALL_CUE_PAT = re.compile(r"还记得|上次|之前|刚才|前面|我养的|那只|那件事|说过|提过")


def char_bigrams(text: str) -> set[str]:
    clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text or "")
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


@dataclass
class MemoryItem:
    id: str
    turn_id: int
    quote: str
    keywords: set[str]

    def to_public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "turn_id": self.turn_id,
            "quote": self.quote,
        }


@dataclass
class SessionState:
    session_id: str
    history: list[dict[str, Any]] = field(default_factory=list)
    profile: dict[str, list[str]] = field(
        default_factory=lambda: {"personality_traits": [], "interests": [], "style": []}
    )
    memories: list[MemoryItem] = field(default_factory=list)
    emotion_timeline: list[dict[str, Any]] = field(default_factory=list)
    assistant_replies: list[str] = field(default_factory=list)
    turn_counter: int = 0
    updated_at: float = field(default_factory=time.time)


class MemoryStore:
    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    def get_or_create(self, session_id: str | None) -> SessionState:
        sid = (session_id or "").strip() or uuid.uuid4().hex[:12]
        if sid not in self._sessions:
            self._sessions[sid] = SessionState(session_id=sid)
        st = self._sessions[sid]
        st.updated_at = time.time()
        return st

    def reset(self, session_id: str) -> SessionState:
        st = SessionState(session_id=session_id)
        self._sessions[session_id] = st
        return st

    def retrieve_memories(self, st: SessionState, user_text: str, top_k: int = 2) -> list[dict[str, Any]]:
        if not st.memories:
            return []
        q_bg = char_bigrams(user_text)
        is_recall_cue = bool(RECALL_CUE_PAT.search(user_text))
        scored: list[tuple[float, MemoryItem]] = []
        for item in st.memories:
            if not item.keywords or not q_bg:
                continue
            inter = len(q_bg & item.keywords)
            union = len(q_bg | item.keywords)
            jacc = inter / max(1, union)
            # Boost slightly when user explicitly asks "还记得/之前" and at least 1 bigram overlaps
            score = jacc + (0.06 if (is_recall_cue and inter >= 2) else 0.0)
            if inter >= 2 and (jacc >= 0.08 or (is_recall_cue and inter >= 2)):
                scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        out = []
        for sc, item in scored[:top_k]:
            d = item.to_public()
            d["score"] = round(sc, 3)
            out.append(d)
        return out

    def extract_memory(self, st: SessionState, turn_id: int, user_text: str) -> MemoryItem | None:
        txt = re.sub(r"\s+", " ", (user_text or "").strip())
        if len(txt) < 12:
            return None
        # Skip pure ungrounded recall-trap questions unless they introduce new facts
        if re.search(r"猜.*叫什么|说过.*哪|记得.*吗\??$", txt) and len(txt) < 32:
            return None
        if FACT_CUE_PAT.search(txt) or len(txt) >= 18:
            mid = f"mem_{len(st.memories) + 1:03d}"
            quote = txt if len(txt) <= 72 else txt[:69] + "..."
            item = MemoryItem(id=mid, turn_id=turn_id, quote=quote, keywords=char_bigrams(txt))
            st.memories.append(item)
            if len(st.memories) > 30:
                st.memories = st.memories[-30:]
            return item
        return None

    def merge_profile(self, st: SessionState, new_prof: dict[str, list[str]]) -> dict[str, list[dict[str, str]]]:
        for dim in ("personality_traits", "interests", "style"):
            vals = new_prof.get(dim) or []
            cur = st.profile[dim]
            for v in vals:
                if v in PROFILE_ZH[dim] and v not in cur:
                    cur.append(v)
            if len(cur) > 4:
                st.profile[dim] = cur[-4:]
        return self.format_profile_zh(st.profile)

    @staticmethod
    def format_profile_zh(prof: dict[str, list[str]]) -> dict[str, list[dict[str, str]]]:
        return {
            dim: [
                {"code": code, "label": PROFILE_ZH[dim].get(code, code)}
                for code in prof.get(dim, [])
            ]
            for dim in ("personality_traits", "interests", "style")
        }

    def snapshot(self, st: SessionState) -> dict[str, Any]:
        return {
            "session_id": st.session_id,
            "turn_count": st.turn_counter,
            "profile": self.format_profile_zh(st.profile),
            "memories": [m.to_public() for m in st.memories],
            "emotion_timeline": st.emotion_timeline[-20:],
        }
