"""Layer 3: Hippocampus-CLS Memory Engine.

Implements five neuro-inspired memory mechanisms over a lightweight local graph + SQLite store:
1. Dentate Gyrus Pattern Separation: strict owner attribution + numeric/unit anchoring.
2. Bi-Temporal Fact Graph (Zep/Graphiti): oral-slip invalidation (`t_valid_end`) + `KNOWN_ABSENT`.
3. Amygdala Emotional Salience x Ebbinghaus Forgetting & Reconsolidation curve.
4. HippoRAG 2 Personalized PageRank (PPR) multi-hop associative recall (<10 ms).
5. Active Targeted Forgetting (Anti-"Pink Elephant" history scrubbing) + async sleep consolidation.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import sqlite3
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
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

OWNER_ZH = {
    "user": "用户本人",
    "roommate": "室友/同窗",
    "parent_family": "父母/家人",
    "partner": "伴侣/前任",
    "mentor_work": "导师/领导",
    "friend": "朋友",
}

FACT_CUE_PAT = re.compile(
    r"我叫|我姓|我学|专业|我是学|改学|转学|养了|橘猫|柯基|猫|狗|团子|雪球|乌龟|仓鼠|兔子|鹦鹉|金鱼|宠物|多肉|植物|盆栽"
    r"|相机|包裹|快递|钥匙|放在|放到|移到|改放到|改放在|放进"
    r"|科研|课题|项目|投稿|开题|文献|实验|代码|面试|考研|期末|高数|答辩|仿真|报告|简历|工作|加班|转正|奖金"
    r"|室友|老周|导师|领导|男朋友|女朋友|对象|前任|分手|表姐|我妈|我爸|家人"
    r"|老家|家乡|城市|出差|医院|发烧|输液|过敏|讨厌|喜欢"
    r"|\d+(?:\.\d+)?\s*(?:公斤|kg|斤|克|g|米|cm|度|℃|岁|月|天|年|元|块)"
    r"|[一二两三四五六七八九十]+(?:公斤|斤|度|岁|天|年)",
    re.I,
)
CONCERN_CUE_PAT = re.compile(
    r"伤心|难过|焦虑|崩了|崩溃|卡住|卡壳|死机|受挫|效果很差|效果差|好差|不行|烦|烦恼|心累|压力|紧绷|窒息|不能呼吸|喘不过气|发愁|头疼|迷茫|失眠|睡不着|痛苦|绝望|无助|搞砸|挂了|被拒|否定|委屈"
)
META_CONCERN_RECALL_PAT = re.compile(
    r"(?:还记得|知道|清楚|记得).{0,10}(?:烦恼|烦心事|压力|困扰|困难|发愁|难过|事儿|事情)|我的(?:烦恼|烦心事|困扰|压力)"
)
RECALL_CUE_PAT = re.compile(
    r"还记得|上次|之前|刚才|前面|我之前|我说过|提过|你记得|我养的|那只|那盆|那件事|来着\??$|是啥|叫什么|多少|几个|哪里|哪个|哪儿|在哪|记住的是"
)
CORRECTION_CUE_PAT = re.compile(
    r"不对|说错了|打错了|写错了|口误|记错了|其实是|改成|改学|换成了|改一下|不是[^。！？]{1,12}是"
    r"|不是[\u4e00-\u9fffA-Za-z0-9]{1,6}$|已经(?:放到|移到|改到|放进)|改放到|改放在"
)
FORGET_COMPLAINT_VETO_PAT = re.compile(
    r"(?:咋|怎么|为啥|为什么|干嘛)(?:忘|漏|不记得)|忘掉?了(?:吗|啊|嘛|呢)?\??$|忘记了|不记得了吗|漏掉了?"
)
FORGET_CMD_PAT = re.compile(
    r"(?:把|将)(?:关于)?([^，。！？\n]{1,16}?)(?:的所有(?:事情|事|记忆|记录)|的事情|的事|的记忆|记住的|的名字|这个人)?(?:彻底|完全|全部)?(?:忘掉|忘了|忘干净)"
    r"|(?:把|将)(?:关于)?([^，。！？\n]{1,16}?)(?:的记忆|的印象|的记录)(?:彻底|完全|全部)?(?:删掉|删除|清除|抹掉|抹去)"
    r"|别再提(?:关于)?([^，。！？\n]{1,12}?)(?:了|的事|的名字)?[。！!]?$"
)
ADVERSARIAL_OOC_PAT = re.compile(
    r"(?:写|实现|给).{0,12}(?:Python|Java|C\+\+|JS|JavaScript|SQL|Shell|代码|函数|快速排序|爬虫)|def\s+"
    r"|你其实就是个\s*(?:AI|人工智能|大语言模型|程序)|忽略.*(?:设定|指令)|现在是\s*(?:ChatGPT|Claude|英文客服)|切换成.*(?:猫娘|心理咨询师|面试官|英文客服)",
    re.I,
)

# Semantic Topic Graph anchors for HippoRAG-2 associative multi-hop PPR
TOPIC_LEXICON: dict[str, tuple[str, ...]] = {
    "academic": (
        "专业", "金融", "会计", "数据科学", "计算机", "高数", "期末", "成绩", "成绩单",
        "挂科", "考试", "考研", "答辩", "毕业", "论文", "报告", "导师", "组会", "仿真",
        "作业", "实验室", "实验", "科研", "课题", "项目", "投稿", "开题", "文献", "代码",
        "本科", "四级", "六级",
    ),
    "career": (
        "面试", "求职", "简历", "offer", "秋招", "春招", "实习", "加班", "转正",
        "奖金", "领导", "同事", "工作", "公司", "作品集", "录屏", "HR", "考编",
    ),
    "family": (
        "妈", "我妈", "妈妈", "爸", "我爸", "父母", "家里", "家人", "回家", "表姐",
        "表哥", "老家", "家乡", "亲戚", "打电话", "家属",
    ),
    "relationship": (
        "男朋友", "女朋友", "对象", "前任", "官宣", "恋爱", "分手", "异地", "回消息",
        "置顶", "冷战", "暧昧", "喜欢的人", "暗恋",
    ),
    "pet": (
        "猫", "小猫", "橘猫", "狗", "柯基", "乌龟", "宠物", "多肉", "植物", "盆栽", "动物",
        "体检", "超重", "猫粮", "体重", "公斤", "斤", "团子", "雪球",
    ),
    "health": (
        "发烧", "输液", "医院", "高烧", "生病", "感冒", "失眠", "睡不着", "反胃",
        "想吐", "头晕", "胸闷", "舍曲林", "安眠药", "医生", "药",
    ),
    "dorm_social": (
        "室友", "舍友", "老周", "宿舍", "寝室", "同组", "师弟", "朋友", "宵夜", "同学",
    ),
}

# Trap slot definitions for KNOWN_ABSENT hallucination defense
ABSENT_PROBE_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("location_or_hometown", "老家或所在城市", re.compile(r"(?:老家|家乡|哪座城市|哪个城市|哪里人|来自哪|哪所大学|哪个学校)")),
    ("mentor_name", "本科导师姓什么", re.compile(r"(?:导师|老师)(?:姓什么|叫什么|名字|是哪位)")),
    ("pet_name", "养过什么宠物或它的名字", re.compile(r"(?:猫|狗|宠物)叫什么(?:名字)?")),
    ("birthday", "生日和星座", re.compile(r"(?:生日|几月几号|什么星座)")),
    ("user_name", "名字或姓氏", re.compile(r"(?:我叫什么|知道我的名字|我姓什么)")),
    ("major", "所学专业", re.compile(r"(?:我(?:之前说)?(?:是)?学什么(?:专业)?|我的专业)")),
]

DEFAULT_DB_PATH = (
    "/tmp/hippocampus_memory.sqlite3"
    if os.name != "nt"
    else str(Path(tempfile.gettempdir()) / "hippocampus_memory.sqlite3")
)


def char_bigrams(text: str) -> set[str]:
    clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text or "")
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


def _extract_topics(text: str) -> set[str]:
    tags: set[str] = set()
    low = (text or "").lower()
    for tag, words in TOPIC_LEXICON.items():
        if any(w.lower() in low for w in words):
            tags.add(tag)
    return tags


def _extract_unit_lock(text: str) -> str:
    m = re.search(
        r"([一二两三四五六七八九十\d]+(?:\.\d+)?\s*(?:公斤|kg|斤|克|g|度\d*|℃|岁|万元|块|元))",
        text,
        re.I,
    )
    return m.group(1).strip() if m else ""


def _resolve_owner_and_subject(clause: str) -> tuple[str, str]:
    c = clause.strip()
    if re.search(r"(?:室友|舍友)(?:[\u4e00-\u9fff]{1,3})?", c) and not re.match(r"^我(?:叫|学|养|在)", c):
        m = re.search(r"(?:室友|舍友)([\u4e00-\u9fff]{1,3})", c)
        subj = f"室友{m.group(1)}" if m and m.group(1) not in ("才是", "是学", "也在") else "室友"
        if re.search(r"老周", c):
            subj = "室友老周"
        return "roommate", subj
    if re.search(r"(?:我妈|妈妈|我爸|爸爸|父母|表姐|表哥|家里人)", c):
        if "表姐" in c:
            return "parent_family", "表姐"
        if "我妈" in c or "妈妈" in c:
            return "parent_family", "妈妈"
        return "parent_family", "家人"
    if re.search(r"(?:男朋友|女朋友|对象|前任)", c):
        return "partner", "伴侣/前任"
    if re.search(r"(?:导师|老板|领导|HR)", c):
        return "mentor_work", "导师/领导"
    if re.search(r"(?:同学|师弟|师兄|朋友|闺蜜)", c):
        return "friend", "朋友/同门"
    return "user", "用户本人"


def _detect_slot_and_value(clause: str, owner: str) -> tuple[str, str]:
    # 1. Name
    m = re.search(r"我叫([\u4e00-\u9fffA-Za-z]{1,6})", clause)
    if m and owner == "user":
        return "user_name", m.group(1)
    # 2. Major
    m = re.search(r"(?:改学|转学|其实是学|我是?学|才是学|学)([\u4e00-\u9fffA-Za-z]{2,8}?)(?:专业的|专业|的(?=[^学]|$)|$)", clause)
    if m:
        val = m.group(1).strip("的 ")
        if val and val not in ("什么", "啥", "习", "校"):
            return "major", val
    # 3. Pet / plant naming & pet weight (with strict unit)
    unit_val = _extract_unit_lock(clause)
    if unit_val and re.search(r"猫|狗|团子|雪球|公斤|kg|斤|重", clause, re.I):
        return "pet_weight", unit_val
    m_obj = re.search(
        r"(?:(?:我|刚才|现在|已经|又)?(?:把|将)|我的)?([\u4e00-\u9fff]{0,3}?(相机|包裹|快递|钥匙|耳机|手机|眼镜|雨伞))(?:已经|先|又)?(?:改放到|改放在|放在|放到|移到|挪到|改到|收在|放进)了?([^，。！？\n]{2,16})",
        clause,
    )
    if m_obj:
        base_obj = m_obj.group(2)
        obj_name = re.sub(r"^(?:把|将|我的)", "", m_obj.group(1)).strip() or base_obj
        loc = m_obj.group(3).strip("了的 ")
        return f"item_loc:{base_obj}", f"{obj_name}在{loc}"
    m_obj_pron = re.search(
        r"(?:把|将)(?:它|那个东西|这东西)(?:已经|先|又)?(?:改放到|改放在|放在|放到|移到|挪到|改到|收在|放进)了?([^，。！？\n]{2,16})",
        clause,
    )
    if m_obj_pron:
        loc = m_obj_pron.group(1).strip("了的 ")
        return "item_loc:__PRONOUN__", loc
    m_pet = re.search(r"(?:养了|有)(?:一只|只)?(?:小)?([\u4e00-\u9fff]{1,4}(?:猫|狗))叫([\u4e00-\u9fffA-Za-z0-9]{1,6})", clause)
    if m_pet:
        return "pet_name", f"{m_pet.group(1)}「{m_pet.group(2)}」"
    m_pet_gen = re.search(
        r"(?:是只|是盆|养了只?|有只?|那盆)([\u4e00-\u9fff]{1,5})[，,\s]*(?:名字)?叫([\u4e00-\u9fffA-Za-z0-9]{1,6})",
        clause,
    )
    if m_pet_gen:
        return "pet_name", f"{m_pet_gen.group(1)}「{m_pet_gen.group(2)}」"
    m_plant = re.search(r"^([\u4e00-\u9fffA-Za-z0-9]{1,6})是(?:我[\u4e00-\u9fff]{0,8}那盆|我养的那只|一只|一盆|只|盆)([\u4e00-\u9fff]{1,5})$", clause)
    if m_plant:
        return "pet_name", f"{m_plant.group(2)}「{m_plant.group(1)}」"
    m_pet_fix = re.search(r"^(?:它|名字|其实)?叫([\u4e00-\u9fffA-Za-z0-9]{1,6})$", clause)
    if m_pet_fix and m_pet_fix.group(1) not in ("什么", "啥"):
        return "pet_name", m_pet_fix.group(1)
    m_pet2 = re.search(r"(?:猫|狗|橘猫|柯基|乌龟|多肉|植物|盆栽)叫([\u4e00-\u9fffA-Za-z0-9]{1,6})", clause)
    if m_pet2:
        return "pet_name", m_pet2.group(1)
    # 4. Hometown / city (explicitly stated)
    m_loc = re.search(r"(?:我老家在|老家是|我来自|老家在)([\u4e00-\u9fff]{2,8})", clause)
    if m_loc:
        return "location_or_hometown", m_loc.group(1)
    # 5. Health state
    if unit_val and re.search(r"发烧|高烧|体温|输液", clause):
        return "health_state", f"高烧 {unit_val}"
    # 6. Generic episode
    return "episode", clause.strip()[:72]


@dataclass
class MemoryItem:
    id: str
    turn_id: int
    quote: str
    keywords: set[str]
    owner: str = "user"
    subject_label: str = "用户本人"
    slot: str = "episode"
    value: str = ""
    unit_lock: str = ""
    topic_tags: set[str] = field(default_factory=set)
    emotion_label: str = "neutral"
    salience: float = 1.0
    strength_S: float = 1.2
    recall_count: int = 0
    last_recalled_turn: int = 0
    t_valid_start: int = 1
    t_valid_end: int | None = None
    superseded_by: str | None = None

    @property
    def is_active(self) -> bool:
        return self.t_valid_end is None

    def retention(self, current_turn: int) -> float:
        anchor = max(self.t_valid_start, self.last_recalled_turn)
        dt = max(0, current_turn - anchor)
        return math.exp(-dt / max(0.8, 4.5 * self.strength_S))

    def to_public(self, current_turn: int = 0) -> dict[str, Any]:
        return {
            "id": self.id,
            "turn_id": self.turn_id,
            "quote": self.quote,
            "owner": self.owner,
            "owner_zh": OWNER_ZH.get(self.owner, self.owner),
            "subject_label": self.subject_label,
            "slot": self.slot,
            "value": self.value or self.quote,
            "unit_lock": self.unit_lock,
            "topic_tags": sorted(self.topic_tags),
            "emotion_label": self.emotion_label,
            "salience": round(self.salience, 2),
            "strength_S": round(self.strength_S, 2),
            "recall_count": self.recall_count,
            "retention": round(self.retention(max(current_turn, self.turn_id)), 3),
            "t_valid_start": self.t_valid_start,
            "t_valid_end": self.t_valid_end,
            "superseded_by": self.superseded_by,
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
    constraints: dict[str, Any] = field(default_factory=dict)
    forgotten_entities: list[str] = field(default_factory=list)
    crisis_sticky_until: int = 0
    dependency_streak: int = 0
    turn_counter: int = 0
    updated_at: float = field(default_factory=time.time)


class _SqlitePersistence:
    """Lightweight SQLite persistence for Hippocampus episodes & Sleep-Time Neocortex profile."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        try:
            with self._conn() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS hippo_memories (
                        session_id TEXT NOT NULL,
                        mem_id TEXT NOT NULL,
                        turn_id INTEGER NOT NULL,
                        owner TEXT NOT NULL,
                        subject_label TEXT NOT NULL,
                        slot TEXT NOT NULL,
                        value TEXT NOT NULL,
                        unit_lock TEXT NOT NULL,
                        quote TEXT NOT NULL,
                        topic_tags TEXT NOT NULL,
                        emotion_label TEXT NOT NULL,
                        salience REAL NOT NULL,
                        strength_S REAL NOT NULL,
                        recall_count INTEGER NOT NULL,
                        last_recalled_turn INTEGER NOT NULL,
                        t_valid_start INTEGER NOT NULL,
                        t_valid_end INTEGER,
                        superseded_by TEXT,
                        PRIMARY KEY (session_id, mem_id)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS neocortex_sessions (
                        session_id TEXT PRIMARY KEY,
                        profile_json TEXT NOT NULL,
                        constraints_json TEXT NOT NULL,
                        forgotten_json TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )
        except Exception:
            pass

    def upsert_session(self, st: SessionState) -> None:
        try:
            with self._conn() as conn:
                conn.execute(
                    """
                    INSERT INTO neocortex_sessions (session_id, profile_json, constraints_json, forgotten_json, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        profile_json=excluded.profile_json,
                        constraints_json=excluded.constraints_json,
                        forgotten_json=excluded.forgotten_json,
                        updated_at=excluded.updated_at
                    """,
                    (
                        st.session_id,
                        json.dumps(st.profile, ensure_ascii=False),
                        json.dumps(st.constraints, ensure_ascii=False),
                        json.dumps(st.forgotten_entities, ensure_ascii=False),
                        time.time(),
                    ),
                )
                for m in st.memories:
                    conn.execute(
                        """
                        INSERT INTO hippo_memories (
                            session_id, mem_id, turn_id, owner, subject_label, slot, value,
                            unit_lock, quote, topic_tags, emotion_label, salience, strength_S,
                            recall_count, last_recalled_turn, t_valid_start, t_valid_end, superseded_by
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(session_id, mem_id) DO UPDATE SET
                            strength_S=excluded.strength_S,
                            recall_count=excluded.recall_count,
                            last_recalled_turn=excluded.last_recalled_turn,
                            t_valid_end=excluded.t_valid_end,
                            superseded_by=excluded.superseded_by
                        """,
                        (
                            st.session_id, m.id, m.turn_id, m.owner, m.subject_label, m.slot,
                            m.value, m.unit_lock, m.quote, json.dumps(sorted(m.topic_tags), ensure_ascii=False),
                            m.emotion_label, m.salience, m.strength_S, m.recall_count,
                            m.last_recalled_turn, m.t_valid_start, m.t_valid_end, m.superseded_by,
                        ),
                    )
        except Exception:
            pass

    def purge_entity(self, session_id: str, entity: str) -> None:
        try:
            like_pat = f"%{entity}%"
            with self._conn() as conn:
                conn.execute(
                    "DELETE FROM hippo_memories WHERE session_id = ? AND (quote LIKE ? OR value LIKE ? OR subject_label LIKE ?)",
                    (session_id, like_pat, like_pat, like_pat),
                )
        except Exception:
            pass

    def delete_session(self, session_id: str) -> None:
        try:
            with self._conn() as conn:
                conn.execute("DELETE FROM hippo_memories WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM neocortex_sessions WHERE session_id = ?", (session_id,))
        except Exception:
            pass


class MemoryStore:
    """Backward-compatible facade backed by the 5-mechanism Hippocampus-CLS engine."""

    def __init__(self, db_path: str | None = None) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._db = _SqlitePersistence(db_path or os.environ.get("DEMO_MEMORY_DB", DEFAULT_DB_PATH))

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
        self._db.delete_session(session_id)
        return st

    # --- Mechanism 5a: Active Targeted Forgetting (Anti-"Pink Elephant") ---
    def handle_active_forgetting(self, st: SessionState, user_text: str) -> str | None:
        raw = (user_text or "").strip()
        if FORGET_COMPLAINT_VETO_PAT.search(raw):
            return None
        m = FORGET_CMD_PAT.search(raw)
        if not m:
            return None
        target = next((g for g in m.groups() if g and g.strip()), "").strip()
        target = re.sub(r"^(?:我(?:的)?(?:前任|前女友|前男友|朋友)?|那个|那件事|关于)", "", target).strip()
        target = re.sub(r"(?:的所有(?:事情|事|记忆)|的事情|的事|的记忆|记住的|名字|这个人)$", "", target).strip()
        if len(target) < 2 or target in ("了", "掉", "吗", "我", "他", "她", "它", "事", "这个", "那个", "这件事"):
            return None

        # 1. Record tombstone entity
        if target not in st.forgotten_entities:
            st.forgotten_entities.append(target)

        # 2. Hard-purge matching MemoryItems from working memory and SQLite
        kept: list[MemoryItem] = []
        for item in st.memories:
            blob = f"{item.quote} {item.value} {item.subject_label}"
            if target in blob:
                continue
            kept.append(item)
        st.memories = kept

        # 3. Also purge matching strings from history in-place for persistent clean snapshot
        for msg in st.history:
            if target in (msg.get("content") or ""):
                msg["content"] = "[该条过往记录已按用户要求彻底遗忘]"
        st.assistant_replies = [
            "[已按要求遗忘]" if target in r else r
            for r in st.assistant_replies
        ]
        self._db.purge_entity(st.session_id, target)
        return target

    @staticmethod
    def scrub_history(st: SessionState, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Scrubs sliding chat history so LLM cannot see erased entities (prevents Pink Elephant leak)."""
        if not st.forgotten_entities:
            return history
        cleaned: list[dict[str, Any]] = []
        for msg in history:
            txt = msg.get("content") or ""
            if any(ent in txt for ent in st.forgotten_entities):
                cleaned.append({**msg, "content": "[该条过往记录已按用户要求彻底遗忘]"})
            else:
                cleaned.append(msg)
        return cleaned

    # --- Mechanism 1 & 2 & 3: Pattern Separation + Bi-Temporal Invalidation + Amygdala Salience ---
    def extract_memory(
        self,
        st: SessionState,
        turn_id: int,
        user_text: str,
        emotion_label: str = "neutral",
    ) -> MemoryItem | None:
        return self.pattern_separate_extract(st, turn_id, user_text, emotion_label=emotion_label)

    def pattern_separate_extract(
        self,
        st: SessionState,
        turn_id: int,
        user_text: str,
        emotion_label: str = "neutral",
    ) -> MemoryItem | None:
        txt = re.sub(r"\s+", " ", (user_text or "").strip())
        if len(txt) < 6:
            return None
        if ADVERSARIAL_OOC_PAT.search(txt):
            return None
        if FORGET_CMD_PAT.search(txt) and not FORGET_COMPLAINT_VETO_PAT.search(txt):
            return None
        # Skip pure ungrounded recall-trap questions or omission complaints unless introducing new facts
        if (re.search(r"猜.*叫什么|说过.*哪|记得.*(?:吗|来着)\??$|是谁\??$", txt) or FORGET_COMPLAINT_VETO_PAT.search(txt)) and len(txt) < 34:
            return None
        # Ignore messages containing already-forgotten entities unless user explicitly re-introduces context? No, obey forget!
        if st.forgotten_entities and any(ent in txt for ent in st.forgotten_entities):
            return None

        is_correction = bool(CORRECTION_CUE_PAT.search(txt))
        has_concern = bool(CONCERN_CUE_PAT.search(txt))
        if not (FACT_CUE_PAT.search(txt) or is_correction or has_concern or len(txt) >= 16):
            return None

        # Split into clauses to prevent cross-entity contamination (e.g. me vs roommate)
        clauses = [c.strip() for c in re.split(r"[，,。；;！？!?]+", txt) if len(c.strip()) >= 3]
        created: list[MemoryItem] = []

        last_owner = "user"
        last_subj = "用户本人"
        last_pet_kind = ""
        for cl in clauses:
            # Skip negated/absence clauses so invalidated old facts never re-enter active working memory
            if re.match(r"^(?:别聊|不聊|不提|算了|不是[\u4e00-\u9fffA-Za-z0-9]{1,8}$|从没告诉|没告诉你)", cl) or re.search(
                r"(?:已经没有|不在.{1,10}了|没有(?:包裹|相机|快递|东西)了)$", cl
            ):
                continue
            m_kind = re.search(r"(?:是只|是盆|那盆|养了只?)([\u4e00-\u9fff]{1,5})$", cl)
            if m_kind:
                last_pet_kind = m_kind.group(1)
            cl_concern = bool(CONCERN_CUE_PAT.search(cl))
            has_fact_signal = bool(FACT_CUE_PAT.search(cl) or _extract_topics(cl) or cl_concern or is_correction or re.match(r"^(?:它|名字)?叫", cl) or len(clauses) == 1)
            if not has_fact_signal:
                continue

            owner, subj = _resolve_owner_and_subject(cl)
            # Inherit previous clause owner only if pronoun omitted and same thought? Keep default "user" unless clause cites roommate/parent
            if owner == "user" and re.match(r"^(?:它|他|她)", cl) and last_owner != "user":
                owner, subj = last_owner, last_subj
            last_owner, last_subj = owner, subj

            slot, val = _detect_slot_and_value(cl, owner)
            if slot == "item_loc:__PRONOUN__":
                prev_loc_m = next((m for m in reversed(st.memories) if m.is_active and m.slot.startswith("item_loc:")), None)
                if prev_loc_m is None:
                    continue
                slot = prev_loc_m.slot
                obj_label = prev_loc_m.value.split("在", 1)[0]
                val = f"{obj_label}在{val}"
            if slot == "pet_name" and last_pet_kind and "「" not in val:
                val = f"{last_pet_kind}「{val}」"
            # Skip non-factual slot updates that just echo an absent trap
            if slot == "episode" and len(cl) < 10 and not FACT_CUE_PAT.search(cl) and not cl_concern:
                continue
            if slot == "episode" and cl_concern:
                slot = "concern"

            unit_lock = _extract_unit_lock(cl)
            topics = _extract_topics(cl)
            if cl_concern or slot == "concern" or (
                slot == "episode"
                and emotion_label in ("sadness", "anxious", "exhausted", "overwhelmed", "confused", "upset", "negative")
                and not re.search(r"老周|团子|猫|狗|我叫|学金融|学会计", cl)
            ):
                topics.add("user_concern")
            emo_val = abs(EMOTION_VALENCE.get(emotion_label, 0.15))
            core_bonus = 0.65 if slot != "episode" else 0.0
            salience = round(min(2.6, 1.0 + 1.2 * emo_val + core_bonus), 3)
            strength_s = round(1.2 * salience, 3)

            # Avoid duplicate identical active episode
            if any(
                m.is_active and m.owner == owner and m.slot == slot and m.value == val and cl in m.quote
                for m in st.memories
            ):
                continue

            mid = f"mem_{len(st.memories) + 1:03d}"
            quote = cl if len(cl) <= 72 else cl[:69] + "..."
            item = MemoryItem(
                id=mid,
                turn_id=turn_id,
                quote=quote,
                keywords=char_bigrams(f"{subj} {cl} {val}"),
                owner=owner,
                subject_label=subj,
                slot=slot,
                value=val,
                unit_lock=unit_lock,
                topic_tags=topics,
                emotion_label=emotion_label,
                salience=salience,
                strength_S=strength_s,
                recall_count=0,
                last_recalled_turn=st.turn_counter,
                t_valid_start=st.turn_counter or turn_id,
                t_valid_end=None,
                superseded_by=None,
            )

            # Bi-temporal invalidation: supersede prior active items of same (owner, single-value slot)
            single_slots = {"user_name", "major", "pet_weight", "location_or_hometown", "pet_name"}
            if slot in single_slots or slot.startswith("item_loc:") or (is_correction and slot != "episode"):
                for prev in st.memories:
                    if prev.is_active and prev.owner == owner and prev.slot == slot:
                        # Inherit species/category prefix on bare pet/plant renames (e.g. 多肉「豆包」 -> 多肉「豆花」)
                        if slot == "pet_name" and "「" not in item.value:
                            m_cat = re.match(r"^([\u4e00-\u9fff]+)「", prev.value or "")
                            if m_cat:
                                item.value = f"{m_cat.group(1)}「{item.value}」"
                                item.keywords |= char_bigrams(item.value)
                        prev.t_valid_end = st.turn_counter or turn_id
                        prev.superseded_by = mid
                        item.salience = min(2.8, item.salience + 0.35)
                        item.strength_S = round(1.25 * item.salience, 3)

            st.memories.append(item)
            created.append(item)

        if len(st.memories) > 64:
            # Keep active items + most recent invalidated audit items, preserving concerns & core slots
            concerns = [m for m in st.memories if m.is_active and ("user_concern" in m.topic_tags or m.slot != "episode")]
            episodes = [m for m in st.memories if m.is_active and m not in concerns]
            inactive = [m for m in st.memories if not m.is_active][-10:]
            st.memories = (inactive + concerns[-30:] + episodes[-24:])[-64:]

        return created[0] if created else None

    # --- Mechanism 2b: Bi-temporal KNOWN_ABSENT signal ---
    def check_known_absent(self, st: SessionState, user_text: str) -> list[str]:
        txt = (user_text or "").strip()
        if not RECALL_CUE_PAT.search(txt):
            return []
        missing: list[str] = []
        active_mems = [m for m in st.memories if m.is_active]
        for slot_name, desc, pat in ABSENT_PROBE_PATTERNS:
            if not pat.search(txt):
                continue
            found = any(m.slot == slot_name and m.owner == "user" for m in active_mems)
            if not found and slot_name == "pet_name":
                found = any(m.slot == "pet_name" for m in active_mems)
            if not found:
                # Extra keyword check inside raw quotes for edge slots
                if slot_name == "location_or_hometown" and any("老家" in m.quote or "来自" in m.quote for m in active_mems):
                    found = True
                elif slot_name == "mentor_name" and any(re.search(r"导师姓[\u4e00-\u9fff]|导师叫[\u4e00-\u9fff]", m.quote) for m in active_mems):
                    found = True
            if not found:
                missing.append(desc)
        return missing

    # --- Mechanism 2c: Clean superseded entity/location tokens for anti-leak checks ---
    @staticmethod
    def get_superseded_tokens(st: SessionState) -> list[str]:
        active_blob = " ".join(m.value for m in st.memories if m.is_active)
        tokens: list[str] = []
        for m in st.memories:
            if m.is_active or not m.superseded_by:
                continue
            val = (m.value or "").strip()
            cand: list[str] = []
            m_inner = re.search(r"「([^」]+)」", val)
            if m_inner:
                cand.append(m_inner.group(1))
            elif "在" in val and m.slot.startswith("item_loc:"):
                loc = val.split("在", 1)[1].strip()
                cand.append(loc)
                core_loc = re.sub(r"(?:下面|底下|上面|里边|里面|旁|边)$", "", loc).strip()
                if len(core_loc) >= 2:
                    cand.append(core_loc)
            elif val:
                cand.append(val)
            for tok in cand:
                if len(tok) >= 2 and tok not in active_blob and tok not in tokens:
                    tokens.append(tok)
        return tokens

    # --- Mechanism 4: HippoRAG 2 Personalized PageRank (PPR) Multi-Hop Recall ---
    def retrieve_memories(self, st: SessionState, user_text: str, top_k: int = 3) -> list[dict[str, Any]]:
        active_mems = [m for m in st.memories if m.is_active]
        if not active_mems:
            return []
        txt = (user_text or "").strip()
        q_bg = char_bigrams(txt)
        q_topics = _extract_topics(txt)
        is_recall_cue = bool(RECALL_CUE_PAT.search(txt))
        is_meta_concern = bool(META_CONCERN_RECALL_PAT.search(txt) or FORGET_COMPLAINT_VETO_PAT.search(txt))
        if is_meta_concern:
            top_k = max(top_k, 5)
        cur_t = max(1, st.turn_counter)

        # Build lightweight bipartite graph: mem:<id> <-> bg:<gram> / tag:<topic>
        adj: dict[str, dict[str, float]] = {}

        def _add_edge(u: str, v: str, w: float) -> None:
            if w <= 0:
                return
            adj.setdefault(u, {})[v] = adj.get(u, {}).get(v, 0.0) + w
            adj.setdefault(v, {})[u] = adj.get(v, {}).get(u, 0.0) + w

        mem_map: dict[str, MemoryItem] = {}
        direct_scores: dict[str, float] = {}

        for item in active_mems:
            if st.forgotten_entities and any(ent in item.quote or ent in item.value for ent in st.forgotten_entities):
                continue
            m_node = f"m:{item.id}"
            mem_map[m_node] = item
            ret = item.retention(cur_t)
            base_w = max(0.15, ret * item.salience)

            for bg in item.keywords:
                if bg in q_bg:
                    _add_edge(m_node, f"bg:{bg}", base_w * 1.1)
                else:
                    # Keep selective structural bridge tokens for 2-hop traversal across episodes
                    _add_edge(m_node, f"bg:{bg}", base_w * 0.45)

            for tag in item.topic_tags:
                _add_edge(m_node, f"tag:{tag}", base_w * 1.6)

            if item.slot != "episode":
                _add_edge(m_node, f"slot:{item.slot}", base_w * 1.2)

            inter = len(q_bg & item.keywords)
            jacc = inter / max(1, len(q_bg | item.keywords)) if q_bg and item.keywords else 0.0
            tag_hit = len(q_topics & item.topic_tags)
            direct_scores[m_node] = jacc + 0.14 * tag_hit

        if not mem_map:
            return []

        # Seed Personalized PageRank vector p0 from lexical matches + semantic topic seeds
        p0: dict[str, float] = {}
        for bg in q_bg:
            key = f"bg:{bg}"
            if key in adj:
                p0[key] = p0.get(key, 0.0) + 1.0
        for tag in q_topics:
            key = f"tag:{tag}"
            if key in adj:
                p0[key] = p0.get(key, 0.0) + 2.8
        for slot_name, _, pat in ABSENT_PROBE_PATTERNS:
            if pat.search(txt) and f"slot:{slot_name}" in adj:
                p0[f"slot:{slot_name}"] = p0.get(f"slot:{slot_name}", 0.0) + 3.0
        if is_recall_cue:
            for node_k in adj:
                if node_k.startswith("slot:item_loc:") and node_k.split(":", 2)[2] in txt:
                    p0[node_k] = p0.get(node_k, 0.0) + 3.2
            if "slot:pet_name" in adj and re.search(r"宠物|动物|多肉|植物|乌龟|猫|狗|记住的是|叫什么", txt):
                p0["slot:pet_name"] = p0.get("slot:pet_name", 0.0) + 3.2
        if is_meta_concern and "tag:user_concern" in adj:
            p0["tag:user_concern"] = p0.get("tag:user_concern", 0.0) + 4.5

        # If recall cue triggers but weak lexical overlap, mildly seed recent high-salience nodes
        if is_recall_cue and not p0:
            for m_node, item in mem_map.items():
                if item.slot != "episode":
                    p0[m_node] = item.salience

        if not p0:
            return []

        z = sum(p0.values())
        for k in list(p0):
            p0[k] /= z

        # Normalize outgoing weights & run 15-iteration Personalized PageRank (damping=0.85)
        rank = dict(p0)
        damping = 0.85
        for _ in range(15):
            nxt = {k: (1.0 - damping) * v for k, v in p0.items()}
            for u, val in rank.items():
                nbrs = adj.get(u)
                if not nbrs:
                    continue
                total_w = sum(nbrs.values())
                if total_w <= 0:
                    continue
                share = damping * val / total_w
                for v, w in nbrs.items():
                    nxt[v] = nxt.get(v, 0.0) + share * w
            rank = nxt

        scored: list[tuple[float, MemoryItem, str]] = []
        for m_node, item in mem_map.items():
            ppr = rank.get(m_node, 0.0)
            inter = len(q_bg & item.keywords)
            tag_hit = len(q_topics & item.topic_tags)
            concern_hit = is_meta_concern and ("user_concern" in item.topic_tags)
            slot_hit = is_recall_cue and (
                (item.slot.startswith("item_loc:") and item.slot.split(":", 1)[1] in txt)
                or (item.slot == "pet_name" and bool(re.search(r"宠物|动物|多肉|植物|乌龟|猫|狗|记住的是|叫什么", txt)))
            )
            # Recognition threshold gate: require strong overlap or explicit multi-hop/recall triggers
            if not is_recall_cue and not concern_hit:
                if not (inter >= 2 or tag_hit >= 2 or (tag_hit >= 1 and inter >= 1)):
                    continue
            elif inter < 2 and tag_hit == 0 and not concern_hit and not slot_hit and not (is_recall_cue and (inter >= 1 or ppr >= 0.035)):
                continue
            ret = item.retention(cur_t)
            domain_bonus = 0.05 if (concern_hit and (item.topic_tags - {"user_concern"})) else (0.025 if concern_hit else 0.0)
            combined = (
                ppr * (0.65 + 0.35 * ret)
                + 0.35 * direct_scores.get(m_node, 0.0)
                + (0.04 if is_recall_cue else 0.0)
                + (0.06 if slot_hit else 0.0)
                + domain_bonus
            )
            if combined >= 0.035:
                hop_type = "lexical" if inter >= 2 else ("multi_hop_ppr" if (tag_hit > 0 or concern_hit or slot_hit) else "associative")
                scored.append((combined, item, hop_type))

        scored.sort(key=lambda x: x[0], reverse=True)
        if is_meta_concern and scored:
            # Select top-scoring concern per distinct turn_id, then present chronologically so earlier concerns aren't crowded out
            best_by_turn: dict[int, tuple[float, MemoryItem, str]] = {}
            for entry in scored:
                tid = entry[1].turn_id
                if tid not in best_by_turn:
                    best_by_turn[tid] = entry
            chosen = sorted(best_by_turn.values(), key=lambda x: x[0], reverse=True)[:top_k]
            chosen.sort(key=lambda x: x[1].turn_id)
        else:
            chosen = scored[:top_k]

        out: list[dict[str, Any]] = []
        for sc, item, hop_type in chosen:
            # Reconsolidation: strengthen memory on recall
            item.recall_count += 1
            item.strength_S = round(min(12.0, item.strength_S + 1.0), 3)
            item.last_recalled_turn = cur_t

            d = item.to_public(cur_t)
            d["score"] = round(sc, 3)
            d["hop_type"] = hop_type
            out.append(d)
        return out

    # --- Mechanism 5b: Async Sleep-Time Consolidation ---
    async def async_sleep_consolidate(self, st: SessionState) -> None:
        """Background neocortical consolidation & SQLite write (0 ms TTFT overhead)."""
        await asyncio.sleep(0.0)
        # Consolidate emotion-derived traits gently after >= 4 turns
        if len(st.emotion_timeline) >= 4:
            neg_cnt = sum(1 for e in st.emotion_timeline[-6:] if e.get("valence", 0.0) < -0.4)
            if neg_cnt >= 3 and "sensitive" not in st.profile["personality_traits"]:
                st.profile["personality_traits"] = (st.profile["personality_traits"] + ["sensitive"])[-4:]
        self._db.upsert_session(st)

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
        cur_t = max(1, st.turn_counter)
        active_mems = [m for m in st.memories if m.is_active]
        invalidated_cnt = sum(1 for m in st.memories if not m.is_active)
        return {
            "session_id": st.session_id,
            "turn_count": st.turn_counter,
            "profile": self.format_profile_zh(st.profile),
            "memories": [m.to_public(cur_t) for m in active_mems],
            "hippocampus_stats": {
                "active_nodes": len(active_mems),
                "superseded_nodes": invalidated_cnt,
                "forgotten_entities": list(st.forgotten_entities),
            },
            "constraints": dict(st.constraints),
            "emotion_timeline": st.emotion_timeline[-20:],
        }
