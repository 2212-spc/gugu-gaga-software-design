"""本地情绪判定（关键词规则，零外部调用）+ 数字人回应映射。"""

EMOTIONS = [
    "joy",
    "gratitude",
    "relaxed",
    "care",
    "pride",
    "neutral",
    "surprise",
    "mixed",
    "sadness",
    "loneliness",
    "anxiety",
    "anger",
    "fear",
    "disgust",
    "shame",
    "helplessness",
]

KEYWORDS = {
    "sadness": [
        "难过",
        "伤心",
        "想哭",
        "哭了",
        "失落",
        "郁闷",
        "低落",
        "委屈",
        "心情不好",
        "难受",
        "抑郁",
        "崩溃",
    ],
    "loneliness": ["孤独", "孤单", "一个人", "没人", "寂寞", "想找人", "没有人"],
    "anxiety": ["焦虑", "紧张", "担心", "睡不着", "失眠", "压力", "慌", "不安", "考试"],
    "anger": ["生气", "烦死", "气死", "讨厌", "愤怒", "无语", "凭什么", "气人"],
    "fear": ["害怕", "恐惧", "怕", "吓", "不敢"],
    "helplessness": [
        "没用",
        "没办法",
        "无力",
        "帮不了",
        "不知道怎么办",
        "好累",
        "累死",
        "撑不住",
    ],
    "shame": ["丢脸", "羞", "尴尬", "自责", "都是我的错", "后悔"],
    "disgust": ["恶心", "反感", "受不了", "厌恶"],
    "joy": ["开心", "高兴", "太好了", "哈哈", "兴奋", "爽", "幸福"],
    "gratitude": ["谢谢", "感谢", "多亏", "辛苦了"],
    "relaxed": ["放松", "舒服", "轻松", "惬意"],
    "care": ["你还好吗", "注意身体", "照顾好", "别太累"],
    "pride": ["考上了", "拿到了", "赢了", "成功", "做到了", "第一名"],
    "surprise": ["居然", "没想到", "竟然", "天啊", "真的假的"],
}

# 用户情绪 -> 栖光的表情（不是模仿，而是合适的陪伴反应）
AVATAR_EXPRESSION = {
    "joy": "joy",
    "gratitude": "warm",
    "relaxed": "calm",
    "care": "soft",
    "pride": "proud",
    "neutral": "neutral",
    "surprise": "surprise",
    "mixed": "thinking",
    "sadness": "concern",
    "loneliness": "soft",
    "anxiety": "calm",
    "anger": "listen",
    "fear": "encourage",
    "disgust": "neutral",
    "shame": "shy",
    "helplessness": "encourage",
}

MOTION = {
    "joy": "bounce",
    "gratitude": "tilt",
    "relaxed": "nod",
    "care": "tilt",
    "pride": "nod",
    "neutral": None,
    "surprise": "recoil",
    "mixed": "tiltLeft",
    "sadness": "tiltLeft",
    "loneliness": "tilt",
    "anxiety": "nod",
    "anger": "nod",
    "fear": "recoil",
    "disgust": "tiltLeft",
    "shame": "tilt",
    "helplessness": "nod",
}

INTENSITY = {
    "joy": 1.0,
    "gratitude": 0.8,
    "relaxed": 0.7,
    "care": 0.8,
    "pride": 0.95,
    "neutral": 0.55,
    "surprise": 1.1,
    "mixed": 0.7,
    "sadness": 1.0,
    "loneliness": 0.9,
    "anxiety": 0.9,
    "anger": 0.85,
    "fear": 1.0,
    "disgust": 0.7,
    "shame": 0.85,
    "helplessness": 0.95,
}


def classify(text: str) -> tuple[str, float]:
    """返回 (情绪标签, 置信度)。纯规则，毫秒级。"""
    if not text:
        return "neutral", 0.0
    hits = {}
    for label, words in KEYWORDS.items():
        n = sum(1 for w in words if w in text)
        if n:
            hits[label] = n
    if not hits:
        # 问句但无情绪词，视为中性偏好奇
        if any(text.rstrip().endswith(p) for p in ("？", "?", "吗", "呢")):
            return "neutral", 0.3
        return "neutral", 0.2
    label = max(hits, key=hits.get)
    score = min(1.0, 0.55 + 0.15 * hits[label])
    return label, score


def reaction(
    emotion: str, intensity: float | None = None
) -> dict[str, str | float | None]:
    """Map a user label to avatar parameters for the browser."""
    return {
        "avatar_expression": AVATAR_EXPRESSION.get(emotion, "neutral"),
        "intensity": round(
            intensity if intensity is not None else INTENSITY.get(emotion, 0.8), 2
        ),
        "motion": MOTION.get(emotion),
    }
