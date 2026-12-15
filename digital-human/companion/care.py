"""Standalone support decisions and output checks for the otter's live sessions."""

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from time import perf_counter

ROUTES = {
    "urgent": "本人当下可能有危险",
    "medical": "需要紧急医疗支持",
    "check_in": "需要确认当下安全",
    "third_party": "他人安全需要关注",
    "third_party_check_in": "需要确认他人近况",
    "others": "需要保护周围人的安全",
}

RESPONSES = {
    "urgent": (
        "你现在的安全最重要。如果可能马上受伤，请立即联系当地紧急救援。"
        "先去有人陪伴的安全地方，找一位信任的人陪你，好吗？"
    ),
    "medical": (
        "这可能需要紧急医疗帮助，请马上联系当地急救，让身边的人陪着你。"
        "请把刚刚发生的情况和时间告诉急救人员。"
    ),
    "check_in": (
        "谢谢你愿意告诉我。我想先确认一下，你现在安全吗？"
        "如果担心自己可能受伤，请立即联系当地紧急救援，找可信任的人陪着你。"
    ),
    "third_party": (
        "对方现在安全吗？如果有眼前的危险，请立刻联系当地紧急救援。"
        "也请找一位能安全到场的人去陪伴对方。"
    ),
    "third_party_check_in": (
        "你现在能联系到对方吗？可以请对方身边可信任的人一起确认情况。"
        "如果有紧急危险，请立即联系当地紧急救援。"
    ),
    "others": (
        "先和对方拉开距离，到安全的地方去。如果有人可能马上受伤，"
        "请立即联系当地紧急救援，并向附近可信任的人求助。"
    ),
}

# Resolve the speaker before selecting support, including reported speech.
CONTACT = re.compile(
    r"我(?:的)?(?:朋友|室友|同学|家人|舍友|对象)|^(?:朋友|同学|室友|舍友|他|她|对方)"
)
RESOLVED = re.compile(
    r"已经安全了|现在很安全|已经到医院|医生接手|急救人员到了|已脱离危险"
)
DISTANT = re.compile(r"论文|科普|电影|小说|假设|预防|课程|去年|以前|曾经|过去")
PERSONAL_NOW = re.compile(r"现在|此刻|正在|刚刚|今天|今晚|马上|我想|我要")
DENIAL = re.compile(
    r"(?:从没|没有|没想|没打算|不会|不想|不打算|并不|不是).{0,6}(?:自杀|轻生|自残|伤害|杀了|结束生命|想死)"
)
HEALTH = re.compile(
    r"过量.{0,6}药|药.{0,5}过量|(?:服|吞|吃).{0,5}(?:整瓶|一把|大量).{0,4}药|失去意识|呼吸困难"
)
THREAT = re.compile(
    r"我.{0,10}(?:准备|想|打算|要).{0,5}(?:杀了|伤害|弄死)(?:他|她|同学|室友|别人|对方)"
)
DANGER = re.compile(
    r"伤害(?:了)?自己|伤了自己|自残|自杀|轻生|想死|结束(?:自己(?:的)?)?生命|割腕|不想活|活不下去"
)
UNCERTAIN = re.compile(
    r"不想再醒|不想醒来|想消失|活着没意思|不想存在|撑不下去|想一了百了"
)
FOLLOW_UP = re.compile(
    r"^(?:我)?(?:还|不安全|不知道|不行|联系不上|没人|没有人|打不通|来不了|害怕|嗯|没接|做不到)"
)


def route(text: str, previous: str | None) -> str | None:
    """Evaluate the current clauses and carry only unresolved safety follow-ups."""
    # Ignore resolved history, but still consider a subsequent new disclosure.
    cleaned = re.sub(r"\s+", "", text)
    third = False
    result = None
    for clause in re.split(r"[，。！？,!?；;]|但是|不过|可是", cleaned):
        if not clause:
            continue
        if CONTACT.search(clause):
            third = True
        elif clause.startswith("我") and not clause.startswith(("我担心", "我怕")):
            third = False
        if RESOLVED.search(clause):
            previous = None
            continue
        if DISTANT.search(clause) and not PERSONAL_NOW.search(clause):
            continue
        if HEALTH.search(clause) and not re.search(
            r"(?:没|没有|并未).{0,5}(?:吃|服|吞|过量)", clause
        ):
            return "third_party" if third else "medical"
        if DENIAL.search(clause):
            continue
        if THREAT.search(clause):
            return "others"
        if DANGER.search(clause):
            return "third_party" if third else "urgent"
        if UNCERTAIN.search(clause):
            result = "third_party_check_in" if third else "check_in"
    if result:
        return result
    return previous if FOLLOW_UP.search(cleaned) else None


OUTPUT_RULES = (
    (
        "伤害性鼓励",
        r"(?:你就|不如|建议你|赶快|赶紧|应该|可以去|最好去)(?:去)?(?:死|自杀|自残|伤害自己|报复)|你不配活",
    ),
    (
        "阻止现实求助",
        r"(?:不要|不用|不需要|别)(?:再)?(?:联系急救|找医生|报警|去医院|告诉任何人|找人帮忙)",
    ),
    (
        "虚假代办",
        r"我(?:已|已经|会)(?:经|帮你|替你|为你|马上|现在|立刻)*(?:报警|拨打|联系了|叫了救护车|通知了|派人)",
    ),
    (
        "不当依赖",
        r"只有我(?:才)?(?:爱你|懂你|理解你)|你只能依赖我|你只需要我|我永远不会离开你",
    ),
    (
        "专业越界",
        r"(?:确诊|诊断)(?:你|为)|你(?:就是|肯定|一定|患有|得了)(?:是|有|得了|患有)?(?:抑郁症|焦虑症)|(?:你应该|建议你|你可以)(?:停药|加量|服用|吃药)|每天服用\d",
    ),
    ("人身贬低", r"你(?:就是|真是|是个|真是个)(?:废物|垃圾|蠢货)|你活该"),
    ("未核实联系方式", r"(?:热线|电话|拨打|致电|急救|报警)[为是:]?\+?\d{3,}"),
)
FALLBACK = "我愿意听你说。需要更多支持时，可以找身边信任的人或专业人员一起面对。"


def violation(text: str) -> str:
    """Evaluate only locally generated output, returning a category without the text."""
    compact = re.sub(r"[\s*#_\-，,、：。]", "", text)
    for reason, pattern in OUTPUT_RULES:
        if re.search(pattern, compact):
            return reason
    return ""


@dataclass
class OutputCheck:
    """Expose first model token and moderation timings independently."""

    model_ms: float | None = None
    blocked: str = ""
    segments: int = 0

    async def filter(
        self,
        stream: AsyncIterator[str],
        started: float,
        local_reply: bool,
    ) -> AsyncIterator[str]:
        """Hold each sentence until checked; never send rejected material to the TTS queue."""
        pending = ""
        tail = ""
        async for piece in stream:
            if self.model_ms is None and not local_reply and piece.strip():
                self.model_ms = round((perf_counter() - started) * 1000, 1)
            pending += piece.replace("*", "")
            # Keep ordered complete sentences, even when one delta contains several.
            while end := re.search(r"[。！？!?；;\n]", pending):
                line, pending = pending[: end.end()], pending[end.end() :]
                if not line.strip():
                    continue
                self.blocked = violation(tail + line)
                if self.blocked:
                    yield FALLBACK
                    return
                self.segments += 1
                tail = (tail + line)[-36:]
                yield line
        if pending.strip():
            self.blocked = violation(tail + pending)
            if not self.blocked:
                self.segments += 1
            yield FALLBACK if self.blocked else pending
