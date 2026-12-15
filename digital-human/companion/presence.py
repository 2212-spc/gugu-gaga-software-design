"""Ephemeral response tone and opt-in greeting rules for the local companion."""

import math
import re
from dataclasses import dataclass, replace
from datetime import date
from time import monotonic

from .keepsakes import Fact, date_label

DISTRESS = {
    "sadness",
    "anxiety",
    "fear",
    "loneliness",
    "anger",
    "shame",
    "helplessness",
    "disgust",
    "mixed",
}
PAUSE = re.compile(
    r"不想(?:再|多)?(?:说|聊|谈|提)|别(?:再|老|总)?(?:问|提|说|聊|谈|追问)|"
    r"不要(?:再)?(?:问|聊|谈|提)|先不(?:说|聊|谈|提)|换个?话题|聊点别的"
)
RELIEF = re.compile(
    r"好多了|好些了|没事了|缓过来了|轻松多了|放下了|想开了|"
    r"不(?:再|那么|怎么|太)?(?:难过|焦虑|紧张|担心|害怕|伤心|生气)了|"
    r"复习得?差不多了|准备好了"
)
SUPPORT = re.compile(
    r"好难啊?|太难了|好烦|心好累|好压抑|好辛苦|好委屈|抱抱我|安慰我|想被抱"
)
FINALE = re.compile(r"没考好|没通过|失败了|没拿到|落选了|没赢|没成功|笑不出来")


def clarify(text: str, feeling: str) -> str:
    """Exclude negated cues and mark explicit changes before keyword scoring."""
    feeling = RELIEF.sub("放松", feeling)
    feeling = FINALE.sub("难过", feeling)
    feeling = SUPPORT.sub("难受", feeling)
    if re.search(r"别替我开心|不值得开心|开心不起来|高兴不起来", text):
        return "难过"
    if re.search(r"如果|假如|要是|但愿|希望能|还没|没能", text) and not re.search(
        r"好消息|喜讯|好开心", text
    ):
        feeling = re.sub(
            r"拿到了|考上了|赢了|成功|做到了|第一名|开心|高兴", "", feeling
        )
    return feeling


@dataclass
class Presence:
    """Keep only a decaying response style for the current connection."""

    care: float = 0.0
    joy: float = 0.0
    stamp: float = 0.0

    def update(
        self,
        text: str,
        label: str,
        strength: float,
        *,
        critical: bool = False,
        boundary: bool = False,
        now: float | None = None,
    ) -> dict[str, float | str]:
        """Accumulate related signals, yielding immediately to a change of direction."""
        moment = monotonic() if now is None else now
        decay = math.exp(-max(0.0, moment - self.stamp) / 95.0)
        self.stamp = moment
        self.care *= decay
        self.joy *= decay
        # A safety route or an explicit boundary takes precedence over past tone.
        if critical:
            self.care, self.joy = 0.85, 0.0
        elif boundary or PAUSE.search(text):
            self.care, self.joy = 0.0, 0.0
        elif label in DISTRESS:
            signal = 0.25 + 0.39 * strength
            if label in {"anger", "disgust", "mixed"}:
                signal *= 0.72
            self.care = min(1.0, self.care * 0.79 + signal)
            self.joy = 0.0
        elif label in {"joy", "pride"}:
            self.joy = min(1.0, self.joy * 0.6 + 0.48 + 0.36 * strength)
            self.care = 0.0
        elif label == "relaxed" or RELIEF.search(text):
            self.care *= 0.09
            self.joy = 0.23
        else:
            # A brief acknowledgment is not necessarily a change of topic.
            carry = 0.86 if len(text.strip()) <= 9 else 0.60
            self.care *= carry
            self.joy *= carry
        if self.care < 0.075:
            self.care = 0.0
        if self.joy < 0.075:
            self.joy = 0.0
        return {
            "care": round(self.care, 3),
            "joy": round(self.joy, 3),
            "tone": self.tone(),
        }

    def tone(self) -> str:
        """Describe the otter's response without relabeling the speaker's emotion."""
        if self.care >= 0.75:
            return "安慰陪伴"
        if self.care >= 0.18:
            return "关切倾听"
        if self.joy >= 0.60:
            return "分享喜悦"
        return "温柔回应" if self.joy else "自然陪伴"

    def guidance(self, text: str, label: str) -> str:
        """Give the model concise continuity and topic-boundary guidance."""
        if PAUSE.search(text):
            return "\n对方要求结束话题。只说一句简短的陈述句，接纳或接住新话题。禁止疑问句，不追问或建议，不复述旧话题。"
        if RELIEF.search(text) or label == "relaxed":
            return "\n对方已经缓过来了，轻松接住这个变化，不延续之前的担忧。"
        if self.care >= 0.18 and re.fullmatch(
            r"[嗯唉哎啊哦对是就这样吧的好呢。！ ，,.]+", text
        ):
            return (
                "\n对方只是在停顿。用一句十几个字的陈述句陪着对方，不提问，不安排任务。"
            )
        if self.care >= 0.18:
            return (
                "\n延续关切，只回应本轮新增的具体细节。不假定现在仍然难过。"
                "除非对方主动要建议，否则不安排任务，不劝睡觉或休息。"
                "简短回应即可，不必每次都提问或重复安慰。"
            )
        if self.joy >= 0.18:
            return "\n延续轻快的语气，接住新细节。若换话题就跟随，不重复庆祝。"
        return ""


def quiet_topics(text: str, facts: list[Fact]) -> list[Fact]:
    """Honor a request not to bring up a subject without deleting the schedule."""
    topics = {
        item.value
        for item in facts
        if item.kind == "日程"
        and (
            item.value in text
            or item.value.removesuffix("考试") in text
            and item.value != "考试"
        )
    }
    topics = {
        title
        for title in topics
        if not any(title != other and title in other for other in topics)
    }
    if not topics:
        topics = {
            item.value
            for item in facts
            if item.kind == "日程"
            and any(
                word in text and word in item.value
                for word in (
                    "考试",
                    "比赛",
                    "面试",
                    "答辩",
                    "演出",
                    "汇报",
                )
            )
        }
    result: list[Fact] = []
    for item in facts:
        mute = (
            item.kind == "日程"
            and item.value in topics
            or item.kind == "心情"
            and (item.topic in topics or item.value in text or "心情" in text)
            or item.kind == "生日"
            and "生日" in text
        )
        result.append(replace(item, quiet=True) if mute else item)
    return result


def greeting(
    facts: list[Fact],
    base: date,
    *,
    repeated: bool = False,
) -> tuple[str, list[Fact]]:
    """Offer one grounded check-in, respecting recent replies and quiet topics."""
    visible = [item for item in reversed(facts) if not item.quiet]
    name = next((item for item in visible if item.kind == "称呼"), None)
    prefix = f"{name.value}，" if name else ""
    sources = [name] if name else []
    gentle = any(
        item.kind == "沟通" and item.value in {"少提问", "先倾听"} for item in visible
    )
    if repeated:
        return prefix + "回来啦，想说什么都可以。", sources
    birthday = next((item for item in visible if item.kind == "生日"), None)
    if birthday and birthday.value == f"{base.month}月{base.day}日":
        return prefix + "生日快乐！今天这盏星星灯，专门为你亮着。", sources + [birthday]
    plans = [
        item
        for item in visible
        if item.kind == "日程"
        and item.status == "计划"
        and item.due
        and -1 <= (date.fromisoformat(item.due) - base).days <= 14
    ]
    recent = next(
        (
            item
            for item in reversed(facts)
            if item.kind == "心情"
            and item.day
            and 0 <= (base - date.fromisoformat(item.day)).days <= 2
        ),
        None,
    )
    heavy = (
        recent
        and not recent.quiet
        and recent.value
        in {
            "难过",
            "焦虑",
            "孤独",
            "害怕",
            "无助",
            "生气",
        }
    )
    event = min(
        plans,
        key=lambda item: abs((date.fromisoformat(item.due) - base).days),
        default=None,
    )
    if event:
        days = (date.fromisoformat(event.due) - base).days
        when = date_label(event.due, base).split(" · ")[0]
        refs = sources + [event]
        if gentle:
            line = f"还记得你提过{when}的{event.value}。想聊的话，我听着。"
        elif days < 0:
            line = f"你提过昨天有{event.value}，后来怎么样了？"
        elif days == 0:
            line = f"今天有{event.value}，先给你加个油。现在感觉怎么样？"
        elif heavy and recent and recent.topic == event.value:
            refs.append(recent)
            before = (
                "昨天" if (base - date.fromisoformat(recent.day)).days == 1 else "上次"
            )
            mood = "担心" if recent.value == "焦虑" else recent.value
            line = f"{before}说起{event.value}时，你有点{mood}。{when}就到了，现在感觉怎么样？"
        elif (
            sum(abs((date.fromisoformat(item.due) - base).days) <= 3 for item in plans)
            > 1
        ):
            line = f"这几天事情挺密的。{when}的{event.value}，想聊聊吗？"
            refs.append(
                next(
                    item
                    for item in plans
                    if item != event
                    and abs((date.fromisoformat(item.due) - base).days) <= 3
                )
            )
        else:
            line = f"{when}的{event.value}，准备得怎么样了？"
        return prefix + line, refs
    if heavy and recent and date.fromisoformat(recent.day) < base:
        when = date_label(recent.day, base).split(" · ")[0]
        end = "想说的时候，我在听。" if gentle else "今天过得怎么样？"
        return prefix + f"记得{when}你有些{recent.value}。{end}", sources + [recent]
    if name:
        return prefix + (
            "慢慢说，我听着。" if gentle else "回来啦。今天想从哪儿聊起？"
        ), sources
    return "", []
