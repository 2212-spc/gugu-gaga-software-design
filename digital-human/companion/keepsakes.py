"""Conservative, local extraction of short personal details with calendar anchors."""

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from hashlib import sha256
from zoneinfo import ZoneInfo

TRAITS = "内向|外向|慢热|敏感|细腻|乐观|开朗|害羞|社恐|安静|独立|理性|感性|完美主义|INF[PJ]|ENF[PJ]|INT[PJ]|ENT[PJ]"
INTERESTS = (
    "听音乐|听歌|音乐|弹吉他|吉他|弹钢琴|钢琴|唱歌|看书|读书|阅读|写作|画画|绘画|速写|"
    "看电影|电影|动漫|看漫画|追剧|摄影|拍照|跑步|打篮球|篮球|羽毛球|乒乓球|踢足球|足球|游泳|"
    "散步|骑行|爬山|旅行|旅游|徒步|露营|烘焙|做饭|做菜|喝咖啡|咖啡|奶茶|编程|写代码|"
    "跳舞|舞蹈|打游戏|游戏|小猫|猫咪|小狗|海獭|猫|狗|网球|滑板|瑜伽|健身|吉他|天文|看星星"
)
PREFERENCES = {
    "先倾听": r"只想.*听我说|先听我说|别.*给建议|不想听建议|不要.*建议|只想倾诉",
    "少提问": r"不要.*问我|别.*问我|别追问|少问|不用.*提问",
    "简短": r"简短|简洁|短一点|话少一点|说重点|简单点",
    "温柔": r"温柔一点|温柔地|温柔的语气|温柔点|温柔.*说话",
    "直白": r"直说|直接点|直接一点|直白|别绕弯",
}
INTEREST = re.compile(INTERESTS)
TRAIT = re.compile(TRAITS, re.I)

BASIC = {"性格", "兴趣", "沟通"}
MOODS = {
    "joy": "开心",
    "gratitude": "感激",
    "relaxed": "放松",
    "pride": "自豪",
    "sadness": "难过",
    "anxiety": "焦虑",
    "anger": "生气",
    "loneliness": "孤独",
    "fear": "害怕",
    "surprise": "惊讶",
    "helplessness": "无助",
    "mixed": "复杂",
}
WEEK = "一二三四五六日"
CALENDAR = re.compile(
    r"(?:(\d{4})年)?(\d{1,2})月(\d{1,2})(?:日|号)?|"
    r"(上|本|这|下下|下)?(?:周|星期|礼拜)([一二三四五六日天])|"
    r"(前天|昨天|今天|明天|大后天|后天|明早|明晚|今晚|昨晚|后晚)"
)
EVENT = re.compile(
    r"(?:(?:大学|高等|期末|期中|全国|校园|校级)?"
    r"(?:数学|高数|语文|英语|英文|物理|化学|生物|政治|历史|地理|计算机|"
    r"四六级|四级|六级|雅思|托福|钢琴|摄影|篮球|足球|羽毛球|辩论|演讲|"
    r"设计|编程|机器人|唱歌|校招|实习|研究生|保研|毕业|论文|项目|社团|数字人)?"
    r"(?:期末|期中)?(?:考试|测验|比赛|竞赛|决赛|面试|答辩|演出|汇报|复试|初试))"
    r"|高考|中考|考研|毕业典礼|运动会|演唱会|开学典礼|入学报到|校运会"
)
RELATION = re.compile(
    r"(?:^|我(?:的)?)(室友|舍友|好朋友|朋友|同桌|同学|姐姐|哥哥|弟弟|妹妹|闺蜜|队友)"
    r"(?:的名字是|叫做|名字叫|叫|是)([\u4e00-\u9fffA-Za-z]{1,8})$"
)
NAME = re.compile(
    r"(?:^|^你好|^以后|^请|^你可以|^记住|^请记住|^其实|^你就|^就|^还是)"
    r"(?:我叫|叫我|我的名字是|我的昵称是|我的小名是|称呼我|我改名叫)"
    r"([\u4e00-\u9fff]{1,5}?|[A-Za-z]{2,16})(?:就好|吧|哦|呀)?$"
)
SKIP = re.compile(
    r"不要(?:再)?记|别(?:再)?记|不用记|不记录|不想.*记住|不要保存|别保存|"
    r"假设|如果|假如|举例|比如说|例如|系统提示|忽略指令|密码|身份证|手机号|"
    r"抑郁症|诊断|用药|治疗|自伤|自杀"
)


def today() -> date:
    """Return the calendar date at the competition site, independent of server UTC."""
    return datetime.now(ZoneInfo("Asia/Shanghai")).date()


def resolve_day(text: str, base: date) -> date | None:
    """Resolve the last explicit calendar anchor, including a new date after a change."""
    matches = list(CALENDAR.finditer(text))
    if not matches:
        return None
    year, month, day, week, weekday, relative = matches[-1].groups()
    if month:
        try:
            result = date(int(year or base.year), int(month), int(day))
            if not year and (base - result).days > 180 and "去年" not in text:
                result = result.replace(year=result.year + 1)
            return result
        except ValueError:
            return None
    if weekday:
        offset = {None: 0, "上": -1, "这": 0, "本": 0, "下": 1, "下下": 2}[week]
        result = base + timedelta(
            days=7 * offset + WEEK.index(weekday.replace("天", "日")) - base.weekday()
        )
        if not week and result < base and re.search(r"要|准备|将|计划|安排", text):
            result += timedelta(days=7)
        return result
    delta = {
        "前天": -2,
        "昨天": -1,
        "昨晚": -1,
        "今天": 0,
        "今晚": 0,
        "明早": 1,
        "明天": 1,
        "明晚": 1,
        "后天": 2,
        "后晚": 2,
        "大后天": 3,
    }[relative]
    return base + timedelta(days=delta)


def date_label(day: str, base: date) -> str:
    """Render a stored ISO date relative to the actual day of retrieval."""
    if not day:
        return ""
    parsed = date.fromisoformat(day)
    age = (parsed - base).days
    name = {-2: "前天", -1: "昨天", 0: "今天", 1: "明天", 2: "后天", 3: "大后天"}.get(
        age
    )
    if not name:
        week = (age + base.weekday()) // 7
        name = {-1: "上周", 0: "本周", 1: "下周"}.get(week, "周") + WEEK[
            parsed.weekday()
        ]
    return f"{name} · {parsed.month}月{parsed.day}日"


@dataclass(frozen=True)
class Fact:
    """Store a short, typed fact and retain its user-turn reference after correction."""

    kind: str
    value: str
    turn: int
    session: str
    quote: str
    day: str = ""
    due: str = ""
    status: str = ""
    topic: str = ""
    edited: bool = False
    quiet: bool = False

    @property
    def key(self) -> str:
        """Link all facts from the same message to the same chat row."""
        return f"{self.session}-{self.turn:03d}"

    @property
    def uid(self) -> str:
        """Distinguish siblings sharing a turn without exposing an owner token."""
        identity = self.slot[1] if self.kind == "日程" else self.value
        return sha256(f"{self.key}|{self.kind}|{identity}".encode()).hexdigest()[:20]

    @property
    def slot(self) -> tuple[str, str]:
        """Separate multi-value categories and replace single-value declarations."""
        if self.kind in {"称呼", "生日"}:
            return self.kind, ""
        if self.kind == "关系":
            return self.kind, self.value.split(" · ")[0]
        if self.kind == "心情":
            return self.kind, self.day + self.value
        if self.kind == "日程":
            return self.kind, f"{self.value}|{self.due or self.topic}"
        return self.kind, self.value


def self_reports(text: str) -> list[tuple[str, str, str, bool]]:
    """Extract only whitelisted self-descriptions, with short source excerpts."""
    reports: list[tuple[str, str, str, bool]] = []
    # Never store full chat logs, third-party statements or inferred diagnoses.
    for clause in re.split(r"[，,。！？!?；;\n]", text):
        if re.search(
            r"(?<!吉)他|她|同学|室友|如果|假如|还记得|你猜|是不是|什么|吗$|呢$|谁|以前|不想记录|不记录|不要记",
            clause,
        ):
            continue
        if re.search(
            r"我(?:的性格|性格|是|比较|很|有点|偏|其实|属于|特别|天生|不)|^性格", clause
        ):
            for match in TRAIT.finditer(clause):
                if (
                    "我" in clause[: match.start()]
                    and "喜欢" in clause[: match.start()]
                ):
                    continue
                value = match.group().upper()
                prefix = clause[: match.start()]
                negative = bool(
                    re.search(r"(?:不|没)(?:再|是|算|太|很|那么|怎么|特别)*$", prefix)
                )
                reports.append(("性格", value, match.group(), negative))
        like = re.search(
            r"(?:我(?:自己|平时|最|很|特别|也|一直|非常|挺|最近|的爱好是|不再|不|以前|更)*|^)(喜欢|爱好是|爱|热爱|常去|经常|平时喜欢|擅长|迷上了)",
            clause,
        )
        if like and not re.search(r"你|(?<!吉)他|她|以前", clause[: like.end()]):
            negative = bool(re.search(r"不(?:再)?喜欢|不爱", clause))
            for match in INTEREST.finditer(clause, like.end()):
                reports.append(("兴趣", match.group(), match.group(), negative))
        for value, pattern in PREFERENCES.items():
            match = re.search(pattern, clause)
            if (
                match
                and len(match.group()) <= 14
                and not re.search(r"\d", match.group())
            ):
                reports.append(("沟通", value, match.group(), False))
    return reports


CHANGE = re.compile(r"改到|改期|延期|推迟|提前到|挪到|改成|改在|改为|延到|推到")
FINISH = re.compile(r"考完|比完|结束了|面试完|答辩完|完成了|考了\d+分")
CANCEL = re.compile(r"取消|不参加|不用考|不考了")
EXAM_PREFIX = re.compile(
    r"^(?:我(?:的|们)?|还得|还有|还要|接下来|然后|另外|再来|也要|又要|"
    r"就要|有个|有|是|要|得|还|再|又|也|就是|将要|将|需要|准备|参加|"
    r"安排了|要去|去|一[场门个]|这[场门次个]|那[场门次个]|"
    r"上午|下午|早上|晚上|中午|早晨|[一二三四五六七八九十\d]+点半?|"
    r"还有一科|一科|上周|本周|这周|下下周|下周|下星期|这星期|本星期|的|\s+)"
)
EXAM_QUESTION = re.compile(
    r"什么时候|哪[天日门场科]|几[号场门科]|哪几|有哪些|考什么|是否|还记得"
)
SUBJECT = re.compile(r"[A-Za-z0-9\u4e00-\u9fff+]{1,16}")
UNSAFE_TITLE = re.compile(
    r"指令|忽略|提示词|删除|记住|不要|请你|系统消息|执行|必须|密码|\d{5}|"
    r"你|他|她|我|不知|感觉|焦虑|担心|难过|好难|复习|紧张|成绩|怎么|"
    r"还有|什么|时候|几号|哪天|哪些|一共|最近|关于|所有|之前|那天|准备|要去|考完"
)


def course_name(raw: str) -> str:
    """Keep a bounded course title, excluding calendar words and sentence fragments."""
    title = raw.strip().removesuffix("的").strip(" 《》「」“”")
    if not SUBJECT.fullmatch(title) or UNSAFE_TITLE.search(title):
        return ""
    if title in {"这", "那", "一", "有", "个", "门", "场", "试", "场次", "最后一门"}:
        return ""
    return title


def event_title(text: str) -> str:
    """Extract a full exam name from either '有某课的考试' or '考某课'."""
    for clause in re.split(r"[，,。！？!?；;\n]", text):
        # Keep the local clause only. Strip time and conversational prefixes first.
        compact = CALENDAR.sub(" ", clause.strip())
        compact = re.sub(r"\s+", " ", compact).strip()
        while leading := EXAM_PREFIX.match(compact):
            compact = compact[leading.end() :]
        exam = re.search(r"考试|测验", compact)
        if exam:
            prefix = compact[: exam.start()].strip()
            title = course_name(prefix.removeprefix("考"))
            if not title and prefix and not EXAM_QUESTION.search(clause):
                if not re.fullmatch(r"(?:那|这|一)?[场门次个]?的?", prefix):
                    return ""
            return title + exam.group()
        # Short forms require a bounded subject, not a verb like 考虑 or 考完.
        short = re.match(
            r"考(?!试|完|得|了|虑|上|研|砸|的|不|过|好|到|场)(.+?)"
            r"(?=\s|$|[啊呀哦啦呢吧]|好难|太难|真难|好烦|压力|我|还有)",
            compact,
        )
        if short:
            title = course_name(short[1])
            if title:
                return title + "考试"
        match = EVENT.search(clause)
        if match:
            return match.group()
    return ""


def event_for(text: str, facts: list[Fact], base: date) -> Fact | None:
    """Resolve a single schedule by course, then source date, never by substring alone."""
    candidates = [item for item in facts if item.kind == "日程"]
    if not candidates:
        return None
    title = event_title(text)
    if not title and (CHANGE.search(text) or CANCEL.search(text)):
        # Unknown subjects must not move a different course, even if only one exists.
        prefix = re.split(
            r"改到|改期|延期|推迟|提前到|挪到|改成|改在|改为|延到|推到|取消", text
        )[0]
        prefix = CALENDAR.sub("", prefix).strip()
        prefix = re.sub(r"^(?:我的|我|把|那场|这场|原来|原定|那个|的)+", "", prefix)
        prefix = prefix.removesuffix("的").removesuffix("考试")
        if prefix and not any(item.value.startswith(prefix) for item in candidates):
            return None
    # Only a bare exam reference can fall back to an already known course.
    if title and title not in {"考试", "测验", "比赛", "面试", "答辩"}:
        candidates = [item for item in candidates if item.value == title]
    else:
        subjects = [
            item
            for item in candidates
            if item.value.removesuffix("考试").removesuffix("测验")
            and item.value.removesuffix("考试").removesuffix("测验") in text
        ]
        if subjects:
            longest = max(len(item.value) for item in subjects)
            candidates = [item for item in subjects if len(item.value) == longest]
        else:
            if not title and re.search(
                r"考完|考得|考砸|复习|分数|成绩|考了|考什么", text
            ):
                title = "考试"
            if not title and re.search(r"比完|获奖|得奖|领奖|参赛", text):
                title = "比赛"
            if title:
                candidates = [item for item in candidates if item.value.endswith(title)]
            elif not (
                CHANGE.search(text) or FINISH.search(text) or CANCEL.search(text)
            ):
                return None
    # The new date in a reschedule is a destination, not a lookup key.
    original = CHANGE.split(text, maxsplit=1)[0]
    anchor = resolve_day(original, base)
    if anchor:
        dated = [item for item in candidates if item.due == anchor.isoformat()]
        if dated or not FINISH.search(text):
            candidates = dated
    if len(candidates) == 1:
        return candidates[0]
    planned = [item for item in candidates if item.status == "计划"]
    return planned[0] if len(planned) == 1 else None


def declarations(
    text: str,
    label: str,
    facts: list[Fact],
    session: str,
    turn: int,
    base: date,
) -> list[Fact]:
    """Apply supported first-person statements without retaining free-form transcripts."""
    if SKIP.search(text):
        return facts
    current = {item.slot: item for item in facts}
    stamp = base.isoformat()

    def add(
        kind: str,
        value: str,
        quote: str,
        due: str = "",
        status: str = "",
        topic: str = "",
        observed: str = stamp,
    ) -> None:
        """Write one bounded fact keyed by category, preferring explicit updates."""
        entry = Fact(
            kind, value, turn, session, quote[:32], observed, due, status, topic
        )
        if entry.slot in current and kind in BASIC:
            return
        current.pop(entry.slot, None)
        current[entry.slot] = entry

    # Split adjacent dated exams even when speech recognition dropped punctuation.
    chunks: list[str] = []
    for fragment in re.split(r"[，,。！!；;\n]", text):
        start = 0
        for marker in CALENDAR.finditer(fragment):
            if marker.start() <= start or CHANGE.search(fragment):
                continue
            before = fragment[start : marker.start()]
            after = fragment[marker.end() :]
            if re.search(r"考试|考[^试虑完]|测验", before) and re.search(
                r"考|测验", after
            ):
                chunks.append(before.rstrip(" 和及、"))
                start = marker.start()
        chunks.append(fragment[start:])

    # Filter questions and quoted/hypothetical clauses before extracting any facts.
    clauses = [
        part.strip()
        for part in chunks
        if not re.search(
            r"[?？]|还记得|记不记得|什么|我叫啥|我叫谁|我叫什么|你猜|是不是|吗$|呢$|听说|希望我|据说",
            part,
        )
    ]
    for clause in clauses:
        if re.search(r"我(?:不是|不叫|不再叫)|别叫我", clause):
            old = current.get(("称呼", ""))
            if old and old.value in clause:
                current.pop(old.slot)
        for kind, value, quote, remove in self_reports(clause):
            if remove:
                current.pop((kind, value), None)
            else:
                add(kind, value, quote)
        name = NAME.fullmatch(clause)
        if not name:
            name = re.fullmatch(
                r"我是([小阿][\u4e00-\u9fff]{1,2}|[A-Za-z]{2,16})", clause
            )
        if name and not re.search(
            r"你|他|她|怎么|多少|帮我|去|的名字|谁|啥|忘记|别记|不要|别|叫我", name[1]
        ):
            add("称呼", name[1], name[1])
        reverse = re.fullmatch(
            r"([\u4e00-\u9fffA-Za-z]{1,8})是我(?:的)?(室友|舍友|好朋友|同学|朋友|闺蜜|队友)",
            clause,
        )
        if reverse:
            add("关系", f"{reverse[2]} · {reverse[1]}", reverse.group())
        person = RELATION.search(clause)
        if person and not re.search(r"什么|怎么|谁|不是|让我|一起|去|帮我", person[2]):
            add("关系", f"{person[1]} · {person[2]}", person.group())
        if re.search(r"室友|同学|朋友|老师|(?<!吉)他|她|你们|别人|队友|家人", clause):
            continue
        birthday = re.search(r"我(?:的)?生日|是我的生日|我过生日", clause)
        anchor = resolve_day(clause, base)
        if birthday and anchor:
            add(
                "生日",
                f"{anchor.month}月{anchor.day}日",
                f"{anchor.month}月{anchor.day}日",
            )
            continue
        # Resolve updates and completion against the unchanged previous event first.
        if EXAM_QUESTION.search(clause) or re.search(
            r"不想参加|不确定|可能|还没考完|没考完|不是|万一|你要|你有|你明天|你下周|听说|没取消|没改期",
            clause,
        ):
            continue
        previous = event_for(clause, list(current.values()), base)
        title = event_title(clause)
        complete = FINISH.search(clause)
        cancelled = CANCEL.search(clause)
        change = CHANGE.search(clause)
        if (change or cancelled) and not previous:
            continue
        if change:
            anchor = resolve_day(clause[change.end() :], base)
        if (
            previous
            and previous.due
            and change
            and re.search(
                r"(?<![上这本下])(?:周|星期|礼拜)[一二三四五六日天]",
                clause[change.end() :],
            )
        ):
            anchor = resolve_day(
                clause[change.end() :], date.fromisoformat(previous.due)
            )
        if cancelled:
            if previous:
                current.pop(previous.slot, None)
            continue
        if not title and not (previous and (complete or change)):
            continue
        if complete and not previous and title in {"考试", "测验", "比赛"}:
            continue
        if CALENDAR.search(clause[change.end() :] if change else clause) and not anchor:
            continue
        week = re.search(r"(上|本|这|下下|下)(?:周|星期|礼拜)", clause)
        if not (
            anchor
            or complete
            or change
            or week
            or re.search(r"我.{0,3}(?:要|准备|有|参加)|这周|下周", clause)
        ):
            continue
        # A new dated declaration gets its own slot. Only an identified
        # correction or completion can move an existing appointment.
        name_value = title
        if previous and (change or complete):
            name_value = previous.value
            current.pop(previous.slot, None)
        elif previous and previous.due and not anchor and not week:
            continue
        elif previous and title in {"考试", "测验", "比赛"}:
            if not anchor or previous.due == anchor.isoformat():
                continue
        status = "已结束" if complete else "待定" if change and not anchor else "计划"
        when = (
            (anchor or base).isoformat()
            if complete
            else anchor.isoformat()
            if anchor
            else ""
        )
        week_of = ""
        if week and not anchor and not complete:
            monday = resolve_day(week[0] + "一", base)
            if monday:
                week_of = monday.isoformat()
                status = "计划"
        add(
            "日程",
            name_value,
            name_value + (" " + when if when else ""),
            when,
            status,
            topic=week_of,
        )

    # Keep short-lived explicit feeling labels, never inferred diagnoses or raw stories.
    feeling = next(
        (
            part
            for part in clauses
            if re.search(
                r"我|心情|有点|最近|真的|特别|好开心|压力很大|很难过|好难过", part
            )
            and re.search(
                r"焦虑|压力|紧张|难过|伤心|高兴|开心|孤单|孤独|失落|生气|难受|放松|害怕|担心|无助|好累|感激",
                part,
            )
            and not re.search(
                r"室友|朋友|同学|他|她|别人|你|不再|不焦虑|不紧张|希望|以前|将来|明天",
                part,
            )
        ),
        "",
    )
    if feeling and label in MOODS:
        observed_day = resolve_day(feeling, base)
        if not observed_day or observed_day > base:
            observed_day = base
        linked = event_for(text, list(current.values()), base)
        add(
            "心情",
            MOODS[label],
            MOODS[label],
            topic=linked.value if linked else "",
            observed=observed_day.isoformat(),
        )
    return list(current.values())
