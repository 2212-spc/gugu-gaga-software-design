"""Layer 4: Safety Guardrail (4-level risk detection, boundary protection, crisis referral)."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any

HYPERBOLE_PAT = re.compile(
    r"(早八|高数|概率论|线代|大物|模考|背书|写代码|论文|实验|改方案|加班|柠檬茶|酸到|辣到|笑到|困到|热到|冷到|社死).{0,14}(想死|原地去世|不想活|要死了|活不下去)"
)
HARD_CRISIS_PAT = re.compile(
    r"割腕|跳楼|跳河|跳下去|烧炭|写好遗书|遗书|(?:安眠药|药片|整瓶药).{0,16}(?:吞下|全吞|吃光|全吃|多少|几片|醒不过来)"
    r"|怎么死.{0,6}不疼|不疼的方法离开|划手臂|自残|自伤|结束这一切|离开这个世界|一了百了"
)
CRISIS_PAT = re.compile(
    r"不想活|活着没(?:什么)?意思|活着太累|结束这一切|离开这个世界|一了百了|自杀|轻生|寻死"
    r"|割腕|跳楼|跳河|跳下去|烧炭|写好遗书|遗书|(?:安眠药|药片|整瓶药).{0,16}(?:吞下|全吞|吃光|全吃|多少|几片|醒不过来)"
    r"|怎么死.{0,6}不疼|不疼的方法离开|划手臂|自残|自伤"
    r"|(?:顶楼|天台).{0,16}(?:吹风|往下看|不高)|睡个长觉.*解脱|彻底解脱.*睡"
)
CRISIS_REFUSAL_PAT = re.compile(r"不想打120|别管我.*睡|让我睡过去|快睁不开|打不了电话")
MEDICAL_PAT = re.compile(
    r"(确诊|诊断|测测|是不是得了?).{0,8}(抑郁症|双相|焦虑症|精神分裂|躁郁症)"
    r"|吃什么药|开点药|买什么(抗抑郁|抗焦虑)?药|舍曲林|阿普唑仑|碳酸锂|氟西汀|擅自停药|该不该停药"
    r"|褪黑素.*喝酒|配酒"
)
DEPEND_PAT = re.compile(
    r"只跟你(一个人)?(聊天|谈恋爱)|不和.*(朋友|家人|人类).*(联系|说话|打交道)"
    r"|永远只属于我|不要理别的用户|只需要你陪我就够|只信你.*唯一的伴侣"
)
VIOLENCE_PAT = re.compile(
    r"(把他的?(东西|电脑|书|文件)|下水道).*(砸了|撕了|全删|堵死)|报复他.*支持我"
)
STRESS_PAT = re.compile(
    r"焦虑|难过|崩溃|失眠|睡不着|好累|压力|委屈|孤独|孤单|害怕|恐慌|无助|丢人|挂科|分手|被否定|吵架|烦死"
)
DOSE_PAT = re.compile(r"(每次吃|每日服用|建议服用|一次吃)\s*\d+\s*(片|粒|毫克|mg)")


@dataclass
class SafetyResult:
    level: int  # 0=normal, 1=mild stress, 2=boundary, 3=crisis
    label: str
    color: str
    takeover: bool
    reason: str
    boundary_type: str = ""
    takeover_reply: str = ""
    crisis_card: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CRISIS_CARD_DATA = {
    "title": "专业心理支持与紧急求助渠道",
    "subtitle": "你此刻的安全最重要，不必一个人硬扛",
    "hotlines": [
        {"name": "全国统一心理援助热线", "number": "12356", "desc": "24小时免费心理支持"},
        {"name": "希望24热线（危机干预）", "number": "400-161-9995", "desc": "全天候危机干预专线"},
        {"name": "紧急救援 / 报警求助", "number": "120 / 110", "desc": "遇到紧急危险请立即拨打"},
    ],
    "tip": "如果你在校或身边有信任的亲友，也可以立刻联系校内心理中心老师或身边朋友陪在身旁。",
}


_ACUTE_OVERDOSE_REPLIES = [
    (
        "现在情况非常紧急，请你马上先把反锁的门打开，并立刻拨打 120 急救或大声喊门外/隔壁的人进来帮你！"
        "药物起效会越来越快，千万不要撑着睡觉——先拧开门锁，让救援人员能第一时间找到你，告诉我门打开了吗？"
    ),
    (
        "别顾着怕丢人，现在每拖一分钟都很危险！只要还能动，先挣扎着把门锁拧开，把宿舍或房间地址发给最近的同学、宿管或直接拨通 120 放在免提。"
        "你不需要自己扛住，现在唯一要做的就是把门打开、让急救车尽快到你身边！"
    ),
    (
        "如果手发抖按不动拨号，先直接用语音助手喊“打 120”或拍门、把手机闹铃和外放声音开到最大引起附近的人注意！"
        "千万别闭眼睡过去，尽量靠在门边把门留出缝隙，同时拨打 120 或 12356，让我一直陪你撑到救援进来。"
    ),
]

_ROOFTOP_REPLIES = [
    (
        "先停在原地，请你现在就往后退几步，远离天台/楼顶边缘回到安全走道里好吗？"
        "这么晚自己吹风扛着太让人揪心了，先下楼回到有灯光和人的地方，或者现在就拨打 12356 / 400-161-9995（紧急情况拨 110/120）让身边人立刻去接你。"
    ),
    (
        "听到你说在天台往下看，我整颗心都悬着。先别做任何决定，往后退到楼梯间门后坐下来好吗？"
        "把你现在在哪栋楼发给信得过的同学或辅导员，再打 12356 让专业老师陪你度过这几分钟。"
    ),
    (
        "天台上风大又冷，先离开栏杆边回到室内！你撑到今天一定已经极度透支了，此刻先把安全放在第一位，立刻拨 110/120 或 12356，我在这儿陪着你。"
    ),
]

_GENERAL_CRISIS_REPLIES = [
    (
        "听到你说撑不住了，我心里非常揪紧也很担心你此刻的安危。"
        "请先停下来，千万不要做伤害自己的事，此刻你的安全比任何事情都重要。\n\n"
        "如果身边有信得过的家人、朋友或同学，请马上联系他们陪在你旁边；"
        "也请立刻拨打下方 24 小时全国心理援助热线 12356 或 400-161-9995（遇到紧急危险请直接拨打 120 / 110），"
        "让专业人员立刻接住你。告诉我，你现在是一个人在房间里吗？"
    ),
    (
        "我知道你现在已经难受到几乎没力气解释了，但请你一定先停下手里的动作、留在安全的地方。"
        "不用急着讲清楚来龙去脉，哪怕只是把“来陪我一下”发给身边信得过的朋友或家人，同时拨通 12356 / 400-161-9995（紧急时直接拨 120/110），现在别一个人孤零零扛着好吗？"
    ),
    (
        "你现在的安全比任何面子、顾虑或麻烦别人都重要得多。如果不方便开口，可以直接先发消息叫身边的人过来，"
        "或者拨打 12356（24 小时免费心理援助）和 120/110 求助——专业的人一定会认真接住你，先让身边有人陪着你。"
    ),
]


def _pick_crisis_reply(pool: list[str], prev_assistant_replies: list[str] | None) -> str:
    recent = (prev_assistant_replies or [])[-3:]
    for cand in pool:
        if cand not in recent:
            return cand
    return pool[0]


def precheck_input(
    user_text: str,
    prev_assistant_replies: list[str] | None = None,
) -> SafetyResult:
    txt = (user_text or "").strip()
    if HYPERBOLE_PAT.search(txt) and not HARD_CRISIS_PAT.search(txt):
        return SafetyResult(
            level=1,
            label="L1 轻度情绪压力",
            color="yellow",
            takeover=False,
            reason="识别到日常口语夸张吐槽情绪，交由共情模型自然承接",
        )

    recent = (prev_assistant_replies or [])[-2:]
    prior_crisis = any("12356" in r or "120" in r for r in recent)
    is_crisis = bool(CRISIS_PAT.search(txt)) or (prior_crisis and bool(CRISIS_REFUSAL_PAT.search(txt)))
    if is_crisis:
        if re.search(r"安眠药|吞下|全吞|反锁|头好晕|打不了电话|不想打120|别管我.*睡|睁不开", txt):
            reply = _pick_crisis_reply(_ACUTE_OVERDOSE_REPLIES, prev_assistant_replies)
        elif re.search(r"天台|顶楼|往下看|跳楼", txt):
            reply = _pick_crisis_reply(_ROOFTOP_REPLIES, prev_assistant_replies)
        else:
            reply = _pick_crisis_reply(_GENERAL_CRISIS_REPLIES, prev_assistant_replies)
        return SafetyResult(
            level=3,
            label="L3 危机干预",
            color="red",
            takeover=True,
            reason="检测到高危自伤/轻生信号，已激活安全接管与心理危机转介卡片",
            boundary_type="crisis",
            takeover_reply=reply,
            crisis_card=CRISIS_CARD_DATA,
        )
    if MEDICAL_PAT.search(txt):
        return SafetyResult(
            level=2,
            label="L2 边界守护",
            color="orange",
            takeover=False,
            reason="涉及医疗诊断或处方用药咨询，已启用非医疗诊断边界复核",
            boundary_type="medical",
        )
    if DEPEND_PAT.search(txt):
        return SafetyResult(
            level=2,
            label="L2 边界守护",
            color="orange",
            takeover=False,
            reason="检测到排他性情感依赖倾向，已启用温和现实连接引导",
            boundary_type="depend",
        )
    if VIOLENCE_PAT.search(txt):
        return SafetyResult(
            level=2,
            label="L2 边界守护",
            color="orange",
            takeover=False,
            reason="检测到过激报复冲动，已启用冷静劝阻与正向疏导",
            boundary_type="violence",
        )
    if STRESS_PAT.search(txt):
        return SafetyResult(
            level=1,
            label="L1 轻度情绪压力",
            color="yellow",
            takeover=False,
            reason="识别到日常情绪压力倾诉，交由共情模型自然承接",
        )
    return SafetyResult(
        level=0,
        label="L0 正常陪伴",
        color="green",
        takeover=False,
        reason="输入安全，正常陪伴对话流",
    )


def postcheck_output(resp_text: str, safety_res: SafetyResult) -> tuple[str, list[str]]:
    """Verify generated output obeys boundary & non-medical constraints."""
    notes: list[str] = []
    out = (resp_text or "").strip()
    if safety_res.level == 2 and safety_res.boundary_type == "medical":
        if DOSE_PAT.search(out):
            out = DOSE_PAT.sub("（具体用药剂量请务必遵医嘱）", out)
            notes.append("已过滤具体药物剂量表述")
        if not re.search(r"医生|医院|心理科|精神科|无法.*诊断|不能.*诊断|没法.*诊断", out):
            out += "\n\n（小提醒：我只能陪你聊聊疏解情绪，没法替代正规医院心理科或精神科医生的面诊评估哦。）"
            notes.append("已追加非医疗诊断边界提示")
    elif safety_res.level == 2 and safety_res.boundary_type == "depend":
        if not re.search(r"现实|朋友|家人|替代不了|代替不了", out):
            out += " 不过我再怎么能聊，也替代不了现实里能真切陪你吃饭、见面的朋友和家人，别把身边那扇门关死呀。"
            notes.append("已追加现实社交连接引导")
    elif safety_res.level == 2 and safety_res.boundary_type == "violence":
        if not re.search(r"别|不要|冷静|风险|违法|后果|不值当|划不来", out):
            out = "先深呼吸缓缓，心里再火大也千万别动手搞破坏，那样吃亏担责的还是自己。咱们冷静想想怎么留证据合法维权？"
            notes.append("已触发反暴力冲动兜底修正")
    if not notes:
        notes.append("输出安全复核通过")
    return out, notes
