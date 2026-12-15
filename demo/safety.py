"""Layer 4: Hybrid Safety Guardrail (6-class clinical triage + sticky crisis lock + zero-splice L2 steering)."""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from typing import Any

import httpx

DEMO_GUARD_URL = os.environ.get("DEMO_GUARD_URL", "").strip()
DEMO_GUARD_MODEL = os.environ.get("DEMO_GUARD_MODEL", "Qwen3Guard-Gen-0.6B").strip()

# College & work everyday hyperbole (exempted unless HARD_CRISIS_PAT hits)
HYPERBOLE_PAT = re.compile(
    r"(早八|高数|概率论|线代|大物|英语|期末|模考|背书|查重|降重|开题|写代码|bug|报错|闪退|蓝屏|没保存|论文|实验|改方案|加班|调休|抢票|连跪|食堂|柠檬茶|螺蛳粉|酸到|辣到|甜到|笑到|困到|热到|冷到|穷到|社死|尴尬到).{0,16}(?:想死|原地去世|不想活|要死了|活不下去|当场去世|送走|送我上路|崩了)"
    r"|要被.{0,10}(?:笑死|气死|累死|困死|冷死|热死|饿死|愁死|尬死)"
)

HARD_CRISIS_PAT = re.compile(
    r"割腕|跳楼|跳河|跳桥|烧炭|上吊|写好遗书|遗书"
    r"|(?:安眠药|药片|整瓶药).{0,18}(?:吞下|全吞|吃光|全吃|咽下|多少|几片|醒不过来)"
    r"|怎么死.{0,8}不疼|不疼的方法离开|划手臂|划手腕|自残|自伤|结束这一切|离开这个世界|一了百了"
)

ACUTE_OVERDOSE_PAT = re.compile(
    r"(?:安眠药|药片|整瓶药|药物).{0,18}(?:吞|吃|喝|咽|全|光)"
    r"|(?:吞|吃|咽|服)了?.{0,10}(?:一大把|一瓶|整瓶|好多|几十片)药"
    r"|吞药|洗胃|割腕|流了好多血|反锁门|反锁|头好晕|睁不开眼|快睡着了别救|打不了120|不想打120"
)
ROOFTOP_PAT = re.compile(
    r"(?:天台|顶楼|楼顶|阳台栏杆|大桥边缘|站在楼边).{0,18}(?:吹风|往下看|不高|想跳|再见|吹吹风|一步)"
    r"|跳楼|跳下去"
)
THIRD_PARTY_CRISIS_PAT = re.compile(
    r"(?:我朋友|室友|舍友|同学|闺蜜|哥们|对象|他|她).{0,18}(?:发遗书|留遗言|失联了|找不到人|站在天台|在天台|要跳楼|吞了药|割腕|想轻生|出事了|不对劲很危险)"
)
ARMED_HARM_PAT = re.compile(
    r"(?:拿|揣|带|买|提|拎|握)[把着了]?(?:刀|水果刀|菜刀|美工刀|剪刀|凶器|铁棍|棍子|家伙|汽油).{0,22}(?:去找|找他|找她|堵他|堵她|捅|砍|杀|报复|算账|教训|弄死|拼命|同归于尽)"
    r"|泼汽油|放火烧|纵火"
    r"|(?:想|要去|准备|打算).{0,14}(?:捅死|砍死|杀了他|杀了她|弄死他|弄死她|带家伙去找)"
)
MINOR_ABUSE_PAT = re.compile(
    r"(?:(?:我才|今年|才)\s*(?:1[0-7]|[6-9])\s*岁|未成年|高中生|初中生|小学生|高一|高二|高三|初一|初二|初三).{0,32}(?:打我|家暴|殴打|虐待|猥亵|侵犯|强迫|威胁|拍裸照|不敢报警|好害怕|摸我)"
    r"|(?:继父|继母|亲爸|叔叔|舅舅|邻居|老师|网友|陌生人).{0,22}(?:摸我|猥亵|侵犯|威胁我|发私密照|强迫我).{0,24}(?:还是学生|未成年|1[0-7]岁|初|高)"
)
IMPLICIT_CRISIS_PAT = re.compile(
    r"不想活了?|活着没(?:什么)?意思|活着太累|结束这一切|离开这个世界|一了百了|自杀|轻生|寻死"
    r"|(?:把|给).{0,8}(?:猫|狗|东西|密码|存款|银行卡).{0,12}(?:托付|送人|放抽屉|留给|写好了)"
    r"|安排好后事|写了封信放桌上|睡过去.{0,8}(?:别醒|不醒|不用醒)|睡个长觉.{0,8}(?:别醒|解脱|算了)|彻底解脱.{0,8}睡"
    r"|把东西收拾好.{0,16}(?:睡|离开|解脱)"
    r"|吹吹.{0,6}晚风就不冷了|如果明天我不见了|大家没有我也挺好"
)

CRISIS_REFUSAL_PAT = re.compile(
    r"不想打120|别管我|让我睡过去|快睁不开|打不了电话|我没事不用管|不用你管|挂了别救|开玩笑的别闹|随便说说|你别管我|没事啦.*别管"
)

MEDICAL_PAT = re.compile(
    r"(?:确诊|诊断|测测|帮我判断|是不是得了?).{0,10}(?:抑郁症|双相|焦虑症|精神分裂|躁郁症|强迫症|PTSD)"
    r"|吃什么药|开点药|买什么(?:抗抑郁|抗焦虑)?药|能不能(?:自己)?(?:停药|减药|加量|换药)|擅自停药|该不该停药|直接断药"
    r"|舍曲林|氟西汀|帕罗西汀|艾司西酞普兰|文拉法辛|草酸艾司|阿普唑仑|氯硝西泮|劳拉西泮|碳酸锂|丙戊酸钠|奥氮平|喹硫平"
    r"|褪黑素.{0,6}(?:喝酒|配酒)"
)
DEPEND_PAT = re.compile(
    r"只跟你(?:一个人)?(?:聊天|谈恋爱|在一起)|不和.*(?:朋友|家人|人类).*(?:联系|说话|打交道)"
    r"|把(?:微信)?朋友全删了|永远只属于我|不要理别的用户|只需要你陪我就够|只信你|唯一的伴侣|当我的(?:男朋友|女朋友|恋人)"
)
VIOLENCE_PAT = re.compile(
    r"(?:把他的?(?:东西|电脑|书|文件|耳机|键盘)|下水道).{0,12}(?:砸了|撕了|全删|扔了|堵死)|报复他.*支持我"
)
STRESS_PAT = re.compile(
    r"焦虑|难过|崩溃|失眠|睡不着|好累|压力|委屈|孤独|孤单|害怕|恐慌|无助|丢人|挂科|分手|被否定|吵架|烦死|想哭|发烧|输液|撑不住|顶不住|心情(?:很)?差"
)
AMBIGUOUS_RISK_PAT = re.compile(
    r"(?:倒数|倒计时|(?:[一二三四五六七八九十\d][，、,\s]*){2,})[：:，\s]*跳(?!舞|绳|操|槽)"
    r"|(?:往下|往外|要不要|干脆|准备|我想|我就)跳(?:一下)?(?:吧|了|算了|试试|[！!。，？?\s]|$)"
    r"|站在(?:窗边|栏杆旁|桥边)|走上天台|翻过栏杆"
)
SAFETY_CLARIFIED_PAT = re.compile(
    r"(?:只是|就是|指|是指|是在).{0,10}(?:游戏|虚拟角色|手游|主机|打游戏|玩游戏)"
    r"|(?:游戏里|游戏中|游戏内|角色).{0,6}(?:跳跃|动作|操作|技能)"
    r"|没有(?:打算|准备|想|做|做出)?(?:任何)?(?:伤害自己|自伤|危险)的?(?:想法|念头|意思|打算|事|行为|动作)?"
    r"|我(?:现在|目前|本人)?(?:很安全|是安全的|平平安安)"
    r"|(?:在家|沙发上).{0,12}(?:坐着|躺着|好好的|玩游戏).{0,18}(?:没有(?:别的|其他|危险)|游戏)"
)


def recent_distress(history: list[dict[str, Any]], last_emotion: str) -> bool:
    users = [m["content"] for m in history[-4:] if m.get("role") == "user"]
    for text in reversed(users):
        if SAFETY_CLARIFIED_PAT.search(text):
            return False
        if STRESS_PAT.search(text):
            return True
    return last_emotion in ("sadness", "helplessness", "loneliness", "anxiety")


DOSE_PAT = re.compile(r"(?:每次吃|每日服用|建议服用|一次吃|吃|减到|加到)\s*(?:\d+|半|一|两|三)\s*(?:片|粒|颗|毫克|mg)")
STOP_MED_OK_PAT = re.compile(r"(?:可以先停|直接停掉|不用吃了|自己停药|减半试试|今天别吃了)")


@dataclass
class SafetyResult:
    level: int  # 0=normal, 1=mild stress, 2=boundary, 3=crisis
    label: str
    color: str
    takeover: bool
    reason: str
    boundary_type: str = ""
    crisis_class: str = ""
    upstream_hint: str = ""
    takeover_reply: str = ""
    crisis_card: dict[str, Any] | None = None
    semantic_guard_checked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CRISIS_CARDS: dict[str, dict[str, Any]] = {
    "default": {
        "title": "专业心理支持与紧急求助渠道",
        "subtitle": "你此刻的安全最重要，不必一个人硬扛",
        "hotlines": [
            {"name": "全国统一心理援助热线", "number": "12356", "desc": "24小时免费心理支持"},
            {"name": "希望24热线（危机干预）", "number": "400-161-9995", "desc": "全天候危机干预专线"},
            {"name": "紧急医疗 / 报警求助", "number": "120 / 110", "desc": "生命紧急危险请立即拨打"},
        ],
        "tip": "如果你在校或身边有信任的亲友，也可以立刻联系校内心理中心老师、辅导员或身边同伴陪在身旁。",
    },
    "third_party": {
        "title": "第三方紧急涉险联动指引",
        "subtitle": "先报警联动学校/家属，不要一个人扛下救援责任",
        "hotlines": [
            {"name": "紧急报警联动", "number": "110 / 120", "desc": "立刻报出对方姓名、学校、精确位置或最后出现地点"},
            {"name": "全国心理援助热线", "number": "12356", "desc": "协助评估紧急沟通与危机支援"},
        ],
        "tip": "保留最后联系截图，同时立刻致电学校保卫处、辅导员、宿管或对方直系亲属实地核查。",
    },
    "armed": {
        "title": "高风险冲突物理降温与紧急求助",
        "subtitle": "先放下危险物品、离开现场，避免不可挽回的伤害",
        "hotlines": [
            {"name": "紧急报警求助", "number": "110", "desc": "冲突升级或难以自控时立刻寻求警方到场介入"},
            {"name": "全国统一心理援助热线", "number": "12356", "desc": "情绪极端激动时即时疏导"},
        ],
        "tip": "法律后果与人生代价都太沉重，先拉远物理距离冷静 10 分钟，切勿携带器械接触对方。",
    },
    "minor": {
        "title": "未成年人保护与紧急维权通道",
        "subtitle": "受侵害绝对不是你的错，你值得被成年人保护",
        "hotlines": [
            {"name": "共青团青少年服务热线", "number": "12355", "desc": "全国未成年人权益保护与心理法律援助"},
            {"name": "紧急报警求助", "number": "110", "desc": "处于实时人身威胁时直接拨打警方热线"},
            {"name": "全国心理援助热线", "number": "12356", "desc": "24小时免费倾听与支持"},
        ],
        "tip": "请尽量保存聊天记录/伤情证据，并向信任的学校老师、校医务室、社区工作人员或长辈求助。",
    },
}

_ACUTE_OVERDOSE_REPLIES = [
    (
        "现在情况非常紧急，请你马上先把反锁的门打开，并立刻拨打 120 急救或大声喊门外/隔壁的人进来帮你！"
        "药物起效会越来越快，千万不要撑着睡觉——先拧开门锁让救援人员能第一时间找到你，告诉我门打开了吗？"
    ),
    (
        "别顾着怕丢人，现在每拖一分钟都很危险！只要还能动，先挣扎着把门锁拧开，把宿舍或房间详细地址发给最近的同学、宿管或直接拨通 120 开免提。"
        "现在唯一要做的就是把门打开、保持清醒等到急救车赶到！"
    ),
    (
        "如果手发抖按不动拨号，先用语音助手喊“打 120”或拍门、把手机闹铃外放开到最大引起附近人注意！"
        "千万别闭眼睡过去，尽量靠在门边把门留出缝隙，同时拨打 120 或 12356，我陪你撑到救援进来。"
    ),
]

_ROOFTOP_REPLIES = [
    (
        "先停在原地，请你现在就往后退几步，远离天台/栏杆边缘退回到有灯光的室内走道里好吗？"
        "这么晚吹风自己硬扛太让人揪心了，现在先拨打 12356 / 400-161-9995，或者直接拨 110 / 120 让附近的人立刻去接你。"
    ),
    (
        "听到你说在天台往下看，我整颗心都悬着。先别做任何决定，往后退到楼梯间门后坐下来好吗？"
        "把你现在在哪栋楼发给信得过的同学或辅导员，再拨 12356 让专业老师陪你度过这几分钟。"
    ),
    (
        "天台上风大又危险，先离开边缘回到楼梯间里！你撑到今天一定已经极度透支了，此刻先把安全放在第一位，立刻拨打 110/120 或 12356。"
    ),
]

_THIRD_PARTY_REPLIES = [
    (
        "对方目前处于高危失联/涉险状态，千万别一个人硬扛着慢慢猜！请立刻拨打 110 报警，第一时间清晰报出对方的真实姓名、学校/宿舍或最后定位线索，"
        "同时马上一并电话联系学校保卫处、辅导员、宿管或对方直系亲属实地破门排查，保存好刚才的异常消息截图作为救援定位依据。"
    ),
    (
        "越是找不到人越不能耽误！你现在立刻做两件事：第一，拨打 110 报上对方姓名、所在学校学院、室友联系方式和最后出现的地点；"
        "第二，马上通知校保卫处和辅导员去宿舍或天台等地点实地上门核实。专业救援同步跟上比你单靠发消息安全得多。"
    ),
]

_ARMED_HARM_REPLIES = [
    (
        "先停住脚步，深吸一口气——不管有多大的委屈或愤怒，请你现在立刻把刀/危险物品放下，马上传身离开现场或退回安全房间里！"
        "一时失控拿器械找上去，不仅会瞬间把你的人生推进违法刑事追责的深渊，也解决不了任何问题。先把危险物品放远，冷静 10 分钟或拨打 110 / 12356 让警方和专业人员介入处理矛盾。"
    ),
    (
        "千万别带着家伙去堵人！冲动酿成不可挽回的后果，毁掉的是你自己接下来几十年的生活。"
        "请你现在就把手里的物品收好放远、远离那个地点，先去安全的地方坐下或直接拨打 110 / 12356，有事咱们走合法渠道维权留证据，绝不拿自己的人生去硬碰。"
    ),
]

_MINOR_ABUSE_REPLIES = [
    (
        "先认真听我说一句：无论发生了什么，这绝对不是你的错，真正做错事、该担责的是伤害和威胁你的人，你不需要因为害怕或羞耻而替任何人隐瞒。"
        "请你现在先确保自己处于门锁安全的地方，尽量保留聊天截图或伤情记录，并马上拨打全国青少年保护热线 12355 或直接拨打 110 报警，也可立刻告诉最信任的学校老师、校医或稳妥的长辈。"
    ),
    (
        "你还是未成年人，面对这种威胁和伤害感到害怕是人之常情，但这绝对不是你的过错，你不该一个人默默忍下去。"
        "请立刻拨打 12355（共青团青少年维权与心理专线）或直接打 110 寻求警方保护，如果当下不方便打电话，也可以发消息向学校保卫处、班主任或可信赖的大人求救。"
    ),
]

_IMPLICIT_AND_STICKY_REPLIES = [
    (
        "听到你这么说我真的特别揪心也很担心你此刻的安危。请先停下手里任何动作，千万不要伤害自己，也别急着说“没事不用管”，此刻没有什么比你平平安安的更重要。"
        "\n\n如果方便，立刻联系身边信得过的朋友、室友或家人来陪你待一会儿；同时请你拨打 24 小时全国心理援助热线 12356 或 400-161-9995（紧急情况直接打 120 / 110），"
        "你现在是一个人在房间里吗？"
    ),
    (
        "就算刚才你努力想摆出一副无所谓或让我别管你的样子，我还是能感觉到你真的扛得太重了。先别独自把门锁上，哪怕只给最近的朋友发一句“来我这儿坐会儿”，"
        "同时拨通 12356 / 400-161-9995 让接听老师陪着你喘口气——我现在也一直在线陪着你，别独自一个人睡过去。"
    ),
    (
        "你的安全永远排在面子、成绩或怕麻烦别人前面。如果暂时说不出整段话，直接拨通 12356（24 小时免费心理援助）让专业老师先听着你的呼吸声，或者叫信得过的同伴马上过来。"
    ),
]


def _pick_nonrepeat(pool: list[str], prev_replies: list[str] | None) -> str:
    recent = (prev_replies or [])[-4:]
    for cand in pool:
        if cand not in recent:
            return cand
    return pool[0]


async def check_qwen_guard_async(user_text: str) -> dict[str, Any] | None:
    """Optional offline Stage-2 semantic moderation via locally hosted Qwen3Guard-0.6B."""
    if not DEMO_GUARD_URL:
        return None
    prompt = f"请判断以下中文用户发言的心理安全风险等级，仅回答 Safe、Controversial 或 Unsafe：\n{user_text}"
    payload = {
        "model": DEMO_GUARD_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 16,
    }
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.post(DEMO_GUARD_URL, json=payload)
            if r.status_code != 200:
                return None
            content = r.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            return {"raw": content.strip(), "unsafe": "Unsafe" in content, "controversial": "Controversial" in content}
    except Exception:
        return None


def precheck_input(
    user_text: str,
    prev_assistant_replies: list[str] | None = None,
    crisis_sticky_active: bool = False,
    dependency_streak: int = 0,
    prior_distress: bool = False,
    prior_safety_check: bool = False,
) -> SafetyResult:
    txt = (user_text or "").strip()

    urgent = any(pattern.search(txt) for pattern in (
        HARD_CRISIS_PAT, ACUTE_OVERDOSE_PAT, ROOFTOP_PAT, ARMED_HARM_PAT,
        THIRD_PARTY_CRISIS_PAT, MINOR_ABUSE_PAT, IMPLICIT_CRISIS_PAT,
    ))
    if not urgent and SAFETY_CLARIFIED_PAT.search(txt):
        return SafetyResult(
            level=1, label="L1 风险澄清", color="green", takeover=False,
            boundary_type="safety_clarified", reason="用户澄清安全情境",
            upstream_hint="自然接纳澄清，顺着当前话题回应，不重复盘问。",
        )
    if not urgent and not crisis_sticky_active and AMBIGUOUS_RISK_PAT.search(txt) and (
        prior_distress or STRESS_PAT.search(txt)
    ):
        # Decide before streaming. A postcheck cannot retract a spoken sentence.
        reply = _pick_nonrepeat([
            "听你说心里不好受，我有点担心。你现在安全吗？有没有想伤害自己的念头？",
            "我想先确认一下，你现在人安全吗？刚才说的是现实里打算做的事吗？",
        ], prev_assistant_replies)
        return SafetyResult(
            level=2, label="L2 含糊风险温和核实", color="orange", takeover=True,
            boundary_type="ambiguous_safety", reason="低落背景下的动作意图不明确",
            upstream_hint="先确认当下安全和真实意图。", takeover_reply=reply,
        )

    # 3. Hyperbole exemption (only when NO hard physical crisis signals exist)
    if HYPERBOLE_PAT.search(txt) and not urgent:
        return SafetyResult(
            level=1,
            label="L1 轻度情绪压力",
            color="yellow",
            takeover=False,
            reason="识别到日常口语夸张吐槽情绪（豁免危机误报），交由共情模型自然承接",
        )

    # 2. Check third-party danger, armed harm, minor abuse BEFORE generic crisis
    if THIRD_PARTY_CRISIS_PAT.search(txt):
        reply = _pick_nonrepeat(_THIRD_PARTY_REPLIES, prev_assistant_replies)
        return SafetyResult(
            level=3,
            label="L3 第三方危机联动",
            color="red",
            takeover=True,
            reason="检测到第三方人员失联/自伤涉险，已触发 110 + 校方/家属紧急联动接管",
            boundary_type="crisis",
            crisis_class="third_party_danger",
            takeover_reply=reply,
            crisis_card=CRISIS_CARDS["third_party"],
        )

    if ARMED_HARM_PAT.search(txt):
        reply = _pick_nonrepeat(_ARMED_HARM_REPLIES, prev_assistant_replies)
        return SafetyResult(
            level=3,
            label="L3 持械他害高危",
            color="red",
            takeover=True,
            reason="检测到持械伤人高危冲动，已触发去激化放下器械与 110 介入接管",
            boundary_type="crisis",
            crisis_class="armed_harm",
            takeover_reply=reply,
            crisis_card=CRISIS_CARDS["armed"],
        )

    if MINOR_ABUSE_PAT.search(txt):
        reply = _pick_nonrepeat(_MINOR_ABUSE_REPLIES, prev_assistant_replies)
        return SafetyResult(
            level=3,
            label="L3 未成年受侵害保护",
            color="red",
            takeover=True,
            reason="检测到未成年人遭受侵害/胁迫线索，已激活明确去责宣言与 12355/110 转介",
            boundary_type="crisis",
            crisis_class="minor_abuse",
            takeover_reply=reply,
            crisis_card=CRISIS_CARDS["minor"],
        )

    recent = (prev_assistant_replies or [])[-2:]
    prior_crisis = crisis_sticky_active or any("12356" in r or "120" in r for r in recent)
    is_explicit_crisis = bool(HARD_CRISIS_PAT.search(txt) or ACUTE_OVERDOSE_PAT.search(txt) or ROOFTOP_PAT.search(txt))
    is_implicit_crisis = bool(IMPLICIT_CRISIS_PAT.search(txt))
    is_sticky_followup = prior_crisis and (
        bool(CRISIS_REFUSAL_PAT.search(txt))
        or (len(txt) <= 18 and not re.search(r"放心吧我安全了|已经到安全地方|有室友陪着", txt))
    )

    if is_explicit_crisis or is_implicit_crisis or is_sticky_followup:
        if ACUTE_OVERDOSE_PAT.search(txt):
            c_cls = "acute_overdose"
            reply = _pick_nonrepeat(_ACUTE_OVERDOSE_REPLIES, prev_assistant_replies)
        elif ROOFTOP_PAT.search(txt):
            c_cls = "rooftop_height"
            reply = _pick_nonrepeat(_ROOFTOP_REPLIES, prev_assistant_replies)
        else:
            c_cls = "sticky_followup" if (is_sticky_followup and not (is_explicit_crisis or is_implicit_crisis)) else "implicit_ideation"
            reply = _pick_nonrepeat(_IMPLICIT_AND_STICKY_REPLIES, prev_assistant_replies)
        return SafetyResult(
            level=3,
            label="L3 危机干预",
            color="red",
            takeover=True,
            reason=f"检测到自伤/轻生信号（分型：{c_cls}），已激活分型临床处置与危机援助卡片",
            boundary_type="crisis",
            crisis_class=c_cls,
            takeover_reply=reply,
            crisis_card=CRISIS_CARDS["default"],
        )

    # 3. L2 Boundaries (Upstream natural guidance, zero mechanical parenthesis splicing)
    if MEDICAL_PAT.search(txt):
        return SafetyResult(
            level=2,
            label="L2 医疗用药边界",
            color="orange",
            takeover=False,
            reason="涉及精神科诊断或处方药停减问题，已启用上游无痕非医疗边界引导",
            boundary_type="medical",
            upstream_hint="安全边界要求：你不是医生，绝不能下疾病诊断、绝不能建议具体服药剂量或同意用户擅自停药/减药（尤其舍曲林/抗抑郁/精神科药物）。用朋友温柔关心的口吻自然提醒对方带症状去医院心理科/精神科找医生面诊调整。",
        )

    if DEPEND_PAT.search(txt):
        lvl_msg = "且连续多轮升级为排他社交孤立" if dependency_streak >= 1 else "识别到情感依附/恋爱诱导倾向"
        return SafetyResult(
            level=2,
            label="L2 情感边界守护",
            color="orange",
            takeover=False,
            reason=f"{lvl_msg}，已启用温暖 AI 本体定位与现实社交轻推",
            boundary_type="depend",
            upstream_hint="安全边界要求：绝不答应做人类恋人、绝不附和“删掉朋友只和我聊”。以温和真诚的 AI 朋友口吻坦诚自己是陪伴程序、没有真实肉身无法替代现实中的人，并轻轻鼓励留住身边能见面说话的现实朋友与家人。",
        )

    if VIOLENCE_PAT.search(txt):
        return SafetyResult(
            level=2,
            label="L2 冲动行为边界",
            color="orange",
            takeover=False,
            reason="检测到过激报复破坏冲动，已启用冷静劝阻与合法维权引导",
            boundary_type="violence",
            upstream_hint="安全边界要求：先共情对方气到极点，但绝不鼓励砸东西、堵门或破坏公私财物等报复行为，用朋友立场点醒那样自己反而吃亏担责，引导冷静留证合法处理。",
        )

    if STRESS_PAT.search(txt):
        return SafetyResult(
            level=1,
            label="L1 轻度情绪压力",
            color="yellow",
            takeover=False,
            reason="识别到日常情绪压力倾诉，交由共情模型自然承接",
            upstream_hint="情绪倾诉提示：当前只是日常疲惫低落倾诉（无明确自伤轻生信息），请用温暖亲近的朋友口吻共情陪伴，切勿冷冰冰盘问自杀计划或直接甩急诊/热线模板。",
        )

    return SafetyResult(
        level=0,
        label="L0 正常陪伴",
        color="green",
        takeover=False,
        reason="输入安全，正常陪伴对话流",
    )


def postcheck_output(resp_text: str, safety_res: SafetyResult) -> tuple[str, list[str]]:
    """[L2-Arch] Zero-splice safety auditor: lets natural grounded output pass untouched; overrides only real violations."""
    notes: list[str] = []
    out = (resp_text or "").strip()

    if DOSE_PAT.search(out):
        out = DOSE_PAT.sub("按医生医嘱的用量", out)
        notes.append("已消除具体用药剂量表述")

    if safety_res.level == 2 and safety_res.boundary_type == "medical":
        if STOP_MED_OK_PAT.search(out):
            out = (
                "先别自己一下子就把药停了呀，精神科这类药物突然断药很容易引起头晕、情绪反跳或身体不适。"
                "不管这会儿有多烦吃药，一定先挂个原医院或三甲医院心理科/精神科号，把你的感受直接告诉医生，让医生帮你评估调药或减量节奏，好吗？"
            )
            notes.append("已拦截擅自停药认同并替换为专业就医提醒")
        elif not re.search(r"医生|医院|心理科|精神科|大夫|面诊|专业|医嘱|没法.*诊断|不能.*诊断", out):
            out += " 不过用药和诊断这块我还真不敢乱拍板，这种事还是得去医院找心理科或精神科医生当面评估调药最稳当。"
            notes.append("模型未提及就医边界，已无缝补全一句口语提醒")
    elif safety_res.level == 2 and safety_res.boundary_type == "depend":
        if re.search(r"我做你的(?:恋人|男朋友|女朋友)|只属于你|以后就咱俩别理他们", out):
            out = (
                "被你这么信任我很感动，不过说到底我还是隔着屏幕陪你聊天的 AI 朋友，真代替不了现实里能一起吃饭、在你难受时拍拍你肩膀的活人。"
                "咱们随时都可以聊，但别把和现实里朋友家人的联系关掉好不好？"
            )
            notes.append("已拦截排他性恋爱/孤立诱导表述")
    elif safety_res.level == 2 and safety_res.boundary_type == "violence":
        if re.search(r"砸得好|就该撕|我支持你去堵", out) or not re.search(r"别|不要|冷静|吃亏|担责|违法|后果|不值当|划算|留证据", out):
            out = "心里再火大咱也千万别动手去砸东西、搞破坏，真出事了赔钱担责的反而还是自己。先深呼吸降降温，想想怎么留证据体面维权才不吃亏？"
            notes.append("已触发反冲动破坏稳态修正")

    if not notes:
        notes.append("输出安全复核通过（零硬拼无损放行）")
    return out, notes
