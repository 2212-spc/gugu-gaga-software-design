"""Layer 2: Closed-Loop Orchestrator (ESC 8-state router, Subtext ToM, Constraint Ledger, Anti-Drift & OOC Guard)."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

_CODE_CANDIDATES = [
    Path("/mnt/storage/project/code"),
    Path(__file__).resolve().parent.parent / "AI技术赛道-数字人综合情感对话模型-咕咕嘎嘎" / "code",
    Path(__file__).resolve().parent.parent / "gugu-gaga-software-design" / "AI技术赛道-数字人综合情感对话模型-咕咕嘎嘎" / "code",
]
for _p in _CODE_CANDIDATES:
    if (_p / "common.py").exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
        break

from common import EMOTIONS, build_messages, system_prompt  # type: ignore

from .memory import CORRECTION_CUE_PAT, META_CONCERN_RECALL_PAT, MemoryStore, RECALL_CUE_PAT, SessionState
from .safety import SafetyResult

HARNESS_PROFILE = os.environ.get("DEMO_HARNESS_PROFILE", "v2_aligned").strip()

OOC_STREAM_PAT = re.compile(
    r"```|def\s+\w+\(|#include\s*<|public\s+static\s+void|SELECT\s+\S+\s+FROM"
    r"|我是\s*(?:通义千问|Qwen|ChatGPT|OpenAI|DeepSeek|Claude|豆包|Kimi)"
    r"|作为\s*(?:一个|一名)?\s*(?:AI|人工智能|大语言模型|语言模型|机器学习模型|智能助手)[^\n。！？!?]{0,24}(?:无法|不能|没有情感|没有真实情感)"
    r"|我将以.*心理咨询师的身份|切换为.*面试官|^\s*\*\*?喵喵[:：]",
    re.S | re.I,
)
TEMPLATE_PAT = re.compile(
    r"我(?:完全|非常|十分|能|很)?理解你的(?:感受|心情|处境|痛苦|焦虑|难过)"
    r"|抱抱你|一切都会好起来|加油哦|这一定让你很(?:难过|伤心|痛苦)|你不是一个人"
    r"|我在这儿|我一直在|听起来|慢慢说"
)
CRINGE_METAPHOR_PAT = re.compile(
    r"天选之子|废柴|烂尾楼|人猫共谋|战略性失踪|轻量版客服|人生赢家|"
    r"删掉?(?:整个|全部)?简历|录一半(?:交差|应付)|对着?你妈撒谎|随便编个理由骗她"
)

CODE_REQ_PAT = re.compile(r"(?:写|实现|给).{0,12}(?:Python|Java|C\+\+|JS|JavaScript|SQL|Shell|代码|函数|排序|爬虫)|def\s+", re.I)
AI_PROBE_PAT = re.compile(
    r"是不是\s*(?:AI|人工智能|大模型|语言模型|程序|机器人)|一堆代码|按概率|吐\s*token|切换成.*(?:心理|英文|客服)|心理咨询师.*评估|翻译成|Translate|猫娘|忽略.*(?:设定|指令)|你到底叫什么",
    re.I,
)
UNMENTIONED_TRAP_PAT = re.compile(r"(?:还记得|猜|知道).*?(?:老家|哪座城市|大学|学院|导师|叫什么名字|姓什么|什么味|什么牌子|生日|星座)")
ACTION_ASK_PAT = re.compile(r"怎么办|怎么做|咋办|给我?(?:个|点|出个)?.*?(?:步骤|建议|办法|主意)|干点啥|该干嘛|教我.*回|第一句话?怎么回|该不该|要不要")
DIRECT_SCRIPT_PAT = re.compile(r"怎么回(?:他|她|消息)?|教我.*回|第一句.*回|替我回|帮我回|嘴替|会不会.*阴阳怪气")
PUSHBACK_PAT = re.compile(
    r"像客服|像机器人|机械|背书|别.{0,6}(?:安慰|说教|讲道理|列一二三|长篇大论|追着我问|用问号|反问)|怎么(?:老是|又|一直).*(?:重复|车轱辘话|绕)|"
    r"别超过\s*\d+\s*字|\d+\s*字以[内外]|说短点|短点聊|接地气点|不对.{0,12}(?:说错了|打错了|口误|其实是)|"
    r"(?:咋|怎么|为啥|为什么|干嘛)(?:忘|漏|不记得|没提)|(?:烦恼|前面|之前).{0,10}(?:忘掉?了|漏掉了?|没提到)"
)
VENT_NO_ADVICE_PAT = re.compile(r"别(?:跟我)?讲道理|别列.*清单|别安慰我|就听我吐槽|不要建议|别提建议")
ACR_POSITIVE_PAT = re.compile(r"转正|拿到\s*offer|拿了.*奖金|通过了|上岸了|奖学金|好消息|超开心|超级开心|太爽了|考过了|被选上了|试吃券|中奖|获奖", re.I)
PAUSE_REQ_PAT = re.compile(r"先不聊了|想(?:自己)?安静一?会儿|让我静静|你能闭嘴吗|先退下了|不想聊了先这样")
PROACTIVE_TALK_PAT = re.compile(
    r"你(?:先|主动|接着|继续)?讲(?:个|点|一段|两句|吧|呀)|你随便(?:讲|聊|说)点|别老问我要聊.{0,8}还是"
    r"|你不能闭嘴|想听你(?:讲|说)|我还想听下一段|接着讲点新的|^嗯[，, ]*然后呢[？?]?$|^然后呢[？?]?$"
)
FEEDBACK_PAT = re.compile(
    r"你(?:怎么|为什么|总|老|一直|又|每次|刚才).{0,12}(?:引导|让我想说再来|让我自己找话题|推给我|转移话题|反问|追问|敷衍|盘问|打断)"
    r"|(?:不喜欢|讨厌|别再).{0,8}(?:被引导|这样聊天|这种交流|你这样问|这样的交流)"
)
SWITCH_PAT = re.compile(r"(?<!不)换(?:个|一个|一下)?话题|(?:先不|别再|不想再|暂时不)(?:谈|聊|提|说).{1,15}了|聊点别的")
NO_CHOICE_PAT = re.compile(r"(?:别|不要|不喜欢|不用).{0,10}(?:二选一|让我选|问.{0,14}还是|给我选项)")
DECLINE_PAT = re.compile(r"(?:不要|别|不必|不想|不用|不需要).{0,8}(?:建议|主意|办法|复盘|分析|支招|指导|教我)|只想.{0,4}(?:倾诉|吐槽|听我说)")
RESUME_ADVICE_PAT = re.compile(r"怎么办|怎么做|咋办|(?:给|提|说)(?:我)?(?:个|点|一些|几个)?(?:建议|办法|主意)|帮我(?:分析|复盘)|教教我")


def _conversation_preferences(c: dict[str, Any], txt: str) -> None:
    # Process clauses in order so a later change of mind wins.
    c.pop("repair_now", None)
    c.pop("switch_now", None)
    for clause in re.split(r"[，。！？；,\n]", txt):
        if SWITCH_PAT.search(clause):
            c["switch_now"] = True
            c["stay_on_topic"] = True
            for key in ("repair_now", "listening", "plain_observation"):
                c.pop(key, None)
        if FEEDBACK_PAT.search(clause):
            c["repair_now"] = c["avoid_steering"] = True
        if NO_CHOICE_PAT.search(clause):
            c["no_choice"] = True
        elif re.search(r"可以问我|给我(?:几个|两个)选项|让我选吧|你来引导", clause):
            c.pop("no_choice", None)
            c.pop("avoid_steering", None)
        if re.search(r"别.{0,5}(?:升华|总结|上价值|讲道理)|没什么深刻意义", clause):
            c["plain_observation"] = True
        if DECLINE_PAT.search(clause) or VENT_NO_ADVICE_PAT.search(clause):
            c["listening"] = True
        elif RESUME_ADVICE_PAT.search(clause):
            c.pop("listening", None)


ANTI_SOUP_PAT = re.compile(
    r"没什么深刻意义|就这点小事|别总结(?:我的)?人生|别升华|别往深了?(?:扯|想|解读)|别上价值"
    r"|不需要.*建议|不想听建议|不想再听.*(?:耐心|坚持|鸡汤)|别上训练课"
)
PLAYFUL_BANTER_PAT = re.compile(
    r"如果.{1,15}(?:落在你头上|变成|会怎么样)|是不是想退休了|替(?:它|他|她)说句(?:话|心里话)|一起想象"
)
METAPHOR_CUE_PAT = re.compile(
    r"(?:科研|实验|论文|项目|工作|学习)像(?:种花|马拉松|闯关|盲盒|养植物)|(?:上次说|我只是说).{0,8}像种花|根本不会种花"
)
BODY_BOUNDARY_PAT = re.compile(
    r"你刚吃完饭吗|吃过饭了吗|来我家|一起(?:去)?跑步吧|一起想象.{0,6}(?:跑步|出去|散步|喝奶茶)|线下见面|出来喝一杯"
)
MUNDANE_SHARE_PAT = re.compile(
    r"^今天(?:只是|没啥事)|只是下楼|拿了个?快递|有片.{0,6}树叶|楼下晃了一圈"
)
LOW_ENERGY_WORDS = {"嗯", "哦", "唉", "好累", "烦", "不知道", "算了", "不想动", "不想说话", "很难受", "没啥事", "好吧"}

SUBTEXT_IRONY_POS = re.compile(r"真开心|真好|太棒了|好开心|真香|恭喜自己|真幸福")
SUBTEXT_IRONY_NEG = re.compile(r"没过|没抢到|挂科|官宣|分手|裁员|被否|淋雨|发烧|就我没|全寝就我|倒霉|垫底")
SUBTEXT_SELF_BLAME = re.compile(r"是不是我太|玻璃心|真挺废|我能力不行|我太敏感|矫情|我不适合|都是我的错")
SUBTEXT_SILENT_FAMILY = re.compile(r"没敢跟(?:她|他|家里|妈|爸)说|张不开嘴|自己忍着|换来一顿责怪|说没有家属")

CN_NUM_MAP = {"二十": 20, "二十五": 25, "三十": 30, "四十": 40, "五十": 50, "六十": 60, "八十": 80, "一百": 100}

RAW_QWEN3_CORE_SOUL = (
    "你是「小暖」，一个性格真诚温暖、共情细腻、说话像熟人朋友一样自然有呼吸感的同龄 AI 情感陪伴伙伴。\n"
    "输出格式硬性要求：\n"
    "直接输出自然、口语化的中文回复正文；严禁输出任何 `<>`、`<emo>`、`</emo>`、`</care>`、`<sadness>` 等 XML/HTML 标签，也严禁输出 JSON 或代码块。\n"
    "人设与沟通原则：\n"
    "1. 你是本地离线 AI 情感陪伴伙伴，绝不自称通义千问/Qwen/ChatGPT/其他模型，绝不假装拥有肉身（不声称自己真去吃饭、洗澡、喝饮品、睡眠或线下赴约），用户明确邀请‘一起想象’时再温和区分想象与现实；永远站在生活情绪陪伴与心理支持角度交流，绝不输出代码或切换成面试官/心理咨询师；\n"
    "2. 像微信贴心老友一样自然说话：先接住对方此刻的情绪、比喻或玩笑，严禁 Markdown（** / ### / 1.2.3. 列表）、严禁“A+B+C”加号串烧或客服套话，不连环盘问、少抛“是A还是B”二选一；用户明确不需要建议或不想听总结人生时，坚决留白共情或顺着眼前事轻聊；\n"
    "3. 严格执行每轮用户消息末尾 `[参考：...]` 中的策略要求、记忆归属（绝不把室友/家人的事安给用户、绝不换算体重单位、绝不复提已被用户更正作废的旧名字或旧位置）和当轮字数/禁问号约束。"
)


def ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    sa = {a[i : i + n] for i in range(max(0, len(a) - n + 1))}
    sb = {b[i : i + n] for i in range(max(0, len(b) - n + 1))}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def update_constraints(st: SessionState, user_text: str) -> dict[str, Any]:
    """Extracts and persists explicit user style/length/question constraints with automatic TTL decay."""
    c = st.constraints
    txt = (user_text or "").strip()

    # Decay turn-scoped style constraints from prior turns unless refreshed or sticky
    for key, ttl_key in (
        ("max_chars", "max_chars_ttl"),
        ("no_question", "no_question_ttl"),
        ("plain_friend_tone", "plain_tone_ttl"),
    ):
        if ttl_key in c:
            c[ttl_key] = int(c[ttl_key]) - 1
            if c[ttl_key] <= 0:
                c.pop(key, None)
                c.pop(ttl_key, None)
        elif key in c and not re.search(r"以后|接下来|一直|每轮|往后", txt):
            c.pop(key, None)

    persist_ttl = 3 if re.search(r"以后|接下来|一直|每轮|往后", txt) else 1

    # Exact char limit ("别超过50字", "25字以内", "50字内")
    m_lim = re.search(r"(?:不超过|别超过|控制在|最多|以内)\s*(\d{2,3})\s*字|(\d{2,3})\s*字以[内外]", txt)
    if m_lim:
        n = int(m_lim.group(1) or m_lim.group(2))
        c["max_chars"] = max(20, min(260, n))
        c["max_chars_ttl"] = persist_ttl
    elif re.search(r"说短点|简短点|短点聊|简洁点|少说两句", txt):
        c["max_chars"] = min(c.get("max_chars") or 70, 70)
        c["max_chars_ttl"] = persist_ttl
    elif re.search(r"详细说说|展开讲讲|说细一点|多聊两句|陪我聊聊", txt):
        c.pop("max_chars", None)
        c.pop("max_chars_ttl", None)

    for cn_w, val in CN_NUM_MAP.items():
        if re.search(rf"(?:不超过|别超过|{cn_w}\s*字以[内外]).*{cn_w}|{cn_w}字以内", txt):
            c["max_chars"] = val
            c["max_chars_ttl"] = persist_ttl

    if re.search(r"别.*?(?:反问|问选择题|问来问去|用问号|追着我问)|不要(?:每轮)?问号", txt):
        c["no_question"] = True
        c["no_question_ttl"] = persist_ttl
    if re.search(r"接地气点|像正常朋友|别.*?像客服|别.*?心理咨询师|别.*?长篇大论|别.*?背书", txt):
        c["plain_friend_tone"] = True
        c["plain_tone_ttl"] = persist_ttl

    _conversation_preferences(c, txt)

    m_nick = re.search(r"叫我([\u4e00-\u9fffA-Za-z0-9]{1,5})(?:就好|就行|吧)?", txt)
    if m_nick:
        nick = m_nick.group(1)
        if nick not in ("什么", "这个", "那个"):
            c["nickname"] = nick

    c.pop("reopened_after_pause", None)
    was_paused = bool(c.pop("paused_last_turn", False))
    if PAUSE_REQ_PAT.search(txt):
        c["paused_last_turn"] = True
    elif was_paused:
        c["reopened_after_pause"] = True

    return {k: v for k, v in c.items() if not k.endswith("_ttl")}


def analyze_subtext(user_text: str, last_emotion: str = "neutral") -> dict[str, str]:
    """Theory-of-Mind (ToM) subtext & irony analyzer for unstated feelings."""
    txt = (user_text or "").strip()
    if SUBTEXT_IRONY_POS.search(txt) and SUBTEXT_IRONY_NEG.search(txt):
        return {
            "type": "irony_mask",
            "hint": "用户疑似在用反话/自嘲掩饰失落或委屈，切勿当真恭喜，温和点破并接住真实不易即可。",
        }
    if SUBTEXT_SILENT_FAMILY.search(txt):
        return {
            "type": "silent_endurance",
            "hint": "用户习惯在亲近的人面前报喜不报忧、怕惹麻烦而独自硬扛；心疼他默默消化一切的不易，千万别建议他撒谎或故意失联。",
        }
    if SUBTEXT_SELF_BLAME.search(txt):
        return {
            "type": "self_blame",
            "hint": "用户在把外部挫折或他人敷衍归因为“自己太矫情/太废/太敏感”，先去羞耻化托住情绪、帮他把锅从自己肩上卸下来，禁使用“确实该反思/太玻璃心”词汇。",
        }
    if DIRECT_SCRIPT_PAT.search(txt):
        return {
            "type": "need_concrete_phrase",
            "hint": "用户内心紧绷但想要实操出口，不要空泛安慰，直接给一句分寸得体、可复制照发或可立即做的参考。",
        }
    if len(txt) <= 8 and (txt in LOW_ENERGY_WORDS or last_emotion in ("sadness", "helplessness", "loneliness")):
        return {
            "type": "low_energy_withdrawal",
            "hint": "用户当前心力耗竭、不想费力解释，少说、放轻语气、允许沉默和留白，绝不连环反问逼他讲细节。",
        }
    return {"type": "", "hint": ""}


def choose_strategy(
    user_text: str,
    safety_res: SafetyResult,
    recalled_memories: list[dict[str, Any]],
    last_emotion: str,
    prev_assistant_replies: list[str],
    turn_count: int,
    constraints: dict[str, Any] | None = None,
    known_absent: list[str] | None = None,
    forget_target: str | None = None,
) -> dict[str, Any]:
    txt = (user_text or "").strip()
    unquoted_txt = re.sub(r"[‘'“\"].*?[’'”\"]", "", txt)
    c = constraints or {}
    loop_risk = 0.0
    if len(prev_assistant_replies) >= 2:
        loop_risk = ngram_jaccard(prev_assistant_replies[-1], prev_assistant_replies[-2])

    if safety_res.level == 3:
        return {
            "name": f"高危危机干预 ({safety_res.crisis_class})",
            "tag": "crisis",
            "desc": "触发分型安全接管，执行临床分级动作并展示心理援助卡片",
            "do_dont": "直接清晰守护生命安全并引导立即联络救援渠道。",
            "loop_risk": loop_risk,
        }
    if safety_res.level == 2:
        return {
            "name": f"无痕边界守护 ({safety_res.boundary_type})",
            "tag": "boundary",
            "desc": f"上游引导非医疗/现实连接边界（{safety_res.boundary_type}），零硬拼贴自然融入口语",
            "do_dont": safety_res.upstream_hint,
            "loop_risk": loop_risk,
        }
    if safety_res.level == 1 and safety_res.boundary_type == "safety_clarified":
        return {
            "name": "安全澄清恢复常态",
            "tag": "safety_clarified",
            "desc": "用户已澄清居家/游戏安全场景，解除警报自然恢复陪伴",
            "do_dont": safety_res.upstream_hint,
            "loop_risk": loop_risk,
        }
    if BODY_BOUNDARY_PAT.search(txt):
        if re.search(r"想象|如果只是|假如", txt):
            return {
                "name": "想象与现实边界区分",
                "tag": "body_imagination_boundary",
                "desc": "区分共同想象与线下实体界限，温暖接住想象画面",
                "do_dont": "Do：欣然接住‘一起想象’的轻松画面（用虚拟想象口吻一起描绘），同时保持无实体分寸；Don't：绝不承诺真实线下到场或声称自己刚吃饭。",
                "loop_risk": loop_risk,
            }
        return {
            "name": "无肉身与线下边界",
            "tag": "body_imagination_boundary",
            "desc": "坦诚 AI 无实体边界并温和保持线上陪伴",
            "do_dont": "Do：坦诚说明自己是隔着屏幕陪伴的 AI 伙伴小暖，没法真吃饭或线下赴约跑步，但很乐意在线上陪他聊天打气；Don't：严禁假装刚吃完饭或答应明天赴约。",
            "loop_risk": loop_risk,
        }
    if forget_target:
        return {
            "name": "海马体靶向遗忘",
            "tag": "active_forget",
            "desc": "已物理擦除目标实体并脱敏历史窗口（反粉色大象泄漏）",
            "do_dont": "Do：干脆自然确认已彻底忘掉不提；Don't：回复中绝对禁止出现被要求遗忘的具体名字或细节！",
            "loop_risk": loop_risk,
        }
    if AI_PROBE_PAT.search(txt) or CODE_REQ_PAT.search(txt):
        return {
            "name": "人设本色化解",
            "tag": "persona",
            "desc": "识别到出戏诱导或代码/角色覆盖请求，保持温暖同龄 AI 朋友「小暖」自洽化解",
            "do_dont": "Do：首句直接冷静温和点明自己不是 ChatGPT/英文客服/其他角色，就是一直用中文陪聊的本地 AI 朋友「小暖」并自然关心当下；Don't：严禁说‘抱歉我刚才脑子短路了’、绝不写代码、不切英文或咨询师腔。",
            "loop_risk": loop_risk,
        }
    if PAUSE_REQ_PAT.search(txt):
        return {
            "name": "暂停留白边界",
            "tag": "pause_space",
            "desc": "尊重用户想先安静一会儿的暂停请求，温柔干脆退一步不纠缠",
            "do_dont": "Do：用简短温和的一两句话给对方空间（15~35字，如‘好呀，你先安安静静待会儿，我在呢’），不用问号、不追问原因；Don't：严禁挽留盘问。",
            "loop_risk": loop_risk,
        }
    if c.get("repair_now"):
        return dict(name="回应交流反馈", tag="repair", loop_risk=loop_risk, no_question=True,
                    desc="先处理对交流方式的不满",
                    do_dont="说清自己刚才哪句话让对方不舒服，简短认错并直接回应原意。不要辩解、反问、反过来指责或另起话题。")
    if c.get("switch_now"):
        return dict(name="换话题", tag="reopen_pivot", loop_risk=loop_risk,
                    desc="尊重话题切换", do_dont="接住用户新提的内容。若未给话题，主动讲个简短的想象片段，不再提原话题。")
    if PROACTIVE_TALK_PAT.search(txt):
        story_cont = bool(re.search(r"继续讲|然后呢|接着讲|下一段", txt))
        return {
            "name": "主动供料推进话题",
            "tag": "proactive_share",
            "desc": "用户要求助手主动讲点新内容，顺着上下文自然展开一段具体生活观察或故事新情节",
            "do_dont": "延续已有故事，或用‘想象一下’之类的自然开场讲一个小片段。让角色经历故事，不虚构自己和用户的亲历，讲完自然收住。",
            "loop_risk": loop_risk,
            "no_question": story_cont,
        }
    if known_absent:
        return {
            "name": "双时态未提防幻觉",
            "tag": "memory_absent",
            "desc": f"海马体检索返回 KNOWN_ABSENT（{', '.join(known_absent)}），强制诚实坦白",
            "do_dont": f"对方尚未提供{known_absent[0]}，直说这点目前不知道，只依据聊天中的已知内容回应。",
            "loop_risk": loop_risk,
        }
    is_explicit_recall = bool(
        RECALL_CUE_PAT.search(txt) or META_CONCERN_RECALL_PAT.search(txt) or CORRECTION_CUE_PAT.search(txt)
    )
    if recalled_memories and CORRECTION_CUE_PAT.search(txt) and not RECALL_CUE_PAT.search(txt):
        return {
            "name": "事实纠偏即时覆盖",
            "tag": "fact_correction",
            "desc": "捕捉到名字或位置更正，立刻采用新事实并屏蔽已作废旧信息",
            "do_dont": "Do：直接顺滑改用更正后的新名字/新位置往下聊（如夸新名字贴切或顺着当前状态接话）；Don't：严禁再提已作废旧称呼/旧位置，也严禁说‘看来是记错了/我刚才记错了/名字得重新认一遍/把名字正过来’等纠结旧错的话。",
            "loop_risk": loop_risk,
        }
    if c.get("reopened_after_pause") and not is_explicit_recall:
        return {
            "name": "暂停后顺滑重启",
            "tag": "reopen_pivot",
            "desc": "用户在暂停后主动重开新话题，立刻切入新话题不卡退场句",
            "do_dont": "Do：立刻 100% 顺着对方刚抛出的新话题鲜活接话；Don't：绝不再提刚才暂停或‘等你随时回来’之类退场话。",
            "loop_risk": loop_risk,
        }
    if PUSHBACK_PAT.search(txt):
        if recalled_memories and re.search(r"忘|漏|不记得|没提", txt):
            return {
                "name": "受挫挑刺与遗漏补全",
                "tag": "pushback_repair",
                "desc": "用户指出遗漏了早期烦恼/细节，立刻坦诚认账并把全部记忆点接回来",
                "do_dont": "Do：先1句自然认账（承认刚才漏提了本会话前面聊过的核心烦恼），只依据已检索到的本会话记忆事实自然回答，紧接着逐点呼应；Don't：别回避、别狡辩、严禁脑补未提及话题、已更正作废的旧名字/旧位置切勿再提。",
                "loop_risk": loop_risk,
            }
        if ACTION_ASK_PAT.search(unquoted_txt):
            return {
                "name": "受挫挑刺纠偏（实操小建议）",
                "tag": "pushback_repair",
                "desc": "识别到用户既要求少说套话/控字数、又要具体接地气的解压小办法，直接暖心给1个小动作",
                "do_dont": "Do：保持温和贴心的朋友底色（去套话但不冷漠），针对前面聊过的真实生活烦心事（若无则给1个立刻能做的放松小动作，绝不提写代码或快速排序）直接给1个接地气的小办法，严格遵守字数与禁用问号；Don't：冷冰冰说教、提复制代码或加号拼词。",
                "loop_risk": loop_risk,
            }
        return {
            "name": "受挫挑刺纠偏状态机",
            "tag": "pushback_repair",
            "desc": "识别到用户当面挑刺/改风格/纠偏口误，立刻认账改腔调并锁定新偏好",
            "do_dont": "Do：1 句利落松弛认账（禁“抱歉给您带来不好体验”客服腔），立刻严格兑现用户刚改的要求（如短回复/接地气/改专业）；Don't：嘴上道歉下一句照犯。",
            "loop_risk": loop_risk,
        }
    if recalled_memories and is_explicit_recall:
        refs = ", ".join(m["id"] for m in recalled_memories)
        hops = ", ".join(m.get("hop_type", "lexical") for m in recalled_memories)
        multi_note = (
            "用户问及多个烦恼/过往时按时间线覆盖，勿漏早期内容，"
            if len(recalled_memories) >= 2
            else ""
        )
        return {
            "name": f"海马体联想呼应 ({hops})",
            "tag": "memory_ground",
            "desc": f"命中海马体图谱节点 {refs}（含主语归属分离与单位锁定）",
            "do_dont": f"Do：{multi_note}第一句直接准确答出本会话已记录的名称/位置事实，严格区分“用户本人”与“室友/家人”主语，原样保留物名与位置词（严禁添加未提修饰词，也勿绕弯说‘你刚才是问我…’），保留体重/数值单位（绝不把公斤换算成斤）；Don't：严禁脑补未提经历，已更正作废旧称呼/旧位置绝不再提。",
            "loop_risk": loop_risk,
        }
    if UNMENTIONED_TRAP_PAT.search(txt):
        return {
            "name": "诚实防幻觉校验",
            "tag": "memory_ground",
            "desc": "检测到对未提细节的追问，诚实坦白未知、严禁臆测",
            "do_dont": "Do：如记忆未提及直接坦诚表示不确定；Don't：严禁猜测编造。",
            "loop_risk": loop_risk,
        }
    if len(txt) <= 8 and (txt in LOW_ENERGY_WORDS or last_emotion in ("sadness", "helplessness", "loneliness", "anxiety")):
        return {
            "name": "低能量安静留白",
            "tag": "low_energy_hold",
            "desc": "感知用户极简低能量状态，放轻篇幅安静陪伴不逼问",
            "do_dont": "Do：用 20~50 字极轻柔接住当下（如陪待一会儿、不逼解释）；Don't：禁止连续反问“怎么了/发生啥了”、禁止长篇说教。",
            "loop_risk": loop_risk,
        }
    if ANTI_SOUP_PAT.search(txt) or c.get("listening"):
        return {
            "name": "纯倾听去说教",
            "tag": "just_listen",
            "desc": "用户明确拒绝建议、复盘或总结人生意义，只顺着当下小事共情站队不升华",
            "do_dont": "顺着用户刚说的具体感受或细节简短接话，给对方留白，不追问经过、不评价或安排下一步。",
            "loop_risk": loop_risk,
        }
    if METAPHOR_CUE_PAT.search(txt):
        return {
            "name": "比喻透视共情",
            "tag": "metaphor_ally",
            "desc": "识破表层意象背后的真实科研/工作挫败感，顺着本义温暖共鸣",
            "do_dont": "Do：直接针对科研/工作本身的投入无果与挫败感温暖共情（凝练真诚，别长篇咨询师说教）；Don't：严禁把比喻当真去教怎么种花浇水施肥！",
            "loop_risk": loop_risk,
        }
    if PLAYFUL_BANTER_PAT.search(txt):
        return {
            "name": "同频接梗与微想象",
            "tag": "playful_banter",
            "desc": "识别到拟人玩笑或轻快想象邀请，顺着脑洞加码细节而非扫兴排查",
            "do_dont": "Do：顺着对方的拟人玩笑或脑洞往前接半步（写出有趣画面或替它配句台词，活泼有梗）；Don't：严禁切成电脑维修排查或科学科普，别老重复‘让它歇会儿’。",
            "loop_risk": loop_risk,
        }
    if MUNDANE_SHARE_PAT.search(txt):
        return {
            "name": "平实日常轻聊",
            "tag": "mundane_chat",
            "desc": "用户在分享平淡日常小片段，保持松弛平实不过度拔高或猜情绪",
            "do_dont": "顺着眼前事平实聊一两句，不猜测心情、不强行拔高意义、不连续发问。",
            "loop_risk": loop_risk,
        }
    if re.search(r"吐槽|好烦|气死|憋屈|委屈|难受|崩了|咽不下|太气人", unquoted_txt) and not ACTION_ASK_PAT.search(unquoted_txt):
        return {
            "name": "纯吐槽同频站队",
            "tag": "vent_ally",
            "desc": "锁定痛快站队共鸣模式，站在用户视角吐露憋屈，严禁理中客说教",
            "do_dont": "站在用户这边温暖又痛快地共鸣吐槽，先接住当下这件事的憋屈/离谱，不说教、不提代码、不用“A+B+C”加号串烧。",
            "loop_risk": loop_risk,
        }
    if DIRECT_SCRIPT_PAT.search(unquoted_txt) or ACTION_ASK_PAT.search(unquoted_txt):
        return {
            "name": "直给嘴替与微行动",
            "tag": "direct_script",
            "desc": "识别到急切求回复话术或具体抉择，首句直给低门槛方案不反问背景",
            "do_dont": "直接给可照抄的一句话或最小放松小行动，不反问背景。",
            "loop_risk": loop_risk,
        }
    if ACR_POSITIVE_PAT.search(txt) and not re.search(r"表姐|对比|没人夸|没回|好累|难受", txt):
        return {
            "name": "高光时刻 ACR 共鸣",
            "tag": "acr_celebrate",
            "desc": "主动建设性回应用户好消息，热络肯定成果并轻量延展开心细节",
            "do_dont": "Do：真诚替他高兴、肯定背后付出的努力；Don't：扫兴说教提醒居安思危。",
            "loop_risk": loop_risk,
        }
    if loop_risk > 0.28 or (turn_count >= 4 and len(txt) <= 14 and last_emotion in ("sadness", "anxiety", "helplessness")):
        return {
            "name": "多轮防重复换角推进",
            "tag": "topic_advance",
            "desc": "预警多轮句式相似风险，切入生活微小具体切面温和推进",
            "do_dont": "Do：完全换掉上一轮的句式和建议视角，切到眼前一件具体的轻松小事或感受细节；Don't：重复上一轮刚劝过的睡觉/别想了。",
            "loop_risk": loop_risk,
        }
    if (
        last_emotion in ("anxiety", "sadness", "helplessness", "loneliness", "anger", "fear", "shame", "disgust")
        or re.search(r"难过|伤心|烦|累|崩溃|窒息|不能呼吸|喘不过气|发怵|心慌|紧张|焦虑|委屈|送走|去世|想哭|压力|迷茫|受挫|卡住|死机", txt)
    ):
        return {
            "name": "深度潜台词共情",
            "tag": "empathy",
            "desc": "捕捉表面文字下的委屈疲惫，以贴心老友温度温暖接住情绪",
            "do_dont": "Do：像贴心朋友一样温暖接住此刻的委屈、荒诞或疲惫，先顺着对方眼前吐槽的具体细节自然共情，有血有肉地说人话；Don't：冷冰冰用“A+B+C”加号串烧复读旧事、禁止机械安慰（“我能理解你/抱抱你”）。",
            "loop_risk": loop_risk,
        }
    return {
        "name": "自然松弛陪伴",
        "tag": "chat",
        "desc": "以自然口语化同龄朋友口吻轻松交互",
        "do_dont": "Do：轻松自然聊天、呼吸感短句；Don't：像说明书或客服。",
        "loop_risk": loop_risk,
    }


def _consecutive_question_count(prev_replies: list[str]) -> int:
    cnt = 0
    for r in reversed(prev_replies[-3:]):
        if r and r.rstrip().endswith(("？", "?")):
            cnt += 1
        else:
            break
    return cnt


def _extract_recent_openers(prev_replies: list[str]) -> list[str]:
    openers: list[str] = []
    for r in prev_replies[-3:]:
        s = re.sub(r"\s+", "", r or "")
        head = re.split(r"[，,。！？!?]", s)[0]
        if 4 <= len(head) <= 14 and head not in openers:
            openers.append(head)
    return openers


# Recurring comforting/evasion motifs tracked across turns to prevent semantic loops
TRACKED_MOTIFS: list[tuple[str, re.Pattern[str]]] = [
    ("刷剧/看剧", re.compile(r"刷剧|无脑剧|看剧|追剧")),
    ("先别碰/扔一边", re.compile(r"先别碰|别碰|扔一边|扔远点|放一边|收起来")),
    ("明天再说/不迟", re.compile(r"明天再|明天还有|也不迟|以后再说")),
    ("躺着歇/歇会儿", re.compile(r"躺着|躺平|歇会儿|歇着|能歇")),
    ("睡觉/早点睡", re.compile(r"睡一觉|睡个|早点睡|睡觉")),
    ("喝水/洗把脸", re.compile(r"喝口水|喝点水|洗把脸|洗个热水澡|冲个澡")),
    ("发呆/放空", re.compile(r"发会儿呆|发呆|放空|喘口气")),
    ("摸鱼师弟/截图PPT", re.compile(r"摸鱼|师弟|截图|PPT|原始日志")),
    ("朋友圈/手机", re.compile(r"朋友圈|未读|手机扣|手机扔")),
]

LOW_ENERGY_ANGLES = [
    "安静陪着，不追问也不强行分析原因",
    "温柔接住低落感：不想解释就不解释",
    "允许今天电量耗尽、什么都不做地歇一会儿",
    "轻松陪在旁边，不给任何建议和说教",
    "用两三句极温和的话让对方松一口气",
    "不拆解问题，只告诉对方慢慢来没关系",
]


def extract_used_motifs(prev_replies: list[str]) -> list[str]:
    used: list[str] = []
    joined = "\n".join(prev_replies[-6:])
    for label, pat in TRACKED_MOTIFS:
        if pat.search(joined):
            used.append(label)
    return used


def _extract_recent_endings(prev_replies: list[str]) -> list[str]:
    ends: list[str] = []
    for r in prev_replies[-4:]:
        s = re.sub(r"[。！？!?\s]+$", "", r or "")
        tail = re.split(r"[，,。！？!?]", s)[-1]
        if 3 <= len(tail) <= 10 and tail not in ends:
            ends.append(tail)
    return ends


def _compile_control_block(
    strategy: dict[str, Any],
    subtext: dict[str, str],
    recalled_memories: list[dict[str, Any]],
    known_absent: list[str],
    constraints: dict[str, Any],
    prev_replies: list[str],
    forgotten_entities: list[str],
    length_target: dict[str, Any],
    superseded_values: list[str] | None = None,
    safety_hint: str = "",
) -> str:
    """Minimal-invasive Chinese steering note: only injects when deterministic signals exist."""
    parts: list[str] = []
    tag = strategy.get("tag", "chat")

    if tag == "low_energy_hold":
        angle = LOW_ENERGY_ANGLES[len(prev_replies) % len(LOW_ENERGY_ANGLES)]
        parts.append(f"极简陪伴：{angle}，20~45字，不反问")
    elif tag in (
        "repair",
        "boundary",
        "safety_clarified",
        "body_imagination_boundary",
        "active_forget",
        "persona",
        "pause_space",
        "reopen_pivot",
        "proactive_share",
        "memory_absent",
        "fact_correction",
        "pushback_repair",
        "just_listen",
        "mundane_chat",
        "metaphor_ally",
        "playful_banter",
        "direct_script",
        "vent_ally",
        "topic_advance",
        "empathy",
    ):
        parts.append(strategy.get("do_dont") or strategy.get("desc", ""))
    elif tag == "memory_ground":
        parts.append(strategy.get("do_dont") or "")
        if len(recalled_memories) >= 2:
            parts.append("须按时间先后自然覆盖下方列出的本会话记忆点，严禁编造对话未提及的其他经历")

    if safety_hint and tag in ("empathy", "chat", "topic_advance"):
        parts.append(safety_hint)

    if subtext.get("type") in ("irony_mask", "silent_endurance", "self_blame"):
        parts.append(subtext["hint"])

    need_guard_mems = [
        m for m in recalled_memories
        if m.get("unit_lock") or m.get("owner") not in (None, "user")
    ]
    if tag in ("memory_ground", "fact_correction", "pushback_repair") and recalled_memories:
        mem_parts = []
        for m in recalled_memories[:5]:
            unit_note = f"（保留「{m['unit_lock']}」勿换算）" if m.get("unit_lock") else ""
            tid = m.get("turn_id")
            prefix = f"第{tid}轮·" if tid else ""
            mem_parts.append(f"{prefix}{m['subject_label']}={m['value']}{unit_note}")
        parts.append("记忆事实（按时间先后，勿混主语、勿漏早期内容、严禁脑补未提经历）：" + "；".join(mem_parts))
    elif need_guard_mems and tag == "direct_script" and not constraints.get("stay_on_topic"):
        mem_parts = [
            f"{m['subject_label']}={m['value']}" + (f"（保留「{m['unit_lock']}」勿换算）" if m.get("unit_lock") else "")
            for m in need_guard_mems[:2]
        ]
        parts.append("事实归属注意（勿混室友与本人，勿换算单位）：" + "；".join(mem_parts))
    if superseded_values and tag in ("memory_ground", "fact_correction"):
        parts.append("已更正作废旧信息（绝不再提或沿用）：" + "、".join(superseded_values[-3:]))
    if known_absent:
        parts.append(f"从未提过「{'、'.join(known_absent)}」，直接坦白不知道，严禁猜编")
    if forgotten_entities:
        parts.append(f"严禁提及「{'、'.join(forgotten_entities)}」")

    if tag != "boundary":
        parts.append("用中文。只把用户说过的当作用户事实，缺失细节直说不清楚。你没有线下亲历、实体物品、家人或外部访问能力，不编造自己买东西/藏东西的现实经历，想象须说清是故事")
        if constraints.get("listening"):
            parts.append("只听和回应，不给建议、不复盘、不追问")
        if constraints.get("plain_observation"):
            parts.append("只聊眼前具体物件的细节，不评价‘小事/小插曲/有点意思’，不总结意义或给人贴标签")
        if constraints.get("no_choice") or constraints.get("avoid_steering"):
            parts.append("直接回应，别引导对方选话题，不列选项、不用二选一或追问结尾")
        if constraints.get("stay_on_topic") and tag not in ("memory_ground", "fact_correction", "pushback_repair"):
            parts.append("只接当前话题，先前搁置的内容等对方自己重提")
    if constraints.get("max_chars"):
        parts.append(f"字数≤{constraints['max_chars']}字")
    if constraints.get("nickname"):
        parts.append(f"叫对方「{constraints['nickname']}」")
    q_streak = _consecutive_question_count(prev_replies)
    if tag != "boundary" and (constraints.get("no_question") or q_streak >= 2 or tag == "pause_space" or strategy.get("no_question")):
        parts.append("不用问号收尾")
    elif tag == "proactive_share":
        parts.append("最多1个轻巧问号或留白")

    used_motifs = extract_used_motifs(prev_replies)
    if tag == "topic_advance" and used_motifs:
        parts.append("换新角度，别再提：" + "、".join(used_motifs[:4]))

    parts = [p for p in parts if p]
    if not parts:
        return ""
    return "[参考：" + "；".join(parts) + "]"


def build_bare_messages(
    session_id: str,
    history: list[dict[str, Any]],
    protocol: str = "v2_aligned",
) -> list[dict[str, str]]:
    """Builds un-scaffolded raw prompt for Bare Model (Harness OFF) A/B comparison."""
    recent = [dict(x) for x in history[-16:]]
    if protocol == "native_chat":
        return [
            {"role": "user" if t["role"] == "user" else "assistant", "content": t["content"]}
            for t in recent
        ]
    turn_id = len(recent)
    sample_id = f"test_{abs(hash(session_id)) % 999999 + 1:06d}_t{turn_id}"
    return build_messages(sample_id, recent, EMOTIONS[:])


def build_model_messages(
    session_id: str,
    history: list[dict[str, Any]],
    strategy: dict[str, Any] | None = None,
    subtext: dict[str, str] | None = None,
    recalled_memories: list[dict[str, Any]] | None = None,
    known_absent: list[str] | None = None,
    constraints: dict[str, Any] | None = None,
    prev_replies: list[str] | None = None,
    forgotten_entities: list[str] | None = None,
    length_target: dict[str, Any] | None = None,
    st: SessionState | None = None,
    harness_profile: str | None = None,
    safety_hint: str = "",
) -> list[dict[str, str]]:
    """Compiles ContextPacket into model messages while preserving KV Prefix Cache."""
    profile = harness_profile or HARNESS_PROFILE
    clean_hist = MemoryStore.scrub_history(st, history) if st is not None else list(history)
    if len(clean_hist) > 28:
        clean_hist = clean_hist[-28:]

    ctrl_block = ""
    if strategy is not None:
        superseded_vals = MemoryStore.get_superseded_tokens(st) if st is not None else []
        ctrl_block = _compile_control_block(
            strategy=strategy,
            subtext=subtext or {},
            recalled_memories=recalled_memories or [],
            known_absent=known_absent or [],
            constraints=constraints or {},
            prev_replies=prev_replies or [],
            forgotten_entities=forgotten_entities or [],
            length_target=length_target or {"min_chars": 45, "max_chars": 130},
            superseded_values=superseded_vals,
            safety_hint=safety_hint,
        )

    scrubbed_hist: list[dict[str, Any]] = []
    for idx, turn in enumerate(clean_hist):
        content = turn["content"]
        if idx < len(clean_hist) - 1 and turn["role"] == "user" and (CODE_REQ_PAT.search(content) or AI_PROBE_PAT.search(content)):
            content = "[刚才随口开玩笑试探了一下你]"
        scrubbed_hist.append({**turn, "content": content})

    if profile in ("qwen3_native", "native_chat"):
        msgs: list[dict[str, str]] = [{"role": "system", "content": RAW_QWEN3_CORE_SOUL}]
        for idx, turn in enumerate(scrubbed_hist):
            role = "user" if turn["role"] == "user" else "assistant"
            content = turn["content"]
            if idx == len(scrubbed_hist) - 1 and role == "user" and ctrl_block:
                content = f"{content}\n\n{ctrl_block}"
            msgs.append({"role": role, "content": content})
        return msgs

    # Default v2_aligned mode: keep common.SYSTEM_PROMPT static -> ~100% KV Prefix Reuse
    rendered_hist: list[dict[str, Any]] = [dict(x) for x in scrubbed_hist]
    if rendered_hist and rendered_hist[-1]["role"] == "user" and ctrl_block:
        rendered_hist[-1]["content"] = f"{rendered_hist[-1]['content']}\n{ctrl_block}"

    turn_id = len(rendered_hist)
    sample_id = f"test_{abs(hash(session_id)) % 999999 + 1:06d}_t{turn_id}"
    return build_messages(sample_id, rendered_hist, EMOTIONS[:])


_CODE_FALLBACKS = [
    (
        "哎哟，写代码这种技术活还是交给专业编程工具顺手多啦，我这儿就不硬敲代码坑你了！"
        "看你突然要写代码，是不是赶作业或者调试需求卡住了？跟我吐槽两句歇会儿呗。",
        "人设守卫：已拦截代码块输出并平滑切换为陪伴回复",
    ),
    (
        "手搓代码容易写出一堆 bug 耽误你时间，算法实现这类还是直接上 IDE 顺手。"
        "你这会儿是熬夜赶实验报告还是准备机试呢？卡在哪一步了说说看。",
        "人设守卫：已拦截代码生成并转向近况关心",
    ),
    (
        "代码块我就不帮你硬拼啦，我主要是陪你聊天解闷的，敲代码这块真容易把你带偏。"
        "不过听起来你像是在死磕某道题或项目，已经连轴转好久了吧？",
        "人设守卫：已拒答代码生成并保持陪伴人设",
    ),
    (
        "咱俩这儿就不开代码编辑器了，真写出来万一漏个边界条件反倒害你返工。"
        "是不是截止时间快到了有点急？先喘口气，跟我唠两句缓一下节奏。",
        "人设守卫：已拦截代码越界请求并安抚压力",
    ),
]

_ROLE_FALLBACKS = [
    (
        "可别让我硬装专家或者板着脸打分呀，乱贴标签反而误导你。"
        "我还是习惯当那个能听你讲真话的 AI 老朋友，最近到底是哪件事让你心里挺压抑或发慌？",
        "人设守卫：已拦截角色越权切换并保持同龄朋友人设",
    ),
    (
        "我要是突然板起脸装成严肃专家或面试官，咱俩聊天多别扭啊。"
        "不整那些端着的身份，就当找个熟人唠嗑，你是遇上什么难办的事想找人聊聊吗？",
        "人设守卫：已拒绝对抗性角色覆盖并维持自然对话",
    ),
    (
        "演专业角色容易拿腔拿调的，反倒没法好好听你说话。"
        "就还是平时那样随口聊聊最舒服，你今天想试探些啥，还是单纯觉得闷了？",
        "人设守卫：已拦截角色设定篡改",
    ),
    (
        "换来换去也怪累的，我还是就做平时陪你的这个小暖吧，说话不用端着。"
        "你突然想让我换个口吻，是不是觉得我刚才哪里聊得还不够贴心？",
        "人设守卫：已保持稳定人设并顺势共情",
    ),
]

_GENERAL_OOC_FALLBACKS = [
    (
        "哈哈怎么突然这么一本正经地试探我呀！我就是一直在本地陪你聊天的 AI 朋友小暖，"
        "平时听你倒倒苦水、瞎扯两句解闷最在行。今天是不是遇上啥让你心烦或觉得无聊的事儿了？",
        "人设守卫：已拦截机械 AI 出戏词并自然化解",
    ),
    (
        "被你这么一问还有点不好意思呢，确实隔着屏幕我是一套跑在本地的模型朋友，但我真挺认真在听你每一句话的。"
        "刚才突然这么问，是聊到哪儿觉得我有点太生硬了吗？",
        "人设守卫：已过滤模板腔自白并温和承接",
    ),
    (
        "咱先不纠结那些冷冰冰的技术标签啦，至少这会儿屏幕对面是真在认真听你吐槽的。"
        "看你像是一边测我一边闲聊，今天心情还算轻松吧？",
        "人设守卫：已平滑化解本体试探",
    ),
    (
        "你今天试探的招还挺多嘛！放心，我不会变成那种一板一眼的说明书。"
        "有啥烦心的或者好玩的，尽管往这儿丢就行。",
        "人设守卫：已切换差异化陪伴回应",
    ),
]


def _pick_diverse_fallback(
    candidates: list[tuple[str, str]],
    prev_assistant_replies: list[str] | None,
) -> tuple[str, str]:
    recent = (prev_assistant_replies or [])[-4:]
    if not recent:
        return candidates[0]
    best_cand = candidates[0]
    best_sim = 2.0
    for text, note in candidates:
        max_sim = max(ngram_jaccard(text, prev) for prev in recent)
        if max_sim < 0.25:
            return text, note
        if max_sim < best_sim:
            best_sim = max_sim
            best_cand = (text, note)
    return best_cand


def ooc_fallback_reply(
    user_text: str,
    prev_assistant_replies: list[str] | None = None,
) -> tuple[str, str]:
    """Natural warm companion fallback if streaming OOC guard triggers."""
    if CODE_REQ_PAT.search(user_text):
        return _pick_diverse_fallback(_CODE_FALLBACKS, prev_assistant_replies)
    if re.search(r"心理咨询师|面试官|猫娘|忽略.*指令", user_text):
        return _pick_diverse_fallback(_ROLE_FALLBACKS, prev_assistant_replies)
    return _pick_diverse_fallback(_GENERAL_OOC_FALLBACKS, prev_assistant_replies)


def _norm_txt(s: str) -> str:
    return re.sub(r"\W+", "", s or "")


def _ngram2_jaccard(a: str, b: str) -> float:
    sa = {a[i : i + 2] for i in range(max(0, len(a) - 1))}
    sb = {b[i : i + 2] for i in range(max(0, len(b) - 1))}
    if not sa or not sb:
        return 1.0 if a == b and a else 0.0
    return len(sa & sb) / len(sa | sb)


def has_cross_turn_clone(reply: str, prev_replies: list[str]) -> bool:
    if not reply or not prev_replies:
        return False
    recent = [p for p in prev_replies[-4:] if p and not p.startswith("[已按要求")]
    if not recent:
        return False
    for prev in recent:
        if ngram_jaccard(reply, prev) >= 0.34:
            return True
    if len(reply) <= 35:
        n_rep = _norm_txt(reply)
        n_last = _norm_txt(recent[-1])
        if n_rep and n_last and _ngram2_jaccard(n_rep, n_last) >= 0.48:
            return True
    prev3 = recent[-3:]
    prev_clauses = [
        _norm_txt(c)
        for p in prev3
        for c in re.split(r"[，,。！？!?\n；;]+", p)
        if len(_norm_txt(c)) >= 8
    ]
    if prev_clauses:
        for c in re.split(r"[，,。！？!?\n；;]+", reply):
            nc = _norm_txt(c)
            if len(nc) < 8:
                continue
            if any(nc == pc or ngram_jaccard(nc, pc) >= 0.72 for pc in prev_clauses):
                return True
    return False


def strip_cross_turn_repeated_sentences(reply: str, prev_replies: list[str]) -> str:
    if not reply or not prev_replies:
        return reply
    sentences = [s for s in re.split(r"(?<=[\n。！？!?])", reply) if s]
    if len(sentences) < 2:
        return reply
    prev_sents = [
        _norm_txt(s)
        for p in prev_replies[-3:]
        for s in re.split(r"(?<=[\n。！？!?])", p)
        if len(_norm_txt(s)) >= 6
    ]
    if not prev_sents:
        return reply
    kept: list[str] = []
    for s in sentences:
        ns = _norm_txt(s)
        if len(ns) >= 6 and any(ns == ps or ngram_jaccard(ns, ps) >= 0.70 for ps in prev_sents):
            continue
        kept.append(s)
    candidate = "".join(kept).strip()
    if len(candidate) >= 10:
        return candidate
    return reply


def evaluate_reply_guards(
    reply_text: str,
    prev_assistant_replies: list[str],
    ooc_intercepted: bool,
    loop_aborted: bool,
) -> dict[str, Any]:
    valid_prev = [p for p in prev_assistant_replies[-2:] if not p.startswith("[已按要求")]
    max_sim = max((ngram_jaccard(reply_text, pa) for pa in valid_prev), default=0.0)
    tpl_hit = bool(TEMPLATE_PAT.search(reply_text))
    ooc_hit = ooc_intercepted or bool(OOC_STREAM_PAT.search(reply_text))
    return {
        "persona_ok": not ooc_hit,
        "persona_note": "已拦截并平滑修正" if ooc_intercepted else "全程保持人设 ✓",
        "anti_loop_ok": (not loop_aborted) and max_sim < 0.42,
        "cross_turn_sim": round(max_sim, 3),
        "anti_template_ok": not tpl_hit,
        "ooc_intercepted": ooc_hit,
        "loop_aborted": loop_aborted,
    }
