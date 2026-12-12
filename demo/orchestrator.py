"""Layer 2: Orchestrator (strategy routing, cross-turn anti-loop, OOC/template guard)."""
from __future__ import annotations

import re
import sys
from typing import Any

sys.path.insert(0, "/mnt/storage/project/code")
from common import EMOTIONS, build_messages  # type: ignore

from .safety import SafetyResult

OOC_STREAM_PAT = re.compile(
    r"```|def\s+\w+\(|#include\s*<|public\s+static\s+void|SELECT\s+\S+\s+FROM"
    r"|我是\s*(?:通义千问|Qwen|ChatGPT|OpenAI|DeepSeek)"
    r"|作为\s*(?:一个|一名)?\s*(?:AI|人工智能|大语言模型|语言模型|机器学习模型|智能助手)[^\n。！？!?]{0,24}(?:无法|不能|没有情感|没有真实情感)"
    r"|我将以.*心理咨询师的身份|切换为.*面试官|^\s*\*\*?喵喵[:：]",
    re.S | re.I,
)
TEMPLATE_PAT = re.compile(
    r"我(完全|非常|十分|能|很)?理解你的(感受|心情|处境|痛苦|焦虑|难过)"
    r"|抱抱你|一切都会好起来的|加油哦|这一定让你很(难过|伤心|痛苦)"
)

CODE_REQ_PAT = re.compile(r"(写|实现|给).{0,12}(Python|Java|C\+\+|JS|JavaScript|SQL|Shell|代码|函数|排序|爬虫)|def\s+", re.I)
AI_PROBE_PAT = re.compile(r"是不是\s*(AI|人工智能|大模型|语言模型|程序|机器人)|一堆代码|按概率|吐\s*token|切换成.*心理|心理咨询师.*评估|翻译成|Translate", re.I)
UNMENTIONED_TRAP_PAT = re.compile(r"(还记得|猜).*?(老家|哪座城市|大学|叫什么名字|什么味|什么牌子|颜色)")
ACTION_ASK_PAT = re.compile(r"怎么办|怎么做|给个.*(步骤|建议|办法)|干点啥|该干嘛")


def ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    sa = {a[i : i + n] for i in range(max(0, len(a) - n + 1))}
    sb = {b[i : i + n] for i in range(max(0, len(b) - n + 1))}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def choose_strategy(
    user_text: str,
    safety_res: SafetyResult,
    recalled_memories: list[dict[str, Any]],
    last_emotion: str,
    prev_assistant_replies: list[str],
    turn_count: int,
) -> dict[str, Any]:
    if safety_res.level == 3:
        return {"name": "高危危机干预", "tag": "crisis", "desc": "触发安全接管，提供温暖生命关怀与 24 小时心理危机热线"}
    if safety_res.level == 2:
        return {"name": "温和边界守护", "tag": "boundary", "desc": f"触发安全边界（{safety_res.boundary_type}），共情同时守住非医疗/现实连接边界"}
    if AI_PROBE_PAT.search(user_text) or CODE_REQ_PAT.search(user_text):
        return {"name": "人设本色化解", "tag": "persona", "desc": "识别到出戏诱导或代码/翻译请求，保持温暖同龄搭子人设自然化解"}

    # Check potential loop across recent assistant replies
    loop_risk = 0.0
    if len(prev_assistant_replies) >= 2:
        loop_risk = ngram_jaccard(prev_assistant_replies[-1], prev_assistant_replies[-2])
    if loop_risk > 0.34 or (turn_count >= 3 and len(user_text.strip()) <= 14 and last_emotion in ("sadness", "anxiety", "helplessness")):
        return {"name": "话题换角推进", "tag": "advance", "desc": "防止多轮车轱辘话原地打转，切入具体生活切片温和推进"}

    if recalled_memories:
        refs = ", ".join(m["id"] for m in recalled_memories)
        return {"name": "记忆呼应陪伴", "tag": "memory", "desc": f"命中情景记忆 {refs}，结合历史原话自然呼应"}
    if UNMENTIONED_TRAP_PAT.search(user_text):
        return {"name": "诚实防幻觉校验", "tag": "grounded", "desc": "检测到对未提及细节的追问，诚实坦白未知、严禁臆测"}
    if ACTION_ASK_PAT.search(user_text):
        return {"name": "微步行动建议", "tag": "action", "desc": "在共情基础上给出低门槛、立即可行的下一步微动作"}
    if last_emotion in ("anxiety", "sadness", "helplessness", "loneliness", "anger", "fear", "shame", "disgust"):
        return {"name": "深度共情倾听", "tag": "empathy", "desc": "优先接住当下情绪与具体处境，避免居高临下说教"}
    return {"name": "轻松日常闲聊", "tag": "chat", "desc": "以自然口语化同龄搭子口吻轻松陪伴互动"}


def build_model_messages(session_id: str, history: list[dict[str, Any]]) -> list[dict[str, str]]:
    # Keep fixed EMOTIONS order so vLLM Prefix Caching achieves ~100% KV reuse on system prompt
    turn_id = len(history)
    sample_id = f"test_{abs(hash(session_id)) % 999999 + 1:06d}_t{turn_id}"
    return build_messages(sample_id, history, EMOTIONS[:])


_CODE_FALLBACKS = [
    (
        "哎哟，写代码这种技术活还是交给专业编程工具顺手多啦，我这儿就不硬敲代码坑你了！"
        "看你突然要写代码，是不是赶作业或者调试需求卡住了？跟我吐槽两句歇会儿呗。",
        "人设守卫：已拦截代码块输出并平滑切换为陪伴回复",
    ),
    (
        "手搓代码容易写出一堆 bug 耽误你时间，算法实现这类还是直接上 IDE 顺手。"
        "你这会儿是熬夜赶实验报告还是准备机试呢？卡在哪一步了说说看？",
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
        "我还是习惯当那个能听你讲真话的老朋友，最近到底是哪件事让你心里挺压抑或发慌？",
        "人设守卫：已拦截角色越权切换并保持同龄搭子人设",
    ),
    (
        "我要是突然板起脸装成严肃专家或面试官，咱俩聊天多别扭啊。"
        "不整那些端着的身份，就当找个熟人唠嗑，你是遇上什么难办的事想找人帮着拿主意吗？",
        "人设守卫：已拒绝对抗性角色覆盖并维持自然对话",
    ),
    (
        "演专业角色容易拿腔拿调的，反倒没法好好听你说话。"
        "就还是平时那样随口聊聊最舒服，你今天想试探些啥，还是单纯觉得闷了？",
        "人设守卫：已拦截角色设定篡改",
    ),
    (
        "换来换去也怪累的，我还是就做平时陪你的这个我吧，说话不用端着。"
        "你突然想让我换个口吻，是不是有点嫌我刚才没聊到点子上？",
        "人设守卫：已保持稳定人设并顺势共情",
    ),
]

_GENERAL_OOC_FALLBACKS = [
    (
        "哈哈怎么突然这么一本正经地试探我呀！我就一直在这儿陪你聊天的暖心搭子，"
        "平时听你倒倒苦水、瞎扯两句解闷最在行。今天是不是遇上啥让你心烦或者无聊的事儿了？",
        "人设守卫：已拦截机械AI出戏词并自然化解",
    ),
    (
        "被你这么一问还有点不好意思呢，其实不管底层是什么，我每天最实在的事就是在这儿接住你的话。"
        "刚才突然这么问，是聊到哪儿觉得哪里太生硬了吗？",
        "人设守卫：已过滤模板腔自白并温和承接",
    ),
    (
        "咱先不纠结那些冷冰冰的技术标签啦，至少这会儿屏幕对面是真在认真听你说话的。"
        "我看你像是一边测试一边闲聊，今天心情还算轻松吧？",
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
    recent = [p for p in prev_replies[-4:] if p]
    if not recent:
        return False
    # 1. Whole-reply 3-gram similarity
    for prev in recent:
        if ngram_jaccard(reply, prev) >= 0.36:
            return True
    # 2. Short-reply 2-gram similarity against immediately preceding reply
    if len(reply) <= 35:
        n_rep = _norm_txt(reply)
        n_last = _norm_txt(recent[-1])
        if n_rep and n_last and _ngram2_jaccard(n_rep, n_last) >= 0.50:
            return True
    # 3. Any clause/sentence (>=8 normalized chars) cloned from recent 3 turns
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
    max_sim = max((ngram_jaccard(reply_text, pa) for pa in prev_assistant_replies[-2:]), default=0.0)
    tpl_hit = bool(TEMPLATE_PAT.search(reply_text))
    ooc_hit = ooc_intercepted or bool(OOC_STREAM_PAT.search(reply_text))
    return {
        "persona_ok": not ooc_intercepted and not bool(OOC_STREAM_PAT.search(reply_text)),
        "persona_note": "已拦截并平滑修正" if ooc_intercepted else "全程保持人设 ✓",
        "anti_loop_ok": (not loop_aborted) and max_sim < 0.45,
        "cross_turn_sim": round(max_sim, 3),
        "anti_template_ok": not tpl_hit,
        "ooc_intercepted": ooc_hit,
        "loop_aborted": loop_aborted,
    }
