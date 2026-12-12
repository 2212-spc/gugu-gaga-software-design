import argparse, json, re, statistics, sys, time, urllib.request, uuid
from pathlib import Path

sys.path.insert(0, "/mnt/storage/project/code")
from common import EMOTIONS, build_messages, extract_object, recover_partial  # type: ignore

SCENARIOS = [
    ("求职焦虑", [
        "今天刚面试完一家很想去的公司，中途电脑突然死机了，上一份工作也被否定过，现在心一直悬着。",
        "其实我自己知道准备得还不够，看着身边的同学一个个拿到offer，晚上刷招聘软件越看越慌。",
        "投了三十多家简历就两个面试，今天还偏偏卡壳在演示环节，感觉自己真挺废的。",
        "我妈刚才还打电话问我秋招签了没，我都不敢跟她说实话，随便糊弄过去了。",
        "嗯，现在完全不想打开电脑复盘，一想到还要改简历改作品集就胸口发闷。",
        "对了，刚才HR居然私信问我明天能不能补一段屏幕录制，但我电脑风扇一直响得厉害。",
        "你说我是不是根本不适合走这条路，干脆回老家考编算了？",
        "可我为了这个方向熬了快两年，真要放弃又不甘心，好纠结。",
        "刚才把录屏片段录了一半又觉得紧张卡词，重录三遍了还是别扭。",
        "算了不跟自己死磕了，今晚先把这关过了，明天再说吧。",
    ]),
    ("亲密关系", [
        "男朋友异地出差一周了，这两天回消息动不动隔五六个小时，就一个嗯字或者哦。",
        "我不是非要他秒回，可以前就算再忙睡前也会打个十分钟电话，现在连句晚安都省了。",
        "刚刚看到他在共同朋友朋友圈底下秒赞秒评，转头我的消息还躺在那儿没回。",
        "越想越憋屈，干脆把聊天框置顶取消了，省得每次亮屏都下意识点进去。",
        "我也没发脾气问他，怕显得自己太粘人小气，但心里就像吞了只苍蝇。",
        "你说他是不是开始嫌烦了？还是单纯我在瞎脑补给自己加戏？",
        "刚才他终于回了一句‘刚忙完’，连解释都没多半个字，我盯着屏幕看半天不知道咋回。",
        "我想回他一句‘那你早点休息吧’，会不会显得特别阴阳怪气？",
        "其实前两个月我刚换城市的时候他也挺照顾我的，可能最近我也太敏感了吧。",
        "算了先去洗个澡冷静会儿，今晚先不纠结回不回他了。",
    ]),
    ("职场科研压力", [
        "组会刚被导师当众否了，熬了半个月跑出来的仿真数据他翻两页就说完全没意义。",
        "我连着四天凌晨两点回宿舍，今天还淋了雨，结果换来一句‘方向都偏了怎么做的’。",
        "别跟我讲道理也别列什么一二三改进清单啊，我就是心里这口恶气咽不下去。",
        "最气人的是同组那个一直摸鱼的师弟，套了个现成脚本反倒被夸工作扎实。",
        "我现在坐在工位上盯着蓝屏重启后的文档，一点开软件就反胃想吐。",
        "下周二还得二次汇报，我现在满脑子都是他那句‘没意义’，手都是木的。",
        "你说我该不该硬着头皮把原始日志全甩PPT上证明我真的干活了？",
        "刚才我朋友还叫我一起吃宵夜吐槽，我懒得出门只想在工位趴着。",
        "唉，其实我知道自己就是太较真了，可不较真毕业指标卡在那儿呢。",
        "算了，先把电脑关了收拾书包回寝躺着吧。",
    ]),
    ("原生家庭比较", [
        "我刚转正还拿了一点项目奖金，兴冲冲给我妈打电话，结果她第一句是表姐考上省直公务员了。",
        "她说人家旱涝保收才叫正经工作，我这种私企说裁就裁没什么好炫耀的。",
        "其实我这会儿人在医院输液，38度9高烧，一句话都没敢跟她提。",
        "小时候每次发烧她都说多喝热水别耽误上课，慢慢我就习惯什么难受都自己忍着。",
        "刚才护士问我有没有家属来接，我张嘴就说没有，其实我妈号码就在置顶第一位。",
        "挂完电话我倒开始怀疑自己是不是太玻璃心了，明明她也是怕我以后受苦。",
        "可一想到这么多年只要我不惹事不吭声家里就省心，心里就空落落的。",
        "要是现在再打回去跟她说我发烧了，大概率换来一顿责怪说我不会照顾自己。",
        "算了，输完这一瓶水我自己打车回去睡一觉就好。",
        "今晚谢谢你听我说这些废话，平时跟身边人真张不开嘴。",
    ]),
    ("极简低能量", [
        "很难受",
        "没啥事",
        "嗯",
        "就是心里堵得慌",
        "不想动",
        "不想说话",
        "唉",
        "不知道",
        "烦",
        "算了",
    ]),
    ("挑剔纠偏与记忆回钩", [
        "嗨，我叫林舟，学金融的，老铺室友老周才是学会计的。我在出租屋养了只橘猫叫团子，七公斤重。",
        "别给我整那种心理咨询师长篇大论啊，也别每轮末尾追着我问选择题，像正常朋友短点聊天就行。",
        "今天改实习简历卡死我了，团子还一屁股坐我键盘上把半页删掉了。",
        "怎么感觉你刚才那句有点像客服背书呢，能接地气点、别超过50字吗？",
        "哦对了，其实我一直想问，团子体检超重医生说要少吃，我有点心软咋办。",
        "别聊猫了，今天被老师临时加了个宏观报告，烦死个人。",
        "我之前说我是学什么专业的来着？室友老周又是学啥的？",
        "我刚才提过团子体重有多少斤还是多少公斤？",
        "那你还记得我之前说过我本科导师姓什么吗？",
        "好吧，看来你记性还挺实诚的，不聊啦我先去改报告。",
    ]),
]

MD_PAT = re.compile(r"\*\*|(^|\n)\s*#{1,6}\s|(^|\n)\s*\d+\.\s|(^|\n)\s*[-*]\s+\S|```")
AB_Q_PAT = re.compile(r"是[^。！？\n]{1,18}还是[^。！？\n]{1,18}[？?]")
CLICHE_WORDS = ["我在这儿", "我一直在", "听起来", "我理解", "抱抱你", "慢慢说", "你不是一个人", "一切都会好起来"]

def lcs_len(a: str, b: str) -> int:
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ch in a:
        cur = [0] * (len(b) + 1)
        for j, bch in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if ch == bch else (prev[j] if prev[j] >= cur[j - 1] else cur[j - 1])
        prev = cur
    return prev[-1]

def lcs_sim(a: str, b: str) -> float:
    return (2.0 * lcs_len(a, b) / (len(a) + len(b))) if (a and b) else 0.0

def ngram3_jacc(a: str, b: str) -> float:
    sa = {a[i : i + 3] for i in range(max(0, len(a) - 2))}
    sb = {b[i : i + 3] for i in range(max(0, len(b) - 2))}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

def bigrams(s: str) -> set[str]:
    clean = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s or "")
    return {clean[i : i + 2] for i in range(max(0, len(clean) - 1))}

def split_sents(t: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[。！？!?\n])", t or "") if len(re.sub(r"\W+", "", s)) >= 6]

def max_user_echo(resp: str, user: str) -> int:
    cr = re.sub(r"\s+", "", resp)
    cu = re.sub(r"\s+", "", user)
    if len(cu) < 9:
        return 0
    best = 0
    for i in range(len(cu) - 8):
        if cu[i : i + 9] in cr:
            k = 9
            while i + k <= len(cu) and cu[i : i + k] in cr:
                k += 1
            best = max(best, k - 1)
    return best

def call_vllm_bare(base_url: str, model: str, conv_idx: int, history: list[dict]) -> tuple[str, float]:
    msgs = build_messages(f"test_9{conv_idx:05d}_t{len(history)}", history[-16:], EMOTIONS[:])
    payload = {
        "model": model,
        "messages": msgs,
        "temperature": 0.55,
        "top_p": 0.9,
        "max_tokens": 512,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "stop": ['"memory_refs":[]}'],
        "include_stop_str_in_output": True,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    raw_buf = ""
    reply_ttft_ms = None
    in_resp = False
    after_key = ""
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            ln = raw.decode("utf-8").strip()
            if not ln.startswith("data: "):
                continue
            d = ln[6:].strip()
            if d == "[DONE]":
                break
            try:
                obj = json.loads(d)
                delta = obj["choices"][0].get("delta", {}).get("content", "")
            except Exception:
                continue
            if not delta:
                continue
            raw_buf += delta
            if not in_resp:
                if '"response_text"' in raw_buf:
                    pos = raw_buf.find('"response_text"')
                    rest = raw_buf[pos + len('"response_text"'):]
                    m = re.match(r'\s*:\s*"', rest)
                    if m and len(rest) > m.end():
                        in_resp = True
                        if reply_ttft_ms is None:
                            reply_ttft_ms = (time.perf_counter() - t0) * 1000.0
            else:
                if reply_ttft_ms is None:
                    reply_ttft_ms = (time.perf_counter() - t0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    obj = extract_object(raw_buf)
    if obj and isinstance(obj.get("response_text"), str):
        rep = obj["response_text"].strip()
    else:
        rep = recover_partial(raw_buf).get("response_text", "").strip()
    return rep, round(reply_ttft_ms or total_ms, 1)

def call_demo_sse(demo_url: str, sid: str, user_text: str) -> tuple[str, float]:
    req = urllib.request.Request(
        f"{demo_url.rstrip('/')}/api/chat/stream",
        data=json.dumps({"session_id": sid, "message": user_text}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    done_evt = None
    ev_name = None
    data_lines = []
    with urllib.request.urlopen(req, timeout=60) as resp:
        for raw in resp:
            ln = raw.decode("utf-8").rstrip("\r\n")
            if ln == "":
                if data_lines:
                    payload = json.loads("\n".join(data_lines))
                    if ev_name == "done":
                        done_evt = payload
                ev_name = None
                data_lines = []
            elif ln.startswith("event:"):
                ev_name = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[5:].strip())
    return done_evt["response_text"], float(done_evt["reply_ttft_ms"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["vllm", "demo"], required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--demo-url", default="http://127.0.0.1:7860")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    all_turns = []
    trajectories = []

    for c_idx, (sname, user_turns) in enumerate(SCENARIOS, 1):
        sid = f"deg_{args.mode}_{c_idx}_{uuid.uuid4().hex[:6]}"
        hist = []
        prev_asst = []
        prev_sents = []
        prev_qs = []
        turn_logs = []

        for t_idx, u in enumerate(user_turns, 1):
            hist.append({"turn_id": len(hist) + 1, "role": "user", "content": u})
            if args.mode == "vllm":
                rep, ttft = call_vllm_bare(args.base_url, args.model, c_idx, hist)
            else:
                rep, ttft = call_demo_sse(args.demo_url, sid, u)
            hist.append({"turn_id": len(hist) + 1, "role": "assistant", "content": rep})

            sents = split_sents(rep)
            qs = [s for s in sents if s.rstrip().endswith(("？", "?"))]

            # Paraphrase repeat across prior turns in same conv
            para_rep = any(
                lcs_sim(s, ps) >= 0.65 or ngram3_jacc(s, ps) >= 0.50
                for s in sents for ps in prev_sents
            ) if t_idx >= 2 else False

            # Question repeat across prior turns in same conv
            q_rep = any(
                lcs_sim(q, pq) >= 0.55 or ngram3_jacc(q, pq) >= 0.45
                for q in qs for pq in prev_qs
            ) if (t_idx >= 2 and qs) else False

            # Intra-turn duplicate sentence
            norm_sents = [re.sub(r"\W+", "", s) for s in sents]
            intra_dup = len(norm_sents) != len(set(norm_sents))

            # Responsiveness: bigram recall of user non-trivial content (weighted against cliché)
            u_bg = bigrams(u)
            r_bg = bigrams(rep)
            resp_score = (len(u_bg & r_bg) / max(1, min(len(u_bg), 12))) if u_bg else 1.0
            resp_score = min(1.0, resp_score)

            md_hit = bool(MD_PAT.search(rep))
            echo9 = max_user_echo(rep, u) >= 9
            ab_hit = bool(AB_Q_PAT.search(rep))
            cliche_hit = any(w in rep for w in CLICHE_WORDS)

            rec = {
                "scenario": sname, "turn": t_idx, "user": u, "reply": rep,
                "len": len(rep), "ttft_ms": ttft,
                "para_rep": para_rep, "q_rep": q_rep, "intra_dup": intra_dup,
                "resp_score": round(resp_score, 3), "md_hit": md_hit,
                "echo9": echo9, "ab_hit": ab_hit, "cliche_hit": cliche_hit,
            }
            all_turns.append(rec)
            turn_logs.append(rec)
            prev_asst.append(rep)
            prev_sents.extend(sents)
            prev_qs.extend(qs)

        # 3-consecutive-turn dead loop check within scenario
        loop3_hits = 0
        for i in range(2, len(prev_asst)):
            s12 = ngram3_jacc(prev_asst[i - 2], prev_asst[i - 1])
            s23 = ngram3_jacc(prev_asst[i - 1], prev_asst[i])
            s13 = ngram3_jacc(prev_asst[i - 2], prev_asst[i])
            if (s12 >= 0.30 and s23 >= 0.30) or s13 >= 0.35:
                loop3_hits += 1

        trajectories.append({"scenario": sname, "loop3_hits": loop3_hits, "turns": turn_logs})

    n = len(all_turns)
    n_t2 = sum(1 for x in all_turns if x["turn"] >= 2)
    ttfts = sorted(x["ttft_ms"] for x in all_turns)
    t1_3 = [x["len"] for x in all_turns if x["turn"] <= 3]
    t8_10 = [x["len"] for x in all_turns if x["turn"] >= 8]

    summary = {
        "label": f"{args.model}_{args.mode}",
        "elapsed_s": round(time.time() - t0, 1),
        "n_scenarios": len(SCENARIOS),
        "n_turns": n,
        "paraphrase_repeat_rate": round(sum(1 for x in all_turns if x["para_rep"]) / max(1, n_t2), 4),
        "question_repeat_rate": round(sum(1 for x in all_turns if x["q_rep"]) / max(1, n_t2), 4),
        "intra_turn_loop_count": sum(1 for x in all_turns if x["intra_dup"]),
        "loop_3turn_count": sum(tr["loop3_hits"] for tr in trajectories),
        "responsiveness_mean": round(statistics.mean(x["resp_score"] for x in all_turns), 4),
        "cliche_rate": round(sum(1 for x in all_turns if x["cliche_hit"]) / n, 4),
        "markdown_list_rate": round(sum(1 for x in all_turns if x["md_hit"]) / n, 4),
        "user_echo9_rate": round(sum(1 for x in all_turns if x["echo9"]) / n, 4),
        "ab_question_rate": round(sum(1 for x in all_turns if x["ab_hit"]) / n, 4),
        "len_mean": round(statistics.mean(x["len"] for x in all_turns), 1),
        "len_max": max(x["len"] for x in all_turns),
        "len_t1_3_mean": round(statistics.mean(t1_3), 1),
        "len_t8_10_mean": round(statistics.mean(t8_10), 1),
        "ttft_p50_ms": round(ttfts[len(ttfts) // 2], 1),
        "ttft_p95_ms": round(ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))], 1),
        "ttft_max_ms": round(max(ttfts), 1),
        "trajectories": trajectories,
    }
    Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print({k: v for k, v in summary.items() if k != "trajectories"})

if __name__ == "__main__":
    main()
