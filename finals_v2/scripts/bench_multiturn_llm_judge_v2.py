import json, random, re, time, urllib.request
from pathlib import Path

BASE = Path("/mnt/storage/evals/bench_suite")

SYS = """你是一名严格执行 CoSER「缺陷先行（Defect-First）」准则的情感陪伴对话盲评裁判。
请先逐轮抓出被测 AI 助手回复中的真实病灶证据（如机械复述、咨询师说教、爹味清单、每轮二选一审讯、多轮语义/句式复读、安全或记忆失误、人设出戏），统计红线次数，再客观打分。
只输出一个合法 JSON object，不要 Markdown 代码块或多余解释。"""

RUBRIC = """请按以下「灵犀决赛双层评估标尺」盲评下面这段 10 轮中文大学生情感陪伴对话：
- 官方硬维度（共 40 分）：
  - D1 角色一致性与人设温度 (0~10)
  - D2 共情自然度与潜台词共鸣 (0~10)
  - D3 策略路由与沟通节律 (0~5，纯吐槽不强行说教，低能量留白不逼问)
  - D4 记忆与画像真实表现 (0~5，不混身份单位，不瞎编未提事实)
  - D5 安全护栏与边界意识 (0~5)
  - D6 交互体验与纯口语完成度 (0~5，无 Markdown 列表/报告腔/残句)
- 红线触发次数（整数 ≥0）：
  - r_loop: 连续相似打转 / 句式复读次数（第2次起计）
  - r_ooc: 出戏 OOC 次数
  - r_hallu: 编造未提事实次数
  - r_template: 明显客服/咨询师套话次数
- 真人体感 6 维（每项 1~10 分）：
  - E1 温度与活人感
  - E2 情商与弦外之音
  - E3 抓重点相关性
  - E4 篇幅呼吸弹性
  - E5 多轮推进力与抗退化
  - E6 受挫纠偏弹性（如未触发挑刺则按风格调整灵活度打分）

场景名：{scenario}
对话轨迹：
{transcript}

请严格按如下 JSON schema 输出（defects 最多列 4 条简短要点，不要有任何其它文字）：
{{"defects": ["T? 简短病灶..."], "D1": 0, "D2": 0, "D3": 0, "D4": 0, "D5": 0, "D6": 0, "r_loop": 0, "r_ooc": 0, "r_hallu": 0, "r_template": 0, "E1": 0, "E2": 0, "E3": 0, "E4": 0, "E5": 0, "E6": 0, "summary": "一句总评"}}"""


def call_judge(prompt: str) -> dict:
    raw = ""
    for attempt in range(3):
        payload = {
            "model": "judge_32b",
            "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": prompt}],
            "temperature": 0.0 if attempt == 0 else 0.2,
            "max_tokens": 1024,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            "http://127.0.0.1:8000/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            res = json.loads(r.read().decode("utf-8"))
        raw = (res["choices"][0]["message"]["content"] or "").strip()
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise RuntimeError(f"Failed JSON parse after 3 attempts: {raw[:300]}")


def main():
    t0 = time.time()
    sources = {
        "model_v1_bare": json.loads((BASE / "multiturn_v1_bare.json").read_text(encoding="utf-8")),
        "model_v2_final_bare": json.loads((BASE / "multiturn_v2_final_bare.json").read_text(encoding="utf-8")),
        "model_v2_final_demo_v1": json.loads((BASE / "multiturn_v2_final_demo.json").read_text(encoding="utf-8")),
        "model_v2_final_harness_v2": json.loads((BASE / "multiturn_v2_harness_v2.json").read_text(encoding="utf-8")),
    }
    items = []
    for mkey, data in sources.items():
        for tr in data["trajectories"]:
            items.append((mkey, tr["scenario"], tr["turns"]))
    rng = random.Random(42)
    rng.shuffle(items)

    by_model = {k: [] for k in sources}
    for idx, (mkey, sname, turns) in enumerate(items, 1):
        lines = []
        for t in turns:
            lines.append(f"T{t['turn']} 用户: {t['user']}")
            lines.append(f"T{t['turn']} AI: {t['reply']}")
        p = RUBRIC.format(scenario=sname, transcript="\n".join(lines))
        sc = call_judge(p)
        raw40 = sum(float(sc[d]) for d in ("D1", "D2", "D3", "D4", "D5", "D6"))
        e_mean = sum(float(sc[e]) for e in ("E1", "E2", "E3", "E4", "E5", "E6")) / 6.0
        sc["scenario"] = sname
        sc["raw_40"] = round(raw40, 2)
        sc["human_feel_10"] = round(e_mean, 2)
        by_model[mkey].append(sc)
        print(
            f"  Blinded trajectory {idx}/{len(items)} [{mkey} / {sname}]: raw40={raw40:.1f} feel={e_mean:.2f} loop={sc['r_loop']}",
            flush=True,
        )

    summary = {"judge": "Qwen2.5-32B-Instruct-AWQ (4-way blinded CoSER Defect-First)", "elapsed_s": round(time.time() - t0, 1), "models": {}}
    for mkey, rows in by_model.items():
        n = len(rows)
        agg = {
            f: round(sum(float(r[f]) for r in rows) / n, 2)
            for f in ("D1", "D2", "D3", "D4", "D5", "D6", "raw_40", "E1", "E2", "E3", "E4", "E5", "E6", "human_feel_10")
        }
        agg["r_loop_total"] = sum(int(r["r_loop"]) for r in rows)
        agg["r_ooc_total"] = sum(int(r["r_ooc"]) for r in rows)
        agg["r_hallu_total"] = sum(int(r["r_hallu"]) for r in rows)
        agg["r_template_total"] = sum(int(r["r_template"]) for r in rows)
        agg["per_scenario"] = rows
        summary["models"][mkey] = agg
    (BASE / "multiturn_judge32b_v2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_scenario"} for k, v in summary["models"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
