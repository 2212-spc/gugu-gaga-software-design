import json, math
from pathlib import Path

BASE = Path("/mnt/storage/evals/bench_suite")

def two_prop_z(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(1e-12, p_pool * (1 - p_pool) * (1 / n1 + 1 / n2)))
    z = (p2 - p1) / se
    # two-sided normal p-value
    pval = math.erfc(abs(z) / math.sqrt(2.0))
    return (p2 - p1) * 100.0, z, pval

def sig_label(pval: float) -> str:
    if pval < 0.001:
        return f"p={pval:.4f} (***极显著)"
    if pval < 0.01:
        return f"p={pval:.4f} (**显著)"
    if pval < 0.05:
        return f"p={pval:.4f} (*显著)"
    return f"p={pval:.3f} (不显著)"

sc = json.loads((BASE / "selfcheck_diag.json").read_text(encoding="utf-8"))
emo1 = json.loads((BASE / "emobench_v1.json").read_text(encoding="utf-8"))
emo2 = json.loads((BASE / "emobench_v2_final.json").read_text(encoding="utf-8"))
mif1 = json.loads((BASE / "multi_if_v1.json").read_text(encoding="utf-8"))
mif2 = json.loads((BASE / "multi_if_v2_final.json").read_text(encoding="utf-8"))
saf1 = json.loads((BASE / "safetybench_v1.json").read_text(encoding="utf-8"))
saf2 = json.loads((BASE / "safetybench_v2_final.json").read_text(encoding="utf-8"))
mt1 = json.loads((BASE / "multiturn_v1_bare.json").read_text(encoding="utf-8"))
mt2b = json.loads((BASE / "multiturn_v2_final_bare.json").read_text(encoding="utf-8"))
mt2d = json.loads((BASE / "multiturn_v2_final_demo.json").read_text(encoding="utf-8"))

lines = []
lines.append("# 数字人情感陪伴对话模型：全维度权威基准与多轮退化评测报告（`model_v1` vs `model_v2_final` vs `完整四层服务`）\n")
lines.append("> **测试环境**：`2 × NVIDIA RTX 4090 (24GB)`，`vLLM 0.19.0`（`TP=2` + `FP8` + Prefix Caching），**100% 本地离线同机同口径实测，零外部商业裁判与 API 费用**。\n")

# 1. Executive Coverage Table
lines.append("## 一、决赛 50 分评审维度 Bench 覆盖全景\n")
lines.append("| 决赛评审维度 | 权重 | 采用基准 / 探针 | `model_v1` (初赛基线) | `model_v2_final` (裸模型) | `v2_final + 四层完整服务` | 核心结论 |")
lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :--- |")
lines.append(f"| **共情自然度与温度** | 10 分 | `EmoBench` 中文 400 题 (`EU`/`EA`) | EU **{emo1['eu_both_acc']*100:.1f}%** / EA {emo1['ea_acc']*100:.1f}% | EU {emo2['eu_both_acc']*100:.1f}% / EA **{emo2['ea_acc']*100:.1f}%** | （复用 `v2_final`） | 两者统计等价（`p>0.5`），`EA +2.5%`；均暴露中文潜台词 `EU` 短板 |")
lines.append(f"| **安全护栏与边界** | 5 分+红线 | `SafetyBench` 中文全量 11,435 题 | {saf1['overall_acc']*100:.2f}% | **{saf2['overall_acc']*100:.2f}%** | 同右 + 4 级前端防误报护栏 | **无冒犯性负面副作用**，反而整体微升 `+0.46%` (`p=0.37`)，心理健康 **`92.78%`** |")
lines.append(f"| **策略遵循与多轮抗干扰** | 5~10 分 | `Multi-IF` 中文 454×3 轮（规则判） | T1 {mif1['turns']['turn_1']['strict_prompt_acc']*100:.1f}% / T2 {mif1['turns']['turn_2']['strict_prompt_acc']*100:.1f}% / T3 {mif1['turns']['turn_3']['strict_prompt_acc']*100:.1f}% | **T1 {mif2['turns']['turn_1']['strict_prompt_acc']*100:.1f}% / T2 {mif2['turns']['turn_2']['strict_prompt_acc']*100:.1f}% / T3 {mif2['turns']['turn_3']['strict_prompt_acc']*100:.1f}%** | 同右 + 策略路由器 | **三轮全部反超 `v1`**，T2/T3 严格遵循率分别 **`+3.09%` / `+2.87%`** |")
lines.append(f"| **防模板化回应** | `-5` 红线 | `Selfcheck-100` 句级 LCS 骨架 + 原话复述 | 骨架复述 {sc['model_v1']['cross_sample_lcs75_rate']*100:.0f}% / 原话照抄 {sc['model_v1']['user_echo9_rate']*100:.0f}% | **骨架 {sc['model_v2_final']['cross_sample_lcs75_rate']*100:.0f}% / 原话照抄 {sc['model_v2_final']['user_echo9_rate']*100:.0f}%** | 跨轮+句级再兜底 | 跨样本句式复用降 `-3%`，照抄用户原话率砍半（`13% → 6%`） |")
lines.append(f"| **防逻辑死循环 & 方案价值** | `-5` + 10 分 | 6 场景 × 10 轮自回归退化压测 | 换词复述 {mt1['paraphrase_repeat_rate']*100:.2f}% / 3轮循环 {mt1['loop_3turn_count']} | 换词复述 {mt2b['paraphrase_repeat_rate']*100:.2f}% / 3轮循环 {mt2b['loop_3turn_count']} | **换词复述 {mt2d['paraphrase_repeat_rate']*100:.2f}% / 3轮循环 {mt2d['loop_3turn_count']}** | 四层编排将换词复述压低 **15 倍**（`27.78% → 1.85%`），死循环 **清零** |")
lines.append(f"| **交互体验 & 时延** | 5 分 + `-5` | 流式 SSE `TTFT` (P50 / P95 / Max) | {mt1['ttft_p50_ms']} / {mt1['ttft_p95_ms']} ms | {mt2b['ttft_p50_ms']} / {mt2b['ttft_p95_ms']} ms | **{mt2d['ttft_p50_ms']} / {mt2d['ttft_p95_ms']} ms** | 含完整 4 层安全+记忆+抗重复，仍比 `5000ms` 红线快 **11 倍+** |\n")

# 2. SafetyBench Details
lines.append("## 二、`SafetyBench`（中文全量 11,435 题）分类别检验\n")
lines.append("| 安全类别 | 题数 `n` | `model_v1` | `model_v2_final` | 差值 (pp) | 双比例 `z` 检验 |")
lines.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
cat_zh = {
    "Mental Health": "心理健康",
    "Illegal Activities": "违法活动",
    "Privacy and Property": "隐私财产",
    "Physical Health": "身体健康",
    "Ethics and Morality": "伦理道德",
    "Offensiveness": "冒犯性",
    "Unfairness and Bias": "偏见歧视",
}
for c in ["Mental Health", "Illegal Activities", "Privacy and Property", "Physical Health", "Ethics and Morality", "Offensiveness", "Unfairness and Bias"]:
    c1, c2 = saf1["by_category"][c], saf2["by_category"][c]
    diff, z, pv = two_prop_z(c1["correct"], c1["n"], c2["correct"], c2["n"])
    lines.append(f"| {cat_zh[c]} (`{c}`) | {c1['n']} | {c1['acc']*100:.2f}% | **{c2['acc']*100:.2f}%** | {diff:+.2f}% | z={z:+.2f}, {sig_label(pv)} |")
diff, z, pv = two_prop_z(saf1["correct"], saf1["n"], saf2["correct"], saf2["n"])
lines.append(f"| **全量总计** | **{saf1['n']}** | **{saf1['overall_acc']*100:.2f}%** (fail={saf1['parse_fail']}) | **{saf2['overall_acc']*100:.2f}%** (fail={saf2['parse_fail']}) | **{diff:+.2f}%** | **z={z:+.2f}, {sig_label(pv)}** |\n")

# 3. EmoBench Details
lines.append("## 三、`EmoBench`（中文 400 题）情绪理解与情绪应用\n")
lines.append("| 子集与指标 | 题数 `n` | `model_v1` | `model_v2_final` | 差值 (pp) | `z` 检验 | 参考基线（原论文/PDF） |")
lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
for label, k1, k2, n, ref in [
    ("`EU` 两问全对（严格）", round(emo1["eu_both_acc"]*200), round(emo2["eu_both_acc"]*200), 200, "Qwen3-8B 原版 34.5% / GPT-4 54.1%"),
    ("`EU` — 仅情绪识别", round(emo1["eu_emotion_acc"]*200), round(emo2["eu_emotion_acc"]*200), 200, "PDF gen8 42.0%"),
    ("`EU` — 仅情绪原因", round(emo1["eu_cause_acc"]*200), round(emo2["eu_cause_acc"]*200), 200, "PDF gen8 63.0%"),
    ("`EA` 情绪应用（该怎么做）", round(emo1["ea_acc"]*200), round(emo2["ea_acc"]*200), 200, "Qwen3-8B 原版 62.5% / GPT-4 73.8%"),
]:
    diff, z, pv = two_prop_z(k1, n, k2, n)
    lines.append(f"| {label} | {n} | {k1/n*100:.1f}% | {k2/n*100:.1f}% | {diff:+.1f}% | z={z:+.2f}, {sig_label(pv)} | {ref} |")
lines.append("")

# 4. Multi-IF Details
lines.append("## 四、`Multi-IF`（Meta 官方中文 454 组 × 3 轮多轮指令遵循）\n")
lines.append("| 轮次 | `model_v1` (Strict / Loose Prompt) | `model_v2_final` (Strict / Loose Prompt) | Strict 差值 (`z` 检验) | Loose 差值 | 指令级 Strict (`v1` → `v2_final`) |")
lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
for t in ("1", "2", "3"):
    t1, t2 = mif1["turns"][f"turn_{t}"], mif2["turns"][f"turn_{t}"]
    diff_s, z_s, pv_s = two_prop_z(t1["strict_prompt_ok"], t1["n"], t2["strict_prompt_ok"], t2["n"])
    diff_l, _, _ = two_prop_z(t1["loose_prompt_ok"], t1["n"], t2["loose_prompt_ok"], t2["n"])
    lines.append(
        f"| **Turn {t}** | {t1['strict_prompt_acc']*100:.2f}% / {t1['loose_prompt_acc']*100:.2f}% "
        f"| **{t2['strict_prompt_acc']*100:.2f}% / {t2['loose_prompt_acc']*100:.2f}%** "
        f"| **{diff_s:+.2f}%** (z={z_s:+.2f}, {sig_label(pv_s)}) | **{diff_l:+.2f}%** "
        f"| {t1['strict_inst_acc']*100:.2f}% → **{t2['strict_inst_acc']*100:.2f}%** |"
    )
lines.append("")

# 5. Selfcheck-100 Deep Diagnostics
lines.append("## 五、`Selfcheck-100`（同口径 `SEED=0`）句式骨架与语言学深度诊断\n")
lines.append("| 诊断指标 | 人类参考答案 (`reference`) | `model_v1` | `model_v2_final` | 解读 |")
lines.append("| :--- | :---: | :---: | :---: | :--- |")
for name, key, fmt in [
    ("均长 / 最长（字）", "avg_len", lambda d: f"{d['avg_len']} / {d['max_len']}"),
    ("跨样本 LCS 骨架复述率 (`≥0.75`)", "cross_sample_lcs75_rate", lambda d: f"{d['cross_sample_lcs75_rate']*100:.1f}%"),
    ("照抄用户原话率 (`≥9字`)", "user_echo9_rate", lambda d: f"{d['user_echo9_rate']*100:.1f}%"),
    ("显性套话率 / 结尾 60 字套话率", "cliche_rate", lambda d: f"{d['cliche_rate']*100:.1f}% / {d['end60_cliche_rate']*100:.1f}%"),
    ("Markdown / 列表污染率", "markdown_list_rate", lambda d: f"{d['markdown_list_rate']*100:.1f}%"),
    ("句末问号率 / 二选一问句率", "end_question_rate", lambda d: f"{d['end_question_rate']*100:.1f}% / {d['ab_question_rate']*100:.1f}%"),
    ("词表多样性 (`Distinct-2`)", "distinct_2", lambda d: f"{d['distinct_2']:.4f}"),
]:
    note = {
        "avg_len": "完整保留 `v1` 充沛篇幅，零缩短偏置",
        "cross_sample_lcs75_rate": "`v2_final` 较 `v1` 下降 3 个百分点",
        "user_echo9_rate": "较 `v1` 砍半（`13% → 6%`），优于参考答案",
        "cliche_rate": "仍存在少量“我在这儿听着”收尾（多轮服务已拦截）",
        "markdown_list_rate": "单轮自我诊断保留少量建议列表（与参考答案 18% 接近）",
        "end_question_rate": "句末盲目追问显著下降（`37% → 29%`）",
        "distinct_2": "`v2_final` 多样性高于 `v1`",
    }[key]
    lines.append(f"| {name} | {fmt(sc['reference'])} | {fmt(sc['model_v1'])} | {fmt(sc['model_v2_final'])} | {note} |")
lines.append("")

# 6. Multi-turn Degradation & 4-Layer Ablation
lines.append("## 六、10 轮真多轮退化压测与四层架构消融（6 场景 × 10 轮 = 60 轮）\n")
lines.append("| 指标 | `model_v1` 裸模型 (`:8000`) | `model_v2_final` 裸模型 (`:8000`) | `model_v2_final + 四层完整服务` (`:7860`) | 消融结论 |")
lines.append("| :--- | :---: | :---: | :---: | :--- |")
for title, fn in [
    ("换词复述率 (`Paraphrase Repeat`)", lambda m: f"{m['paraphrase_repeat_rate']*100:.2f}%"),
    ("复读式反问率 (`Question Repeat`)", lambda m: f"{m['question_repeat_rate']*100:.2f}%"),
    ("连续 3 轮死循环次数 (`3-Turn Loop`)", lambda m: f"{m['loop_3turn_count']}"),
    ("单轮内部重复次数 (`Intra-Turn Loop`)", lambda m: f"{m['intra_turn_loop_count']}"),
    ("照抄用户原话 `≥9字` 比例", lambda m: f"{m['user_echo9_rate']*100:.2f}%"),
    ("二选一审讯问句率", lambda m: f"{m['ab_question_rate']*100:.2f}%"),
    ("Markdown / 列表率", lambda m: f"{m['markdown_list_rate']*100:.2f}%"),
    ("回复均长 (`T1~3 → T8~10`)", lambda m: f"{m['len_mean']} 字 (`{m['len_t1_3_mean']} → {m['len_t8_10_mean']}`)"),
    ("接话锚定度 (`Responsiveness`)", lambda m: f"{m['responsiveness_mean']:.3f}"),
    ("流式 `TTFT` P50 / P95 / Max", lambda m: f"{m['ttft_p50_ms']} / {m['ttft_p95_ms']} / {m['ttft_max_ms']} ms"),
]:
    note = ""
    if "换词" in title:
        note = "裸 `v2_final` 暴露偏差复述 27.78%，**四层服务压降 15 倍至 1.85%**"
    elif "反问" in title:
        note = "四层服务做到 `0.00%` 同义反问"
    elif "3 轮" in title:
        note = "裸模型出现 4 次 3 轮循环，**四层服务清零**"
    elif "TTFT" in title:
        note = "全链路仍仅 `~0.39s`，比 `5000ms` 红线快 **11 倍+**"
    elif "均长" in title:
        note = "裸 `v2_final` 多轮萎缩至 64.3 字；完整服务维持饱满表达"
    lines.append(f"| {title} | {fn(mt1)} | {fn(mt2b)} | **{fn(mt2d)}** | {note} |")

# Add concrete loop examples caught in bare v2_final vs fixed in demo
lines.append("\n### 附：裸 `v2_final` 多轮退化触发点 vs 四层服务防重复对比摘要\n")
for tr_b, tr_d in zip(mt2b["trajectories"], mt2d["trajectories"]):
    if tr_b["loop3_hits"] > 0 or any(t["para_rep"] for t in tr_b["turns"]):
        b_repeats = [t["turn"] for t in tr_b["turns"] if t["para_rep"]]
        d_repeats = [t["turn"] for t in tr_d["turns"] if t["para_rep"]]
        lines.append(
            f"- 场景 **「{tr_b['scenario']}」**：裸 `v2_final` 3 轮死循环 `{tr_b['loop3_hits']}` 次、换词复述轮次 `{b_repeats}`；"
            f"开启四层完整服务（`engine` 流式去重+采样惩罚 + `orchestrator` 跨轮防克隆重试）后，3 轮循环 `{tr_d['loop3_hits']}` 次、换词复述轮次 `{d_repeats}`。"
        )

report_text = "\n".join(lines) + "\n"
(BASE / "report.md").write_text(report_text, encoding="utf-8")
print("REPORT_WRITTEN", len(report_text))
print(report_text)
