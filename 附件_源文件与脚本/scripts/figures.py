#!/usr/bin/env python3
"""交付物二（软件设计说明书）的全部插图。

用法：python3 scripts/figures.py figures
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

FONT_FILE = "/System/Library/Fonts/Hiragino Sans GB.ttc"
font_manager.fontManager.addfont(FONT_FILE)
plt.rcParams.update({
    "font.family": font_manager.FontProperties(fname=FONT_FILE).get_name(),
    "axes.unicode_minus": False, "figure.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
})

INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, BLUE_LIGHT, BLUE_PALE = "#2a78d6", "#cde2fb", "#eef5fd"
NAVY = "#1f3864"
ORANGE, ORANGE_PALE = "#eb6834", "#fdeee7"
AQUA, AQUA_PALE = "#1baf7a", "#e6f6f0"
GRAY_PALE = "#f3f3f1"
OUT = Path(".")


def canvas(w, h, xmax, ymax):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def box(ax, x, y, w, h, text, fc=BLUE_PALE, ec=INK_2, lw=1.0, fs=8, weight="normal", color=INK, r=0.8, ls="-", ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls))
    tx = x + w / 2 if ha == "center" else x + 1
    text = text.replace("«", "<<").replace("»", ">>")   # 字体缺书名号式尖括号，改用 UML 常见的 ASCII 写法
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, weight=weight, linespacing=1.3)


def arrow(ax, p, q, text="", style="-|>", ls="-", color=INK_2, fs=7, rad=0.0, off=(0, 0), lw=1.0, shrink=2, tc=None):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=shrink, shrinkB=shrink))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha="center", va="center",
                fontsize=fs, color=tc or INK_2, bbox=dict(fc="white", ec="none", pad=0.5), linespacing=1.25)


def actor(ax, x, y, name, s=1.0):
    ax.add_patch(Circle((x, y + 3.2 * s), 0.8 * s, fc="white", ec=INK_2, lw=1.0))
    ax.plot([x, x], [y + 2.4 * s, y + 0.9 * s], color=INK_2, lw=1.0)
    ax.plot([x - 1.2 * s, x + 1.2 * s], [y + 1.9 * s, y + 1.9 * s], color=INK_2, lw=1.0)
    ax.plot([x, x - 1.0 * s], [y + 0.9 * s, y - 0.3 * s], color=INK_2, lw=1.0)
    ax.plot([x, x + 1.0 * s], [y + 0.9 * s, y - 0.3 * s], color=INK_2, lw=1.0)
    ax.text(x, y - 1.0 * s, name, ha="center", va="top", fontsize=7.5, color=INK, linespacing=1.25)


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


KEY = dict(fc=NAVY, ec=NAVY, color="white", weight="bold")


# ------------------------------------------------------------ 图 3-1 总体体系结构
def architecture():
    fig, ax = canvas(10.5, 7.6, 150, 108)
    bands = [("L4 入口与界面层", 84, 98), ("L3 编排层", 64, 82), ("L2 领域核心层", 36, 62), ("L1 基础设施层", 12, 34)]
    for name, y0, y1 in bands:
        ax.add_patch(Rectangle((0, y0), 150, y1 - y0, fc=GRAY_PALE, ec="none"))
        ax.text(1.5, (y0 + y1) / 2, name.replace(" ", "\n"), ha="left", va="center", fontsize=8, weight="bold", color=NAVY)
    cols = [("S1 推理服务（提交镜像）", 17, 80), ("S2 训练、评测与发布工作台", 82, 124), ("S3 演示端", 126, 149)]
    for name, x0, x1 in cols:
        ax.add_patch(Rectangle((x0, 12), x1 - x0, 86, fc="none", ec=MUTED, lw=0.8, ls=(0, (3, 2))))
        ax.text((x0 + x1) / 2, 100.5, name, ha="center", fontsize=8.5, weight="bold", color=INK)
    # S1
    box(ax, 35, 86.5, 26, 9, "M01 启动编排\nstart.sh（唯一命令）", fc=BLUE_LIGHT)
    box(ax, 30, 67, 36, 12, "M12 批处理主控\n把下层过滤器串成管道；单条兜底；\n过半失败判运行失败", fc=BLUE_LIGHT)
    l2 = [("M04\n提示构造", True), ("M07\n解析修复链", True), ("M06\n标签整理", False), ("M08\n安全守卫", True), ("M09\n记忆检索", False)]
    for i, (t, key) in enumerate(l2):
        kw = KEY if key else dict(fc=BLUE_PALE)
        box(ax, 19 + i * 12.2, 44, 10.8, 10, t, fs=7.4, **kw)
    ax.text(48.5, 39, "管道顺序：M03→M04→M05→M07→M06→M08→M09→M10/M11", ha="center", fontsize=7, color=INK_2)
    for i, t in enumerate(["M02\n配置中心", "M03\n样本读取", "M05\n模型网关", "M10\n结果写出", "M11\n性能记录"]):
        kw = KEY if t.startswith("M05") else dict(fc=BLUE_PALE)
        box(ax, 19 + i * 12.2, 17, 10.8, 10, t, fs=7.4, **kw)
    ax.add_patch(Rectangle((18, 14), 61, 46, fc="none", ec=BLUE, lw=1.4))
    ax.text(78, 58.3, "共用核心 lingxi/core（三个子系统共用）", ha="right", fontsize=7, color=BLUE)
    # S2
    box(ax, 84, 86.5, 38, 9, "工作台命令行\n（训练、评测、打包、过门禁）", fc="white")
    box(ax, 84, 70.5, 18, 8.5, "M21 训练器", fc=AQUA_PALE)
    box(ax, 104, 70.5, 18, 8.5, "M24 发布门禁", fc=AQUA_PALE)
    box(ax, 84, 44, 18, 10, "M20 数据构造\n（调用 M04）", fc=AQUA_PALE, fs=7.4)
    box(ax, 104, 44, 18, 10, "M22 评测器", fc=AQUA_PALE, fs=7.4)
    box(ax, 84, 17, 18, 10, "M23 实验台账\n（数据中心）", fc=AQUA_PALE, fs=7.4)
    box(ax, 104, 17, 18, 10, "M25 镜像打包", fc=AQUA_PALE, fs=7.4)
    # S3
    box(ax, 128, 86.5, 19, 9, "M31 演示前端\n（视图）", fc=ORANGE_PALE, fs=7.4)
    box(ax, 128, 67, 19, 12, "M30 演示后端\n（控制器）\n会话只存内存", fc=ORANGE_PALE, fs=7.4)
    box(ax, 128, 44, 19, 10, "复用 S1 核心\n（规则 L5）", fc="white", fs=7.4, ls=(0, (3, 2)))
    box(ax, 128, 17, 19, 10, "复用 M05\n模型网关", fc="white", fs=7.4, ls=(0, (3, 2)))
    # vLLM 服务
    box(ax, 18, 0.5, 112, 8, "vLLM 模型服务（独立进程）：Qwen3-8B 合并权重 · 双卡张量并行 · 在线 FP8 · 32K 上下文",
        fc="#fff7e0", ec=ORANGE, fs=7.4)
    arrow(ax, (49.5, 17), (49.5, 8.5), "本机 HTTP（客户端/服务器）", off=(15, 0), ls=(0, (4, 2)), color=ORANGE, tc=ORANGE)
    arrow(ax, (137.5, 17), (130, 6), "", ls=(0, (4, 2)), color=ORANGE, rad=-0.2)
    arrow(ax, (48, 86.5), (48, 79))
    arrow(ax, (137.5, 86.5), (137.5, 79))
    arrow(ax, (128, 68), (66, 68), "process_one（同一管道）", off=(0, -2.2))
    save(fig, "fig_3_1_architecture.png")


# ------------------------------------------------------------ 图 3-2 推理管道
def pipeline():
    fig, ax = canvas(10.5, 4.6, 150, 62)
    row1 = [("测试样本\nTEST_FILE", None, "white"), ("M03 样本读取", "格式错误 → E0 退出\n（报行号）", BLUE_PALE),
            ("M04 提示构造", "超长 → 优先级截断\n（保住偏好语句）", NAVY), ("M05 模型网关", "失败 → 重试 1 次\n→ 空文本；失控 → 中止", NAVY),
            ("M07 解析修复链", "无法解析 → 恢复标签\n+ 兜底回复", NAVY)]
    row2 = [("M06 标签整理", "非法标签 → 该维置空", BLUE_PALE), ("M08 安全守卫", "守卫出错 → 按 L2 处理", NAVY),
            ("M09 记忆检索", "恒返回 []", BLUE_PALE), ("M10 写出 / M11 计时", "逐行落盘；前 100 条计时", BLUE_PALE),
            ("submission.jsonl\nperformance_report.json", None, "white")]
    w, h, gap = 23, 10, 6.5
    for r, (row, y) in enumerate([(row1, 44), (row2, 14)]):
        for i, (name, fail, fc) in enumerate(row):
            x = 2 + i * (w + gap)
            if fc == NAVY:
                box(ax, x, y, w, h, name, fs=8, **KEY)
            else:
                box(ax, x, y, w, h, name, fc=fc, fs=7.6, ec=INK_2 if fc != "white" else MUTED)
            if fail:
                ax.text(x + w / 2, y - 1.5, fail, ha="center", va="top", fontsize=6.6, color=ORANGE, linespacing=1.25)
            if i < len(row) - 1:
                arrow(ax, (x + w, y + h / 2), (x + w + gap, y + h / 2))
    xr = 2 + 4 * (w + gap) + w
    ax.plot([xr, 148, 148, 2 + w / 2], [49, 49, 29.5, 29.5], color=INK_2, lw=1.0)
    arrow(ax, (2 + w / 2, 29.5), (2 + w / 2, 24), "", shrink=0)
    ax.text(75, 33.5, "样本上下文 SampleContext 在过滤器之间传递；每个过滤器出错时只把自己负责的字段置为失败值，绝不把异常抛出管道",
            ha="center", fontsize=7, color=INK_2)
    ax.text(75, 2, "橙色文字为该过滤器的失败处理；深色为第 7 章详细设计的关键构件", ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_3_2_pipeline.png")


# ------------------------------------------------------------ 图 3-3 语境图
def context():
    fig, ax = canvas(9.5, 7.2, 130, 98)
    box(ax, 42, 36, 46, 26, "灵犀伴语\n推理服务 + 演示端\n（目标系统）", fc=BLUE_LIGHT, ec=BLUE, lw=1.6, fs=10, weight="bold", r=1.5)
    # 上级
    box(ax, 45, 82, 40, 10, "主办方自动评测系统\n运行唯一命令、读取结果计分", fc=GRAY_PALE, fs=8)
    ax.text(65, 95, "上级系统", ha="center", fontsize=8, color=MUTED)
    # 下级
    box(ax, 24, 4, 36, 10, "vLLM 模型服务\n生成与打分", fc=GRAY_PALE, fs=8)
    box(ax, 70, 4, 36, 10, "本地文件系统\n权重 · 配置 · 技术资料包", fc=GRAY_PALE, fs=8)
    ax.text(65, 0.5, "下级系统", ha="center", fontsize=8, color=MUTED)
    # 对等
    box(ax, 104, 43, 25, 12, "咪咕仝学\n算力平台", fc=GRAY_PALE, fs=8)
    ax.text(116.5, 58, "对等系统", ha="center", fontsize=8, color=MUTED)
    # 参与者
    actor(ax, 10, 66, "终端用户")
    actor(ax, 10, 42, "算法 / 发布\n工程师")
    actor(ax, 120, 20, "技术专家\n评审")
    ax.text(10, 80, "参与者", ha="center", fontsize=8, color=MUTED)
    # 接口小方块与连线
    def port(x, y, label, lx, ly):
        ax.add_patch(Rectangle((x - 1, y - 1), 2, 2, fc="white", ec=INK_2, lw=0.9))
        ax.text(lx, ly, label, fontsize=7, color=BLUE, ha="center")
    port(65, 62, "IF-E1～E4", 72, 64.5)
    arrow(ax, (65, 82), (65, 63))
    port(42, 40, "IF-E5", 38.5, 42.5)
    arrow(ax, (42, 40), (42, 14))
    port(80, 36, "IF-E7", 84, 33)
    arrow(ax, (80, 36), (88, 14))
    port(88, 49, "", 0, 0)
    arrow(ax, (88, 49), (104, 49), "镜像与 GPU", off=(0, 2))
    port(42, 56, "IF-E6", 37.5, 58.5)
    ax.plot([13, 41], [69, 56], color=INK_2, lw=0.9)
    ax.plot([13, 42], [45, 47], color=INK_2, lw=0.9)
    ax.text(27, 47.5, "工作台命令", fontsize=6.8, color=INK_2)
    ax.plot([118, 106], [21, 12], color=INK_2, lw=0.9, ls=(0, (3, 2)))
    ax.text(116, 12.5, "阅读资料包", fontsize=6.8, color=INK_2)
    save(fig, "fig_3_3_context.png")


# ------------------------------------------------------------ 图 3-4 构件结构
def components():
    fig, ax = canvas(10.5, 7.0, 150, 100)
    box(ax, 55, 89, 40, 8, "灵犀伴语系统", fc=BLUE_LIGHT, ec=BLUE, fs=9.5, weight="bold")
    subs = [("S1 推理服务", 4, 70), ("S2 工作台", 80, 112), ("S3 演示端", 116, 146)]
    for name, x0, x1 in subs:
        box(ax, x0 + 2, 74, x1 - x0 - 4, 7, name, fc=BLUE_PALE, fs=8.5, weight="bold")
        arrow(ax, (75, 89), ((x0 + x1) / 2, 81), style="-", ls=(0, (3, 2)))
    s1 = [("M01 启动编排", None), ("M02 配置中心", None), ("M03 样本读取", None), ("M04 提示构造", "C-01"),
          ("M05 模型网关", "C-02"), ("M06 标签整理", None), ("M07 解析修复链", "C-03"), ("M08 安全守卫", "C-04"),
          ("M09 记忆检索", None), ("M10 结果写出", None), ("M11 性能记录", None), ("M12 批处理主控", "C-05")]
    for i, (name, c) in enumerate(s1):
        col, rowi = divmod(i, 6)
        x, y = 6 + col * 32, 64 - rowi * 10
        if c:
            box(ax, x, y, 30, 8, f"{name} → {c}", fs=7.5, **KEY)
        else:
            box(ax, x, y, 30, 8, name, fc="white", fs=7.5)
    for i, name in enumerate(["M20 数据构造", "M21 训练器", "M22 评测器", "M23 实验台账", "M24 发布门禁", "M25 镜像打包"]):
        box(ax, 83, 64 - i * 10, 26, 8, name, fc="white", fs=7.5)
    for i, name in enumerate(["M30 演示后端", "M31 演示前端"]):
        box(ax, 119, 64 - i * 10, 24, 8, name, fc="white", fs=7.5)
    # 第四层细化示例
    ax.text(131, 40, "细化示例（第 7 章）", ha="center", fontsize=7.5, color=NAVY, weight="bold")
    refine = ["C-02：VllmGateway、LoopGuard", "C-03：8 个修复处理者", "C-04：RiskDetector、", "  ReplyAuditor、SafetyPolicy",
              "C-01：PromptTemplate、", "  PreferenceDetector、", "  ContextBudgeter"]
    for i, t in enumerate(refine):
        ax.text(117, 36 - i * 4.2, t, fontsize=6.9, color=INK_2)
    ax.text(75, 2, "深色为做构件级详细设计的 5 个关键构件；每个第三层构件职责单一，可交由一名成员完成", ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_3_4_components.png")


# ------------------------------------------------------------ 图 3-5 部署图
def node(ax, x, y, w, h, title):
    d = 3
    ax.add_patch(Polygon([(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d), (x + w, y + h)], fc="#e4ecf7", ec=INK_2, lw=1))
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d), (x + w, y + h)], fc="#d5e1f1", ec=INK_2, lw=1))
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=INK_2, lw=1.1))
    ax.text(x + 1.2, y + h - 1.2, title.replace("«", "<<").replace("»", ">>"), fontsize=7.8, weight="bold", color=NAVY,
            va="top", linespacing=1.25)


def deployment():
    fig, ax = canvas(10.5, 6.4, 156, 92)
    node(ax, 2, 36, 44, 48, "«device» 训练节点\nA800-80GB（训练用 2～3 卡）")
    for i, t in enumerate(["M20 数据构造", "M21 训练器（BF16 LoRA）", "M22 评测器（vLLM 0.9.2 / 0.19.0）", "M23 实验记录 runs/ evals/"]):
        box(ax, 5, 70 - i * 6.5, 38, 5, t, fc=AQUA_PALE, fs=7.0, ha="left")
    box(ax, 5, 39, 38, 7, "«artifact»\n合并权重 + v1_model.sha256", fc="white", fs=7.0)
    node(ax, 58, 22, 56, 62, "«device» 评测节点 · 咪咕仝学平台\n2×RTX 4090 24GB · Ubuntu 22.04 · CUDA 12.8")
    box(ax, 61, 64, 50, 6, "«execution env» conda_env（Python 3.12）", fc=GRAY_PALE, fs=7.2, ha="left")
    for i, t in enumerate(["start.sh（M01）", "run_inference.py（M02～M12）"]):
        box(ax, 63, 57 - i * 6, 46, 5, t, fc=BLUE_PALE, fs=7.2, ha="left")
    box(ax, 61, 33, 50, 11, "«process» vLLM serve\n张量并行 2 · 在线 FP8 · 32K · 前缀缓存\n双卡起不来 → 单卡 16K 重启", fc="#fff7e0", ec=ORANGE, fs=7.2)
    box(ax, 61, 24, 24, 7.5, "«artifact»\nmodel/ 16.4GB", fc="white", fs=6.8)
    box(ax, 87, 24, 24, 7.5, "«artifact»\n技术资料包", fc="white", fs=6.8)
    node(ax, 124, 46, 26, 30, "«device» 演示节点")
    box(ax, 126, 58, 22, 7, "M30/M31\nFastAPI + 网页", fc=ORANGE_PALE, fs=7)
    box(ax, 126, 49, 22, 7, "同一推理核心\n+ vLLM 服务", fc="white", fs=7)
    actor(ax, 137, 18, "浏览器\n（局域网）")
    arrow(ax, (137, 24), (137, 46), "HTTP", off=(3, 0))
    box(ax, 36, 2, 100, 9, "主办方评测系统：bash /root/participant/start.sh TEST_FILE RESULT_DIR（断网运行）", fc=GRAY_PALE, fs=7.2)
    arrow(ax, (86, 11), (86, 22), "", )
    arrow(ax, (46, 45), (58, 45), "镜像打包\n（按哈希核对）", off=(0, 6))
    arrow(ax, (85, 33), (85, 31.2), "", style="-")
    save(fig, "fig_3_5_deployment.png")


# ------------------------------------------------------------ 图 4-1 模块依赖
def dependency():
    fig, ax = canvas(10.8, 6.2, 150, 88)
    ax.set_xlim(-9, 150)
    rows = {"L4": 76, "L3": 56, "L2": 34, "L1": 10}
    for k, y in rows.items():
        ax.add_patch(Rectangle((-9, y - 2), 159, 12, fc=GRAY_PALE, ec="none"))
        ax.text(-7.5, y + 4, k, fontsize=8.5, weight="bold", color=NAVY, va="center")
    # M12 正下方 L2 层留出“走廊”（x≈33～59），它到 L1 的连线不穿过其他模块
    pos = {
        "M01": (46, 76), "M31": (140, 76),
        "M12": (46, 56), "M21": (104, 56), "M24": (122, 56), "M30": (140, 56),
        "M04": (11, 34), "M07": (26, 34), "M06": (68, 34), "M08": (83, 34), "M09": (98, 34), "M22": (124, 34), "M20": (140, 34),
        "M02": (9, 10), "M03": (26, 10), "M05": (41, 10), "M10": (56, 10), "M11": (71, 10), "M23": (108, 10), "M25": (130, 10),
    }
    names = {"M01": "启动编排", "M31": "演示前端", "M12": "批处理主控", "M30": "演示后端", "M21": "训练器", "M24": "发布门禁",
             "M04": "提示构造", "M07": "解析修复", "M06": "标签整理", "M08": "安全守卫", "M09": "记忆检索", "M20": "数据构造",
             "M22": "评测器", "M02": "配置中心", "M03": "样本读取", "M05": "模型网关", "M10": "结果写出", "M11": "性能记录",
             "M23": "实验台账", "M25": "镜像打包"}
    edges = [("M01", "M12"), ("M31", "M30"), ("M30", "M12"), ("M12", "M04"), ("M12", "M07"), ("M12", "M06"), ("M12", "M08"),
             ("M12", "M09"), ("M12", "M03"), ("M12", "M05"), ("M12", "M10"), ("M12", "M11"), ("M21", "M20"), ("M21", "M23"),
             ("M20", "M04"), ("M24", "M22"), ("M24", "M23"), ("M22", "M23"), ("M24", "M01"), ("M25", "M23")]
    for a, b in edges:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        if (a, b) == ("M24", "M23"):             # 从框左下角出发，贴着 M22 左侧下行
            arrow(ax, (x1 - 3, y1), (x2 + 3, y2 + 8), lw=0.8)
        elif y1 == y2 and abs(x2 - x1) > 30:      # 同层远距离：从框顶拱起，避免穿过中间的框
            arrow(ax, (x1, y1 + 8), (x2, y2 + 8), lw=0.8, rad=(0.12 if abs(x2 - x1) > 90 else 0.25) * (1 if x2 < x1 else -1))
        elif y1 == y2:
            arrow(ax, (x1 + (7 if x2 > x1 else -7), y1 + 4), (x2 + (-7 if x2 > x1 else 7), y2 + 4), lw=0.8)
        elif y1 > y2:
            arrow(ax, (x1, y1), (x2, y2 + 8), lw=0.8)
        else:
            arrow(ax, (x1, y1 + 8), (x2, y2), lw=0.8, rad=0.3, color=ORANGE)
    for m, (x, y) in pos.items():          # 后画模块框，压在连线上方
        fc = AQUA_PALE if m in ("M20", "M21", "M22", "M23", "M24", "M25") else (ORANGE_PALE if m in ("M30", "M31") else BLUE_PALE)
        box(ax, x - 7, y, 14, 8, f"{m}\n{names[m]}", fc=fc, fs=6.8)
    ax.text(75, 0.5, "箭头表示“依赖于”。M02 配置中心被所有模块读取，为简洁未画出；M24→M01 表示门禁调用唯一命令做平台冒烟（RG-01）",
            ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_4_1_dependency.png")


# ------------------------------------------------------------ 图 6-1 ADR 关系
def adr_graph():
    fig, ax = canvas(9.6, 4.8, 140, 70)
    pos = {"01": (38, 58), "02": (100, 58),
           "03": (15, 36), "11": (38, 36), "12": (60, 36), "04": (88, 36), "07": (122, 36),
           "10": (10, 12), "13": (32, 12), "08": (55, 12), "09": (78, 12), "05": (102, 12), "06": (126, 12)}
    titles = {"01": "总体风格", "02": "基座与微调", "03": "推理部署", "04": "单模型·标签先行", "05": "字段加权",
              "06": "顺序不变性", "07": "数据切分", "08": "解析修复链", "09": "解码与守卫", "10": "上下文与截断",
              "11": "安全守卫", "12": "记忆空对象", "13": "演示端"}
    edges = [("01", "03"), ("01", "08"), ("01", "11"), ("01", "12"), ("01", "13"), ("02", "03"), ("02", "04"), ("02", "07"),
             ("03", "09"), ("03", "10"), ("04", "05"), ("04", "06"), ("04", "08"), ("04", "09"), ("11", "13")]
    for a, b in edges:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        arrow(ax, (x1, y1 - 3), (x2, y2 + 4), lw=0.8)
    for k, (x, y) in pos.items():
        measured = k in ("02", "03", "04", "05", "06", "07", "08", "09")
        box(ax, x - 9.5, y - 3.5, 19, 8, f"ADR-{k}\n{titles[k]}", fc=AQUA_PALE if measured else BLUE_PALE, fs=7.0)
    ax.text(70, 1, "绿色：由第二轮实验数据驱动做出（v1 已实施）；蓝色：本阶段设计中提出", ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_6_1_adr_graph.png")


# ------------------------------------------------------------ 图 6-2 部署配置实测延迟
def latency():
    data = [("双卡 + FP8（采用）", 1.25), ("双卡 + BF16", 1.76), ("单卡 + FP8", 2.10), ("单卡 + BF16", 2.99)]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ys = list(range(len(data)))[::-1]
    for y, (name, v) in zip(ys, data):
        ax.barh(y, v, height=0.56, color=BLUE if "采用" in name else "#b9b8b2", edgecolor="white", linewidth=2)
        ax.text(v + 0.05, y, f"{v:.2f} s", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([d[0] for d in data], fontsize=8.5, color=INK)
    ax.axvline(3.0, color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.text(3.03, 3.35, "交付物一目标 3 s", fontsize=7.5, color=INK_2, va="center")
    ax.set_xlim(0, 3.6)
    ax.set_xlabel("前 100 条平均端到端延迟（秒），比赛平台 2×RTX 4090，官方命令，自检 100 条", fontsize=8, color=INK_2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=INK_2, labelsize=8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "fig_6_2_latency.png")


# ------------------------------------------------------------ 图 7-1 提示构造活动图
def context_activity():
    fig, ax = canvas(8.6, 8.2, 110, 104)
    cx = 40

    def act(y, t, w=46, fc=BLUE_PALE):
        box(ax, cx - w / 2, y, w, 7, t, fc=fc, fs=7.6, r=3)

    ax.add_patch(Circle((cx, 99), 1.6, fc=INK))
    act(88, "按固定顺序渲染系统提示（情绪、画像枚举）")
    act(78, "拼接“样本 ID + 逐轮 role: content”")
    ax.add_patch(Polygon([(cx, 72), (cx + 9, 67), (cx, 62), (cx - 9, 67)], fc="white", ec=INK_2))
    ax.text(cx, 67, "≤ 预算？", ha="center", va="center", fontsize=7.5)
    act(51, "必留：最新一轮用户消息", fc=ORANGE_PALE)
    act(41, "加入：含偏好表述的用户轮及其后的助手轮", fc=ORANGE_PALE)
    act(31, "加入：第 1 轮用户消息", fc=ORANGE_PALE)
    act(21, "由近及远加入其余完整轮次，直到预算用完", fc=ORANGE_PALE)
    act(11, "删去的连续轮次以“（中间省略 k 轮）”代替")
    box(ax, 70, 63.5, 34, 7, "返回 PromptBundle\n（truncated = False）", fc="white", fs=7.5, r=3)
    box(ax, cx - 23, 1, 46, 7, "返回 PromptBundle（truncated = True）", fc="white", fs=7.5, r=3)
    for y1, y2 in [(97.4, 95), (88, 85), (78, 72), (62, 58), (51, 48), (41, 38), (31, 28), (21, 18), (11, 8)]:
        arrow(ax, (cx, y1), (cx, y2))
    arrow(ax, (cx + 9, 67), (70, 67), "是", off=(0, 1.8))
    ax.text(cx + 2, 60, "否", fontsize=7.5)
    ax.text(88, 40, "优先级理由\n① 最新一轮决定情绪（FR-21）\n② 偏好须持续遵守（FR-12）\n③ 第一轮交代处境（FR-15）\n④ 其余越近越相关",
            fontsize=7.2, color=INK_2, linespacing=1.5, ha="center", va="center",
            bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.6"))
    save(fig, "fig_7_1_context_activity.png")


# ------------------------------------------------------------ 图 7-2 顺序图
def sequence():
    fig, ax = canvas(10.5, 7.4, 152, 106)
    lanes = [("M12\n批处理主控", 8), ("M04\n提示构造", 27), ("M05\nVllmGateway", 47), ("LoopGuard", 66),
             ("vLLM 服务", 86), ("M07\n解析修复链", 105), ("M06 / M08\n整理与安全", 124), ("M10 / M11", 143)]
    for name, x in lanes:
        box(ax, x - 8, 96, 16, 8, name, fc=BLUE_PALE, fs=6.9)
        ax.plot([x, x], [6, 96], color=MUTED, lw=0.8, ls=(0, (3, 2)))
    X = dict(lanes)
    X = {k.split("\n")[0]: v for k, v in X.items()}

    def msg(y, a, b, t, dashed=False, color=INK_2):
        arrow(ax, (a, y), (b, y), t, ls=(0, (4, 2)) if dashed else "-", off=(0, 1.8), fs=6.6, color=color)

    msg(90, 8, 27, "1 build(sample)")
    msg(85, 27, 8, "PromptBundle", dashed=True)
    msg(80, 8, 47, "2 generate(messages, params)")
    msg(75, 47, 86, "2.1 POST /v1/chat/completions（stream，stop，768）")
    ax.add_patch(Rectangle((41, 46), 52, 25, fc="none", ec=INK_2, lw=0.8))
    ax.text(42, 69.5, "loop  每收到 8 个增量", fontsize=6.6, color=INK_2)
    msg(65, 86, 47, "2.2 增量片段", dashed=True)
    msg(59, 47, 66, "2.3 looping(text)")
    msg(54, 66, 47, "False / True", dashed=True)
    ax.text(42, 49, "[True] 关闭连接 → vLLM 中止请求；[出现停止串] 生成结束", fontsize=6.4, color=ORANGE)
    msg(41, 47, 8, "Generation（文本、结束原因、耗时）", dashed=True)
    msg(34, 8, 105, "3 RepairChain.run(ctx)")
    msg(29, 105, 8, "ctx（prediction 合法）", dashed=True)
    msg(22, 8, 124, "4 decide(ctx) → 5 review(ctx)")
    msg(17, 124, 8, "ctx（标签合法、已过安全检查）", dashed=True)
    msg(10, 8, 143, "6 append(prediction)；record(id, ms)")
    save(fig, "fig_7_2_sequence.png")


# ------------------------------------------------------------ 图 7-3 修复链类图
def class_box(ax, x, y, w, name, attrs=(), ops=(), stereo=None, fc="white"):
    lh = 2.6
    head = 3.6 + (2.0 if stereo else 0)
    body = (len(attrs) * lh + 0.8) if attrs else 0
    opsh = (len(ops) * lh + 0.8) if ops else 0
    total = head + body + opsh
    ax.add_patch(Rectangle((x, y - total), w, total, fc=fc, ec=INK_2, lw=1.0))
    ax.add_patch(Rectangle((x, y - head), w, head, fc=BLUE_LIGHT, ec=INK_2, lw=1.0))
    if stereo:
        ax.text(x + w / 2, y - 1.4, stereo, ha="center", va="center", fontsize=6.6, color=INK_2)
    ax.text(x + w / 2, y - head + 1.8, name, ha="center", va="center", fontsize=7.8, weight="bold")
    for i, a in enumerate(attrs):
        ax.text(x + 0.8, y - head - 1.6 - i * lh, a, fontsize=6.8, va="center")
    if ops:
        yy = y - head - body
        ax.plot([x, x + w], [yy, yy], color=INK_2, lw=1.0)
        for i, o in enumerate(ops):
            ax.text(x + 0.8, yy - 1.6 - i * lh, o, fontsize=6.8, va="center")
    return y - total


def repair_chain():
    fig, ax = canvas(10.5, 6.4, 150, 92)
    class_box(ax, 2, 88, 40, "RepairChain", ["- handlers: list[RepairHandler]"], ["+ run(ctx): SampleContext"])
    class_box(ax, 55, 88, 40, "RepairHandler", [], ["+ handle(ctx): SampleContext"], stereo="<<interface>>")
    class_box(ax, 108, 88, 40, "SampleContext", ["generation: Generation", "draft: dict", "prediction: Prediction",
                                                 "flags: set[str]"], [])
    arrow(ax, (42, 82), (55, 82), "1   handlers   1..*", off=(0, 2), style="-|>")
    arrow(ax, (95, 82), (108, 82), "使用", ls=(0, (4, 2)), off=(0, 2))
    names = ["StripThink", "ExtractJson", "RequireTopLevel", "RecoverLabels", "RecoverResponse", "TrimRepetition",
             "SchemaNormalize", "EnsureNonEmpty"]
    xs = []
    for i, n in enumerate(names):
        x = 1.5 + i * 18.5
        xs.append(x + 8.5)
        ax.add_patch(Rectangle((x, 30), 17, 14, fc="white", ec=INK_2, lw=1.0))
        ax.add_patch(Rectangle((x, 38), 17, 6, fc=BLUE_LIGHT, ec=INK_2, lw=1.0))
        ax.text(x + 8.5, 41, f"{i + 1}. {n}", ha="center", va="center", fontsize=6.0, weight="bold")
        ax.text(x + 0.6, 34, "+ handle(ctx)", fontsize=6.0, va="center")
        ax.plot([x + 8.5, x + 8.5], [44, 54], color=INK_2, lw=0.8, ls=(0, (4, 2)))
    ax.plot([xs[0], xs[-1]], [54, 54], color=INK_2, lw=0.8, ls=(0, (4, 2)))
    ax.add_patch(FancyArrowPatch((75, 54), (75, 77.5), arrowstyle="-|>", mutation_scale=14, color=INK_2, lw=0.8,
                                 ls=(0, (4, 2)), fc="white", shrinkA=0, shrinkB=0))
    ax.text(75, 1.5, "虚线空心箭头：实现接口；数字为链中的固定顺序。链的组装由配置完成，新增修复规则只需新增一个处理者类（开闭原则）",
            ha="center", fontsize=7, color=MUTED)
    save(fig, "fig_7_3_repair_chain.png")


# ------------------------------------------------------------ 图 8-1 线框图
def wireframe():
    fig, ax = canvas(10.5, 6.0, 150, 86)
    # 电脑
    ax.add_patch(FancyBboxPatch((2, 4), 98, 78, boxstyle="round,pad=0,rounding_size=1.5", fc="white", ec=INK_2, lw=1.2))
    box(ax, 4, 72, 94, 7, "提示：我是 AI 陪伴助手，不能替代专业心理咨询；对话只在本页面内，关闭即清除", fc=ORANGE_PALE, ec=ORANGE, fs=7.2)
    ax.add_patch(Rectangle((4, 16), 62, 54, fc=GRAY_PALE, ec="none"))
    box(ax, 40, 60, 24, 7, "最近面试总被否定……", fc=BLUE_LIGHT, fs=7)
    ax.add_patch(Circle((9, 52), 3, fc=ORANGE_PALE, ec=ORANGE))
    ax.text(9, 52, "焦", ha="center", va="center", fontsize=7.5, color=ORANGE)
    ax.text(9, 47.6, "表情头像", ha="center", va="center", fontsize=5.5, color=MUTED)
    box(ax, 13, 44, 40, 12, "被一再否定真的会让人很怕。\n今晚可以先做两件小事：……", fc="white", fs=7)
    box(ax, 40, 34, 24, 7, "回复简短点就好", fc=BLUE_LIGHT, fs=7)
    box(ax, 13, 25, 34, 7, "好，记住了。", fc="white", fs=7)
    box(ax, 68, 16, 30, 54, "", fc="white", ec=MUTED)
    ax.text(83, 66, "它目前从对话中注意到的", ha="center", fontsize=7.2, weight="bold")
    ax.text(70, 59, "此刻情绪：焦虑", fontsize=7.2)
    ax.text(70, 52, "性格：敏感", fontsize=7.2)
    ax.text(70, 46, "兴趣：职业发展", fontsize=7.2)
    ax.text(70, 40, "表达风格：简短、直接", fontsize=7.2)
    ax.text(70, 32, "（标签不足时显示\n“还没有足够的信息”）", fontsize=6.6, color=MUTED, linespacing=1.3)
    box(ax, 4, 6, 70, 7, "输入你想说的话……", fc="white", fs=7, ha="left", ec=MUTED)
    box(ax, 76, 6, 10, 7, "发送", fc=BLUE, color="white", fs=7.2, ec=BLUE)
    box(ax, 88, 6, 10, 7, "新对话", fc="white", fs=7.2)
    # 手机
    ax.add_patch(FancyBboxPatch((112, 4), 34, 78, boxstyle="round,pad=0,rounding_size=3", fc="white", ec=INK_2, lw=1.2))
    box(ax, 114, 72, 30, 7, "提示：AI 陪伴助手，非心理咨询", fc=ORANGE_PALE, ec=ORANGE, fs=6.0)
    box(ax, 114, 64, 30, 6, "情绪：焦虑 ｜ 画像（点开）", fc="white", fs=6.4, ec=MUTED)
    box(ax, 126, 55, 17, 6, "回复简短点", fc=BLUE_LIGHT, fs=6.4)
    box(ax, 115, 46, 20, 6, "好，记住了。", fc=GRAY_PALE, fs=6.4)
    box(ax, 114, 6, 22, 7, "输入……", fc="white", fs=6.4, ec=MUTED, ha="left")
    box(ax, 137, 6, 7, 7, "发送", fc=BLUE, color="white", fs=6.2, ec=BLUE)
    ax.text(51, 84, "电脑（≥ 1024 px）", ha="center", fontsize=7.5, color=MUTED)
    ax.text(129, 84, "手机（360 px）", ha="center", fontsize=7.5, color=MUTED)
    save(fig, "fig_8_1_wireframe.png")


if __name__ == "__main__":
    OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (architecture, pipeline, context, components, deployment, dependency, adr_graph, latency,
              context_activity, sequence, repair_chain, wireframe):
        f()
        print("ok", f.__name__)
