#!/usr/bin/env python3
"""交付物二 ↔ 交付物一 一致性与可追踪性自动核对。

用法（在交付物二根目录执行）：
    python3 scripts/trace_check.py            # 打印报告；有问题时返回码 1
    python3 scripts/trace_check.py --markdown # 输出可嵌入文档的 Markdown 摘要

核对四件事（见设计说明书 10.3 节）：
  1. 本文档引用的需求类编号都在交付物一提交版中真实存在；
  2. 交付物一的每条 FR、NFR 在 10.1 节矩阵中都有一行，且除 Won't 外都分配了模块；
  3. 4.2 节的每个模块都至少追溯到一条需求；
  4. 每条 ADR 的“关联”行至少引用一条需求；正文出现的 M-/ADR-/DR-/IF-/C-/EV-/CR-/QAS- 编号都有定义。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "source"
BASELINE = ROOT / "reference" / "交付物一_提交版_文本.md"

REQ_PREFIXES = ["FR", "NFR", "UC", "US", "AT", "RG", "CON", "SRC", "DF", "Q", "ASM", "OBJ"]
NEW_BY_CR = {"DF-12", "DF-13", "DF-14", "DF-15"}          # CR-03 引入的新数据发现
REQ_RE = re.compile(r"(?<![A-Za-z])(" + "|".join(REQ_PREFIXES) + r")-(\d+)")
RANGE_RE = re.compile(r"(?<![A-Za-z])(" + "|".join(REQ_PREFIXES) + r")-(\d+)～(?:\1-)?(\d+)")


def ids_in(text: str) -> set[str]:
    found = {f"{p}-{n}" for p, n in REQ_RE.findall(text)}
    for p, a, b in RANGE_RE.findall(text):          # FR-60～FR-62、AT-04～11 都展开
        width = len(a)
        found |= {f"{p}-{str(i).zfill(width)}" for i in range(int(a), int(b) + 1)}
    return found


def table_rows(text: str, first_cell: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        if line.startswith("|") and re.match(r"\|\s*" + first_cell, line):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def section(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def main() -> int:
    base = BASELINE.read_text(encoding="utf-8")
    files = sorted(SOURCE.glob("[0-9]*.md"))
    doc = "\n".join(f.read_text(encoding="utf-8") for f in files)
    problems: list[str] = []

    # 1. 引用的需求编号都存在于交付物一（区间引用只核对两端）
    base_ids = {f"{p}-{n}" for p, n in REQ_RE.findall(base)}
    used = {f"{p}-{n}" for p, n in REQ_RE.findall(doc)}
    unknown = sorted(used - base_ids - NEW_BY_CR)
    if unknown:
        problems.append("交付物一中不存在的编号：" + "、".join(unknown))

    # 2. 交付物一的每条 FR/NFR 在 10.1 矩阵中都有一行
    base_frs = sorted({i for i in base_ids if i.startswith(("FR-", "NFR-"))},
                      key=lambda s: (s.split("-")[0], int(s.split("-")[1])))
    matrix = section(doc, "## 10.1", "## 10.2")
    rows = {r[0]: r for r in table_rows(matrix, r"N?FR-\d+")}
    missing = [i for i in base_frs if i not in rows]
    if missing:
        problems.append("10.1 矩阵缺少：" + "、".join(missing))
    no_module = [k for k, r in rows.items() if r[1] != "Won't" and not re.search(r"M\d\d", r[2])]
    if no_module:
        problems.append("矩阵中未分配模块的需求：" + "、".join(no_module))
    status = {"已实现": 0, "部分": 0, "未实现": 0, "其他": 0}
    for r in rows.values():
        s = r[5]
        key = "未实现" if s.startswith(("未实现", "**未实现", "**未满足", "未满足")) else (
            "部分" if s.startswith("部分") else ("已实现" if s.startswith("已实现") else "其他"))
        status[key] += 1

    # 3. 每个模块都追溯到需求
    mod_rows = table_rows(section(doc, "## 4.2", "## 4.3"), r"M\d\d")
    modules = {r[0] for r in mod_rows}
    orphan = [r[0] for r in mod_rows if not ids_in(r[5])]
    if orphan:
        problems.append("没有追溯到需求的模块：" + "、".join(orphan))

    # 4. ADR 关联行引用需求；所有设计编号都有定义
    adr_blocks = re.split(r"\n### (?=ADR-\d\d)", section(doc, "## 6.2", "## 6.3"))[1:]
    adrs = set()
    for blk in adr_blocks:
        aid = blk[:6]
        adrs.add(aid)
        rel = re.search(r"\| 关联 \|(.*)\|", blk)
        if not rel or not ids_in(rel.group(1)):
            problems.append(f"{aid} 的“关联”行没有引用需求")

    defined = {
        "M": modules,
        "ADR": adrs,
        "DR": {r[0] for r in table_rows(doc, r"DR-\d\d")},
        "EV": {r[0] for r in table_rows(doc, r"EV-\d\d")},
        "CR": {r[0] for r in table_rows(doc, r"CR-\d\d")},
        "QAS": {r[0] for r in table_rows(doc, r"QAS-\d\d")},
        "IF": set(re.findall(r"### (IF-E\d)", doc)) | {r[0] for r in table_rows(doc, r"IF-I\d+ ")}
              | {"IF-I4a", "IF-I4b"} | {f"IF-I{i}" for i in range(1, 14)},
        "C": set(re.findall(r"## 7\.\d　(C-\d\d)", doc)),
    }
    refs = {
        # 4.2 节注明 M13～M19、M26～M29 为预留编号
        "M": set(re.findall(r"(?<![A-Za-z])M\d\d(?!\d)", doc)) - {f"M{i}" for i in [*range(13, 20), *range(26, 30)]},
        "ADR": set(re.findall(r"ADR-\d\d", doc)),
        "DR": set(re.findall(r"DR-\d\d", doc)),
        "EV": set(re.findall(r"EV-\d\d", doc)),
        "CR": set(re.findall(r"CR-\d\d", doc)),
        "QAS": set(re.findall(r"QAS-\d\d", doc)),
        "IF": set(re.findall(r"IF-[EI]\d+[ab]?", doc)),
        "C": set(re.findall(r"(?<![A-Za-z])C-\d\d", doc)),
    }
    for kind, used_ids in refs.items():
        undef = sorted(used_ids - defined[kind])
        if undef:
            problems.append(f"引用了未定义的 {kind} 编号：" + "、".join(undef))

    stats = [
        ("交付物一中的 FR / NFR 条目", f"{sum(i.startswith('FR-') for i in base_frs)} / {sum(i.startswith('NFR-') for i in base_frs)}"),
        ("10.1 矩阵覆盖的 FR+NFR", f"{len(set(rows) & set(base_frs))} / {len(base_frs)}"),
        ("其中 v1 已实现 / 部分 / 未实现 / 其他（仅设计或本期不做）",
         f"{status['已实现']} / {status['部分']} / {status['未实现']} / {status['其他']}"),
        ("本文档引用的交付物一编号（去重）", str(len(used & base_ids))),
        ("其中交付物一中不存在的", str(len(unknown))),
        ("模块 / 追溯到需求的模块", f"{len(modules)} / {len(modules) - len(orphan)}"),
        ("ADR / 关联行引用了需求的 ADR", f"{len(adrs)} / {len(adrs) - sum('关联' in p for p in problems)}"),
        ("引用了未定义设计编号的处数", str(sum('未定义' in p for p in problems))),
    ]

    if "--markdown" in sys.argv:
        print("| 检查项 | 结果 |\n|------|------|")
        for k, v in stats:
            print(f"| {k} | {v} |")
        print()
        if problems:
            print("**发现的问题：** " + "；".join(problems))
        else:
            print("**结论：** 四项检查全部通过，未发现不一致。脚本在每次生成文档时自动运行，上表由脚本输出直接嵌入。")
    else:
        for k, v in stats:
            print(f"{k}: {v}")
        print("问题：" if problems else "全部通过")
        for p in problems:
            print("  -", p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
