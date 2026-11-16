#!/usr/bin/env python3
"""把 Claude Code 会话记录（.jsonl）导出为可阅读的 HTML（再由浏览器打印为 PDF），并做脱敏。

用法：
    python3 scripts/export_transcript.py SESSION.jsonl OUT.html "标题"

保留：用户消息全文、助手的文字回复全文、助手调用工具的名称与参数摘要（前 300 字）。
省略：工具返回的原始输出（体量大，且可能含数据集原文），只注明“（工具输出已省略，N 字）”；
      技能说明等系统注入文本。
脱敏：服务器地址与端口、口令、IP、邮箱、令牌一律替换为【已脱敏】。
"""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

REDACT = [
    (re.compile(r"ssh\s+-p\s*\d+\s+\S+@\S+(\s+\S+)?"), "ssh【服务器地址与口令已脱敏】"),
    (re.compile(r"\b[\w.-]+@[\w-]+(\.[\w-]+)+\b"), "【邮箱或账号地址已脱敏】"),
    (re.compile(r"\b[\w-]+(\.[\w-]+)*\.scnet\.cn(:\d+)?\b"), "【服务器地址已脱敏】"),
    (re.compile(r"\b\d{1,3}(\.\d{1,3}){3}\b"), "【IP 已脱敏】"),
    (re.compile(r"VIPVJXZ9NKMEUQW|If7\+\*MAhkm"), "【口令已脱敏】"),
    (re.compile(r"sk-[A-Za-z0-9_-]{10,}"), "【令牌已脱敏】"),
    (re.compile(r"wxid_[A-Za-z0-9_]+"), "【微信账号目录已脱敏】"),
    (re.compile(r"/public/home/[\w.-]+"), "【训练机目录】"),
    (re.compile(r"(-p|--port)\s*(33022|58604)\b"), r"\1 【端口已脱敏】"),
]
SKIP_PREFIX = ("Base directory for this skill", "<command-", "<local-command", "<system-reminder", "<task-notification",
               "Caveat:", "[Request interrupted")


def clean(text: str) -> str:
    for pat, rep in REDACT:
        text = pat.sub(rep, text)
    return text


def main() -> None:
    src, out, title = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    blocks: list[str] = []
    first_ts = last_ts = ""
    if src.suffix == ".txt":          # Claude Code /export 导出的纯文本：整体脱敏后原样排版
        blocks.append(f'<div class="ai"><pre>{html.escape(clean(src.read_text(encoding="utf-8")))}</pre></div>')
    for line in (src.open(encoding="utf-8") if src.suffix != ".txt" else []):
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("type") not in ("user", "assistant"):
            continue
        ts = d.get("timestamp", "")[:16].replace("T", " ")
        first_ts = first_ts or ts
        last_ts = ts or last_ts
        content = (d.get("message") or {}).get("content")
        items = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
        for it in items:
            if not isinstance(it, dict):
                continue
            kind = it.get("type")
            if kind == "text":
                t = it.get("text", "").strip()
                if not t:
                    continue
                if d["type"] == "user" and t.startswith(SKIP_PREFIX):
                    if t.startswith("[Request interrupted"):
                        blocks.append(f'<div class="sys">{ts}　（用户中止了上一步工具调用）</div>')
                    continue
                who = "用户" if d["type"] == "user" else "AI 助手"
                cls = "user" if d["type"] == "user" else "ai"
                blocks.append(f'<div class="{cls}"><div class="who">{who}　{ts}</div><pre>{html.escape(clean(t))}</pre></div>')
            elif kind == "image":
                blocks.append(f'<div class="sys">{ts}　（用户上传了一张图片，未随记录导出）</div>')
            elif kind == "tool_use":
                arg = json.dumps(it.get("input", {}), ensure_ascii=False)
                arg = clean(arg)[:300] + ("…" if len(arg) > 300 else "")
                blocks.append(f'<div class="tool">调用工具 <b>{html.escape(it.get("name", ""))}</b>：{html.escape(arg)}</div>')
            elif kind == "tool_result":
                c = it.get("content")
                n = len(json.dumps(c, ensure_ascii=False)) if c is not None else 0
                blocks.append(f'<div class="res">（工具输出已省略，约 {n} 字）</div>')
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font-family:"PingFang SC","Hiragino Sans GB",sans-serif;font-size:10.5pt;color:#111;margin:24px 36px;}}
h1{{font-size:16pt;color:#1f3864;margin-bottom:4px}} .meta{{color:#555;font-size:9pt;margin-bottom:16px}}
pre{{white-space:pre-wrap;word-break:break-word;font-family:inherit;margin:4px 0}}
.user{{background:#eef5fd;border-left:4px solid #2a78d6;padding:6px 10px;margin:10px 0}}
.ai{{background:#fafaf8;border-left:4px solid #898781;padding:6px 10px;margin:10px 0}}
.who{{font-weight:bold;font-size:9pt;color:#1f3864}}
.tool{{font-size:8.5pt;color:#52514e;margin:2px 0 2px 14px;word-break:break-all}}
.res{{font-size:8pt;color:#999;margin:0 0 2px 14px}} .sys{{font-size:8.5pt;color:#b04a1d;margin:6px 0}}
</style></head><body><h1>{html.escape(title)}</h1>
<div class="meta">导出自 Claude Code 会话记录 {html.escape(src.stem)}；时间范围 {first_ts} ～ {last_ts}（UTC）；
已省略工具原始输出与系统注入文本；服务器地址、口令、IP、邮箱已脱敏。</div>
{''.join(blocks)}</body></html>"""
    out.write_text(page, encoding="utf-8")
    print(out, len(blocks), "blocks")


if __name__ == "__main__":
    main()
