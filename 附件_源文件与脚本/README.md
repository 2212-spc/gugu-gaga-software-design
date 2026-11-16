# 交付物二：软件设计说明书

## 文件说明

| 文件 | 用途 |
|------|------|
| `交付物二_软件设计说明书.docx` | **提交用 Word 版**（打开时如提示“更新域”，选“是”，目录才会显示页码） |
| `交付物二_软件设计说明书.pdf` | 同内容 PDF 版 |
| `对话记录/` | 人机协作说明（第 12 章）引用的对话记录 PDF，已脱敏 |
| `source/*.md` | 文档源文件（按 00～09 顺序拼接），修改内容请改这里 |
| `figures/` | 全部插图（由 `scripts/figures.py` 生成） |
| `reference/交付物一_提交版_文本.md` | 交付物一 10/17 提交版的文本，可追踪性核对以它为基线 |
| `scripts/trace_check.py` | 可追踪性自动核对（10.3 节的表格由它生成并自动嵌入文档） |
| `scripts/figures.py` | 绘制 12 张图 |
| `scripts/build_docs.py` | 一键生成 Word 与 PDF（会先运行 trace_check.py） |
| `scripts/export_transcript.py` | 把会话记录导出为 HTML 并脱敏（再用浏览器打印为 PDF） |

## 重新生成

```bash
python3 scripts/figures.py figures
python3 scripts/trace_check.py            # 有问题时返回码 1，并列出问题
python3 scripts/build_docs.py 交付物二_软件设计说明书
```

## 提交前必须由团队完成（11 月 22 日 24:00 截止）

1. **补齐本次设计会话的对话记录（第 12 章 H-03～H-06 引用）。** 在本次 Claude Code 会话里输入 `/export`，保存为 `.txt`，然后：
   ```bash
   python3 scripts/export_transcript.py 导出的文件.txt /tmp/h03.html "H-03～H-06 对话记录：交付物二设计会话（2026-11-15）"
   "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --no-pdf-header-footer \
     --print-to-pdf="对话记录/H-03至H-06_2026-11-15_交付物二设计会话_对话记录.pdf" file:///tmp/h03.html
   ```
   这次会话里出现过平台服务器的地址、端口和口令，脚本会自动替换；**导出后请再全文搜索一遍口令确认已删除**。
2. **H-02 的智能体会话：** 如果训练机上的实验智能体会话能导出，替换 `对话记录/H-02_…pdf`（现在收录的是它的书面产出原文）。
3. **核对第 11 章分工与分歧、第 12 章“修改人”** 是否与实际一致（T1、T2 的承担人按角色和训练机账号推定；D6～D11 的提出人按职能分配）。不一致就改 `source/07_team.md`、`source/08_ai.md`，重新生成。
4. **设计评审会后**：在版本历史 V1.0 填实际日期；若会上又改了设计，把修改与理由追加到第 12 章对应条目（课程规定：未说明修改与理由的条目不计分）。
5. 修改 `source/*.md` 后运行 `build_docs.py`；直接在 Word 里改的话，之后不要再用脚本覆盖。
