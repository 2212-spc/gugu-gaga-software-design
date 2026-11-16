#!/usr/bin/env python3
"""把 source/*.md 构建为 Word 与 PDF 两个版本。

用法（在交付物根目录执行）：
    python3 scripts/build_docs.py OUT_BASENAME

依赖：pandoc（Word）；xelatex + xeCJK（PDF，可选）。
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "source"

BODY_FONT, HEAD_FONT, LATIN = "宋体", "黑体", "Times New Roman"

DOC_DEFAULTS = f"""<w:docDefaults>
    <w:rPrDefault><w:rPr>
      <w:rFonts w:ascii="{LATIN}" w:hAnsi="{LATIN}" w:eastAsia="{BODY_FONT}" w:cs="{LATIN}" w:hint="eastAsia"/>
      <w:sz w:val="21"/><w:szCs w:val="21"/>
      <w:lang w:val="en-US" w:eastAsia="zh-CN" w:bidi="ar-SA"/>
    </w:rPr></w:rPrDefault>
    <w:pPrDefault><w:pPr><w:spacing w:after="0" w:line="300" w:lineRule="auto"/></w:pPr></w:pPrDefault>
  </w:docDefaults>"""


def para_style(style_id, name, based="Normal", ppr="", rpr="", extra=""):
    return (f'<w:style w:type="paragraph" w:customStyle="1" w:styleId="{style_id}">'
            f'<w:name w:val="{name}"/><w:basedOn w:val="{based}"/>{extra}<w:qFormat/>'
            f'<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>')


def head_rpr(size, color="1F3864", bold=True):
    return (f'<w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:eastAsia="{HEAD_FONT}" w:cs="Arial"/>'
            + ("<w:b/><w:bCs/>" if bold else "") + f'<w:color w:val="{color}"/>'
            f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>')


STYLES = {
    "BodyText": para_style("BodyText", "Body Text", ppr='<w:spacing w:before="60" w:after="60" w:line="340" w:lineRule="auto"/><w:jc w:val="both"/>'),
    "FirstParagraph": para_style("FirstParagraph", "First Paragraph", based="BodyText"),
    "Compact": para_style("Compact", "Compact", based="BodyText", ppr='<w:spacing w:before="20" w:after="20" w:line="276" w:lineRule="auto"/><w:jc w:val="left"/>'),
    "Heading1": para_style("Heading1", "heading 1", extra='<w:next w:val="BodyText"/><w:uiPriority w:val="9"/>',
                           ppr='<w:keepNext/><w:keepLines/><w:spacing w:before="360" w:after="200"/><w:outlineLvl w:val="0"/>',
                           rpr=head_rpr(32)),
    "Heading2": para_style("Heading2", "heading 2", extra='<w:next w:val="BodyText"/><w:uiPriority w:val="9"/>',
                           ppr='<w:keepNext/><w:keepLines/><w:spacing w:before="280" w:after="120"/><w:outlineLvl w:val="1"/>',
                           rpr=head_rpr(28)),
    "Heading3": para_style("Heading3", "heading 3", extra='<w:next w:val="BodyText"/><w:uiPriority w:val="9"/>',
                           ppr='<w:keepNext/><w:keepLines/><w:spacing w:before="200" w:after="80"/><w:outlineLvl w:val="2"/>',
                           rpr=head_rpr(24)),
    "Title": para_style("Title", "Title", extra='<w:next w:val="BodyText"/>',
                        ppr='<w:spacing w:before="2600" w:after="360"/><w:jc w:val="center"/>', rpr=head_rpr(48)),
    "Subtitle": para_style("Subtitle", "Subtitle", extra='<w:next w:val="BodyText"/>',
                           ppr='<w:spacing w:before="0" w:after="1800"/><w:jc w:val="center"/>', rpr=head_rpr(32, color="2A78D6")),
    "Author": para_style("Author", "Author", ppr='<w:spacing w:before="60" w:after="60"/><w:jc w:val="center"/>',
                         rpr=f'<w:rFonts w:eastAsia="楷体"/><w:sz w:val="24"/><w:szCs w:val="24"/>'),
    "Date": para_style("Date", "Date", ppr='<w:spacing w:before="480" w:after="60"/><w:jc w:val="center"/>',
                       rpr='<w:sz w:val="24"/><w:szCs w:val="24"/>'),
    "ImageCaption": para_style("ImageCaption", "Image Caption", ppr='<w:spacing w:before="60" w:after="240"/><w:jc w:val="center"/>',
                               rpr=f'<w:rFonts w:eastAsia="{HEAD_FONT}"/><w:color w:val="404040"/><w:sz w:val="18"/><w:szCs w:val="18"/>'),
    "TableCaption": para_style("TableCaption", "Table Caption", ppr='<w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/>',
                               rpr=f'<w:rFonts w:eastAsia="{HEAD_FONT}"/><w:sz w:val="18"/><w:szCs w:val="18"/>'),
    "Figure": para_style("Figure", "Figure", ppr='<w:spacing w:before="120" w:after="0"/><w:jc w:val="center"/>'),
    "CaptionedFigure": para_style("CaptionedFigure", "Captioned Figure", based="Figure", ppr='<w:keepNext/><w:jc w:val="center"/>'),
    "BlockText": para_style("BlockText", "Block Text", based="BodyText",
                            ppr='<w:pBdr><w:left w:val="single" w:sz="18" w:space="8" w:color="2A78D6"/></w:pBdr>'
                                '<w:shd w:val="clear" w:color="auto" w:fill="F3F7FC"/><w:spacing w:before="40" w:after="40"/><w:ind w:left="420" w:right="240"/>'),
    "TOCHeading": para_style("TOCHeading", "TOC Heading", based="Heading1", ppr='<w:outlineLvl w:val="9"/>', rpr=head_rpr(32)),
}

TABLE_STYLE = """<w:style w:type="table" w:default="1" w:styleId="Table">
    <w:name w:val="Table"/><w:basedOn w:val="TableNormal"/><w:qFormat/>
    <w:pPr><w:spacing w:before="20" w:after="20" w:line="276" w:lineRule="auto"/></w:pPr>
    <w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>
    <w:tblPr>
      <w:tblBorders>
        <w:top w:val="single" w:sz="8" w:space="0" w:color="404040"/>
        <w:left w:val="nil"/>
        <w:bottom w:val="single" w:sz="8" w:space="0" w:color="404040"/>
        <w:right w:val="nil"/>
        <w:insideH w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>
        <w:insideV w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>
      </w:tblBorders>
      <w:tblCellMar>
        <w:top w:w="40" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>
        <w:bottom w:w="40" w:type="dxa"/><w:right w:w="80" w:type="dxa"/>
      </w:tblCellMar>
    </w:tblPr>
    <w:tblStylePr w:type="firstRow">
      <w:rPr><w:rFonts w:eastAsia="黑体"/><w:b/><w:bCs/></w:rPr>
      <w:tcPr>
        <w:tcBorders><w:bottom w:val="single" w:sz="8" w:space="0" w:color="404040"/></w:tcBorders>
        <w:shd w:val="clear" w:color="auto" w:fill="DCE8F7"/>
      </w:tcPr>
    </w:tblStylePr>
  </w:style>"""

FOOTER_XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:p><w:pPr><w:jc w:val="center"/></w:pPr>
    <w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t xml:space="preserve">灵犀伴语 · 软件设计说明书　第 </w:t></w:r>
    <w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r>
    <w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>
    <w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>
    <w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t>1</w:t></w:r>
    <w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>
    <w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t xml:space="preserve"> 页</w:t></w:r>
  </w:p>
</w:ftr>"""

SECT_PR = """<w:sectPr>
      <w:footerReference w:type="default" r:id="rIdFooterLx"/>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="1440" w:right="1361" w:bottom="1440" w:left="1361" w:header="851" w:footer="709" w:gutter="0"/>
      <w:cols w:space="425"/>
    </w:sectPr>"""


def replace_style(styles: str, style_id: str, new_xml: str) -> str:
    pattern = re.compile(r'<w:style [^>]*w:styleId="' + style_id + r'"[^>]*>.*?</w:style>', re.S)
    if pattern.search(styles):
        return pattern.sub(lambda _: new_xml, styles, count=1)
    return styles.replace("</w:styles>", new_xml + "</w:styles>")


def make_reference_docx(target: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.docx"
        base.write_bytes(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                                        check=True, capture_output=True).stdout)
        with zipfile.ZipFile(base) as zin:
            files = {name: zin.read(name) for name in zin.namelist()}
        styles = files["word/styles.xml"].decode("utf-8")
        styles = re.sub(r"<w:docDefaults>.*?</w:docDefaults>", DOC_DEFAULTS, styles, flags=re.S)
        for sid, xml in STYLES.items():
            styles = replace_style(styles, sid, xml)
        styles = replace_style(styles, "Table", TABLE_STYLE)
        files["word/styles.xml"] = styles.encode("utf-8")

        document = files["word/document.xml"].decode("utf-8")
        document = re.sub(r"<w:sectPr.*?</w:sectPr>", SECT_PR, document, flags=re.S)
        files["word/document.xml"] = document.encode("utf-8")

        files["word/footer1.xml"] = FOOTER_XML.encode("utf-8")
        rels = files["word/_rels/document.xml.rels"].decode("utf-8")
        rels = rels.replace("</Relationships>",
                            '<Relationship Id="rIdFooterLx" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/></Relationships>')
        files["word/_rels/document.xml.rels"] = rels.encode("utf-8")
        ctypes = files["[Content_Types].xml"].decode("utf-8")
        ctypes = ctypes.replace("</Types>",
                                '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>')
        files["[Content_Types].xml"] = ctypes.encode("utf-8")

        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zout:
            for name, data in files.items():
                zout.writestr(name, data)


def postprocess_docx(docx: Path) -> None:
    """补充 png 默认类型声明；让 Word 打开时自动更新目录域。"""
    with zipfile.ZipFile(docx) as zin:
        files = {name: zin.read(name) for name in zin.namelist()}
    ctypes = files["[Content_Types].xml"].decode("utf-8")
    if 'Extension="png"' not in ctypes:
        ctypes = ctypes.replace('<Default Extension="xml"', '<Default Extension="png" ContentType="image/png" /><Default Extension="xml"', 1)
    files["[Content_Types].xml"] = ctypes.encode("utf-8")
    settings = files["word/settings.xml"].decode("utf-8")
    if "w:updateFields" not in settings:
        # 按 schema 顺序，updateFields 须位于 hdrShapeDefaults/footnotePr/compat/rsids 等元素之前
        anchor = re.search(r"<(w:hdrShapeDefaults|w:footnotePr|w:endnotePr|w:compat|w:docVars|w:rsids|m:mathPr|w:themeFontLang|w:clrSchemeMapping)\b", settings)
        settings = settings[:anchor.start()] + '<w:updateFields w:val="true"/>' + settings[anchor.start():]
    files["word/settings.xml"] = settings.encode("utf-8")
    with zipfile.ZipFile(docx, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in files.items():
            zout.writestr(name, data)


def _disp(s: str) -> int:
    """单元格显示宽度：中文按 2、其他按 1 计。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in s)


def tidy(text: str) -> str:
    """生成前的排版整理（不改源文件）：
    1. 标题中的“→”在 PDF 黑体里缺字，改为“到”；
    2. 管道表格按各列内容长度重算分隔行的短横线数，让 pandoc 按内容分配列宽（窄列如“编号”不再占半页）。"""
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("#") and "→" in line:
            line = line.replace(" → ", "到").replace("→", "到")
        is_sep = re.fullmatch(r"\|(\s*:?-+:?\s*\|)+", line.strip() or "x")
        if is_sep and out and out[-1].startswith("|"):
            # 收集整张表
            j = i + 1
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            rows = [out[-1]] + lines[i + 1:j]
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            ncol = len(cells[0])
            widths = [0] * ncol
            for r in cells:
                for k in range(min(ncol, len(r))):
                    widths[k] = max(widths[k], _disp(r[k]))
            weights = [min(max(w, 12), 48) for w in widths]
            total = sum(weights)
            line = "|" + "|".join("-" * max(3, round(60 * w / total)) for w in weights) + "|"
        out.append(line)
        i += 1
    return "\n".join(out)


def main() -> None:
    out_base = ROOT / sys.argv[1]
    build = ROOT / "source" / "_build"
    build.mkdir(exist_ok=True)
    full = build / "full.md"
    parts = sorted(p for p in SOURCE.glob("[0-9]*.md"))
    text = "\n\n".join(p.read_text(encoding="utf-8") for p in parts)
    # 10.3 节：把可追踪性核对脚本的输出直接嵌入文档，保证文中数字与脚本一致
    check = subprocess.run([sys.executable, str(ROOT / "scripts" / "trace_check.py"), "--markdown"],
                           capture_output=True, text=True)
    text = text.replace("{{TRACE_SUMMARY}}", check.stdout.strip())
    print("trace_check 返回码:", check.returncode)
    text = tidy(text)
    full.write_text(text, encoding="utf-8")

    reference = build / "reference.docx"
    make_reference_docx(reference)
    docx = out_base.with_suffix(".docx")
    subprocess.run([
        "pandoc", str(full), "-o", str(docx), "--from", "markdown+east_asian_line_breaks",
        "--reference-doc", str(reference), "--toc", "--toc-depth=2",
        "-M", "toc-title=目录", "--resource-path", str(ROOT),
    ], check=True)
    postprocess_docx(docx)
    print("Word:", docx)

    if shutil.which("xelatex"):
        pdf = out_base.with_suffix(".pdf")
        before = build / "before.tex"
        before.write_text("\\newpage\n", encoding="utf-8")
        subprocess.run([
            "pandoc", str(full), "-o", str(pdf), "--from", "markdown+east_asian_line_breaks",
            "--pdf-engine=xelatex", "--toc", "--toc-depth=2", "-M", "toc-title=目录",
            "--resource-path", str(ROOT),
            "-V", "documentclass=article", "-V", "papersize=a4", "-V", "geometry:margin=2.2cm",
            "-V", "CJKmainfont=Songti SC", "-V", "CJKsansfont=Heiti SC", "-V", "mainfont=Times New Roman",
            "-V", "sansfont=Helvetica", "-V", "fontsize=10pt", "-V", "linestretch=1.25",
            "-V", "colorlinks=true", "-V", "linkcolor=blue", "-V", "urlcolor=blue", "-V", "toccolor=black",
            "-H", str(SOURCE / "latex_header.tex"), "-B", str(before),
        ], check=True)
        print("PDF:", pdf)


if __name__ == "__main__":
    main()
