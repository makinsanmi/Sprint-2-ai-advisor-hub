"""Conversation export: Markdown, JSON, CSV and PDF.

`messages` are display messages: {"role", "content", "created_at"?, "tools"?,
"citations"?, "usage"?, "model"?}. Every exporter returns bytes ready for st.download_button.
"""

from __future__ import annotations

import csv
import datetime as dt
import html
import io
import json
import os
import re

EXPORT_FORMATS = {"pdf": "application/pdf", "csv": "text/csv", "json": "application/json",
                  "md": "text/markdown"}


def _ts(t: float | None) -> str:
    return dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M") if t else ""


def _citations(m: dict) -> list[dict]:
    return m.get("citations") or []


def to_markdown(title: str, persona_name: str, messages: list[dict], disclaimer: str = "") -> bytes:
    out = [f"# {title}", f"_{persona_name} · exported {dt.datetime.now():%Y-%m-%d %H:%M}_", ""]
    for m in messages:
        who = "You" if m["role"] == "user" else persona_name
        out.append(f"### {who}" + (f" · {_ts(m.get('created_at'))}" if m.get("created_at") else ""))
        out.append(m["content"])
        if m.get("tools"):
            out.append("\n_Tools used: " + ", ".join(t["name"] for t in m["tools"]) + "_")
        cits = _citations(m)
        if cits:
            out.append("\n**Sources**")
            out += [f"{c['n']}. {c['label']}" + (f" — {c['url']}" if c.get("url") else "") for c in cits]
        u = m.get("usage")
        if u:
            out.append(f"\n_{u.get('input_tokens', 0):,} in / {u.get('output_tokens', 0):,} out tokens · "
                       f"${u.get('cost_usd', 0):.4f} · {m.get('model', '')}_")
        out.append("")
    if disclaimer:
        out += ["---", f"_{disclaimer}_"]
    return "\n".join(out).encode("utf-8")


def to_json(conversation: dict, messages: list[dict]) -> bytes:
    doc = {
        "exported_at": dt.datetime.now().isoformat(timespec="seconds"),
        "conversation": {k: conversation.get(k) for k in ("id", "title", "persona", "model", "language",
                                                           "created_at", "updated_at")},
        "messages": [{
            "role": m["role"], "content": m["content"], "created_at": m.get("created_at"),
            "model": m.get("model"), "usage": m.get("usage"), "citations": _citations(m),
            "tools": [{"name": t["name"], "args": t.get("args"), "output": (t.get("output") or "")[:2000]}
                      for t in m.get("tools", [])],
        } for m in messages],
    }
    return json.dumps(doc, ensure_ascii=False, indent=2, default=str).encode("utf-8")


def to_csv(messages: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["index", "timestamp", "role", "content", "model", "input_tokens", "output_tokens", "cost_usd",
                "tools_used", "sources"])
    for i, m in enumerate(messages):
        u = m.get("usage") or {}
        w.writerow([i, _ts(m.get("created_at")), m["role"], m["content"], m.get("model", ""),
                    u.get("input_tokens", ""), u.get("output_tokens", ""), u.get("cost_usd", ""),
                    "; ".join(t["name"] for t in m.get("tools", [])),
                    "; ".join(f"[{c['n']}] {c['label']}" for c in _citations(m))])
    return ("﻿" + buf.getvalue()).encode("utf-8")   # BOM so Excel opens UTF-8 correctly


# --------------------------------------------------------------------------- #
# PDF (ReportLab, embedded Unicode font that ships with ReportLab)
# --------------------------------------------------------------------------- #
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")


def _font() -> tuple[str, str]:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    import reportlab

    custom = os.getenv("PDF_UNICODE_FONT", "").strip()   # e.g. C:/Windows/Fonts/arialuni.ttf or NotoSans.ttf
    if custom and os.path.exists(custom):
        try:
            pdfmetrics.getFont("AdvisorCustom")
        except KeyError:
            pdfmetrics.registerFont(TTFont("AdvisorCustom", custom))
            pdfmetrics.registerFontFamily("AdvisorCustom", normal="AdvisorCustom", bold="AdvisorCustom",
                                          italic="AdvisorCustom", boldItalic="AdvisorCustom")
        return "AdvisorCustom", "AdvisorCustom"
    try:
        pdfmetrics.getFont("AdvisorSans")
    except KeyError:
        base = os.path.join(os.path.dirname(reportlab.__file__), "fonts")
        pdfmetrics.registerFont(TTFont("AdvisorSans", os.path.join(base, "Vera.ttf")))
        pdfmetrics.registerFont(TTFont("AdvisorSans-Bold", os.path.join(base, "VeraBd.ttf")))
        pdfmetrics.registerFont(TTFont("AdvisorSans-Italic", os.path.join(base, "VeraIt.ttf")))
        pdfmetrics.registerFont(TTFont("AdvisorSans-BoldItalic", os.path.join(base, "VeraBI.ttf")))
        pdfmetrics.registerFontFamily("AdvisorSans", normal="AdvisorSans", bold="AdvisorSans-Bold",
                                      italic="AdvisorSans-Italic", boldItalic="AdvisorSans-BoldItalic")
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont

        for cid in ("STSong-Light", "HeiseiMin-W3", "HYSMyeongJo-Medium"):   # Chinese, Japanese, Korean
            pdfmetrics.registerFont(UnicodeCIDFont(cid))
    return "AdvisorSans", "AdvisorSans-Bold"


_CJK_RUNS = [
    (re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]+"), "HeiseiMin-W3"),        # Japanese kana
    (re.compile(r"[\uac00-\ud7af\u1100-\u11ff]+"), "HYSMyeongJo-Medium"),  # Korean hangul
    (re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+"), "STSong-Light"),  # Chinese
]


def _cjk(text: str) -> str:
    if os.getenv("PDF_UNICODE_FONT", "").strip():
        return text          # custom Unicode font covers these scripts itself
    for rx, face in _CJK_RUNS:
        text = rx.sub(lambda m: f"<font face='{face}'>{m.group(0)}</font>", text)
    return text


def _inline(text: str) -> str:
    """Escape, then convert a safe subset of Markdown to ReportLab mini-HTML."""
    text = html.escape(_EMOJI.sub("", text))
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", r"<font face='Courier'>\1</font>", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r"<link href='\2' color='blue'>\1</link>", text)
    return _cjk(text)


def to_pdf(title: str, persona_name: str, messages: list[dict], disclaimer: str = "",
           user_name: str = "") -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                    TableStyle)

    reg, bold = _font()
    base = ParagraphStyle("base", fontName=reg, fontSize=10, leading=14)
    styles = {
        "title": ParagraphStyle("t", parent=base, fontName=bold, fontSize=18, leading=22, spaceAfter=4),
        "meta": ParagraphStyle("m", parent=base, fontSize=8.5, textColor=colors.HexColor("#475569"), spaceAfter=12),
        "who_user": ParagraphStyle("wu", parent=base, fontName=bold, textColor=colors.HexColor("#4F46E5")),
        "who_bot": ParagraphStyle("wb", parent=base, fontName=bold, textColor=colors.HexColor("#0D9488")),
        "h": ParagraphStyle("h", parent=base, fontName=bold, fontSize=11.5, leading=15, spaceBefore=4),
        "body": base,
        "bullet": ParagraphStyle("b", parent=base, leftIndent=14, bulletIndent=4),
        "small": ParagraphStyle("s", parent=base, fontSize=8.5, leading=11, textColor=colors.HexColor("#475569")),
        "code": ParagraphStyle("c", parent=base, fontName="Courier", fontSize=8, leading=10),
    }

    def render_markdown(md: str) -> list:
        flow, table_rows = [], []

        def flush_table():
            if not table_rows:
                return
            rows = [r for r in table_rows if not re.fullmatch(r"\|?[\s:|-]+\|?", r)]
            data = [[Paragraph(_inline(c.strip()), styles["small"]) for c in r.strip().strip("|").split("|")]
                    for r in rows]
            width = max(len(r) for r in data)
            data = [r + [""] * (width - len(r)) for r in data]
            t = Table(data, hAlign="LEFT", colWidths=[(16.5 * cm) / width] * width)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
            flow.append(t)
            table_rows.clear()

        in_code, code = False, []
        for line in md.splitlines():
            if line.strip().startswith("```"):
                if in_code:
                    flow.append(Preformatted("\n".join(code), styles["code"]))
                    code = []
                in_code = not in_code
                continue
            if in_code:
                code.append(_EMOJI.sub("", line))
                continue
            if line.strip().startswith("|"):
                table_rows.append(line)
                continue
            flush_table()
            s = line.strip()
            if not s:
                flow.append(Spacer(1, 4))
            elif s.startswith("#"):
                flow.append(Paragraph(_inline(s.lstrip("#").strip()), styles["h"]))
            elif re.match(r"^[-*•]\s+", s):
                flow.append(Paragraph(_inline(re.sub(r"^[-*•]\s+", "", s)), styles["bullet"], bulletText="•"))
            elif re.match(r"^\d+[.)]\s+", s):
                num = re.match(r"^(\d+)", s).group(1)
                flow.append(Paragraph(_inline(re.sub(r"^\d+[.)]\s+", "", s)), styles["bullet"],
                                      bulletText=f"{num}."))
            else:
                flow.append(Paragraph(_inline(s), styles["body"]))
        flush_table()
        if code:
            flow.append(Preformatted("\n".join(code), styles["code"]))
        return flow

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title=title, author=user_name or "AI Advisor Hub")

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont(reg, 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(2 * cm, 1.1 * cm, f"AI Advisor Hub · {persona_name}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {d.page}")
        canvas.restoreState()

    story = [Paragraph(_inline(title), styles["title"]),
             Paragraph(_inline(f"{persona_name} · {user_name + ' · ' if user_name else ''}"
                               f"exported {dt.datetime.now():%Y-%m-%d %H:%M} · {len(messages)} messages"),
                       styles["meta"])]
    for m in messages:
        who = "You" if m["role"] == "user" else persona_name
        head = Paragraph(_inline(who + (f"  ·  {_ts(m.get('created_at'))}" if m.get("created_at") else "")),
                         styles["who_user" if m["role"] == "user" else "who_bot"])
        story.append(KeepTogether([head, Spacer(1, 2)]))
        story += render_markdown(m["content"])
        cits = _citations(m)
        if cits:
            story.append(Spacer(1, 3))
            story.append(Paragraph("<b>Sources</b>", styles["small"]))
            for c in cits:
                label = _inline(f"[{c['n']}] {c['label']}")
                if c.get("url"):
                    label += f" — <link href='{html.escape(c['url'], quote=True)}' color='blue'>{_inline(c['url'][:90])}</link>"
                story.append(Paragraph(label, styles["small"]))
        meta_bits = []
        if m.get("tools"):
            meta_bits.append("Tools: " + ", ".join(t["name"] for t in m["tools"]))
        if m.get("usage"):
            u = m["usage"]
            meta_bits.append(f"{u.get('input_tokens', 0):,} in / {u.get('output_tokens', 0):,} out tokens · "
                             f"${u.get('cost_usd', 0):.4f}")
        if meta_bits:
            story.append(Paragraph(_inline(" · ".join(meta_bits)), styles["small"]))
        story.append(Spacer(1, 10))
    if disclaimer:
        story.append(Paragraph(_inline(disclaimer), styles["small"]))
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def export(fmt: str, conversation: dict, persona_name: str, messages: list[dict], disclaimer: str = "",
           user_name: str = "") -> tuple[bytes, str, str]:
    """Returns (data, filename, mime)."""
    slug = re.sub(r"[^a-z0-9]+", "-", (conversation.get("title") or "conversation").lower()).strip("-")[:40]
    title = conversation.get("title") or "Conversation"
    if fmt == "pdf":
        data = to_pdf(title, persona_name, messages, disclaimer, user_name)
    elif fmt == "csv":
        data = to_csv(messages)
    elif fmt == "json":
        data = to_json(conversation, messages)
    else:
        fmt = "md"
        data = to_markdown(title, persona_name, messages, disclaimer)
    return data, f"{slug or 'conversation'}.{fmt}", EXPORT_FORMATS[fmt]
