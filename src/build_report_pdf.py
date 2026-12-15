"""Phase 9B: Generate the DIU Overleaf/LaTeX-Grade 17-Section CSE432 Academic PDF Report.

Replicates the clean, scholarly Overleaf/LaTeX aesthetic of the official DIU CSE template
(Times-Roman serif typography, DIU Deep Blue #0D4774 accents, soft ice-blue #EEF4FA table
headers, crisp 0.5pt grid rules, subtle framed figures, running headers/footers, and 2-pass
Table of Contents / List of Figures / List of Tables with dotted leaders and real page numbers)
while incorporating 100% of authentic VulnGuard NLP results and all 17 mandatory sections of
CSE432_NLP_Project_Guidelines.pdf.

Outputs:
    report/CSE432_NLP_Project_Report.pdf
"""

from __future__ import annotations

from ast import literal_eval
import json
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

from src.config import (
    COURSE_CODE,
    DEPARTMENT_NAME,
    DIU_LOGO_PATH,
    FIGURES_DIR,
    HF_DATASET_URL,
    INSTRUCTOR_DESIGNATION,
    INSTRUCTOR_NAME,
    LIVE_APP_URL,
    PROJECT_TITLE,
    REPO_URL,
    REPORT_DIR,
    RESULTS_DIR,
    SCREENSHOTS_DIR,
    SECTION_LABEL,
    SEMESTER_LABEL,
    TEAM_MEMBERS,
    UNIVERSITY_NAME,
    ensure_directories,
)

# ---------------------------------------------------------------------------
# DIU Overleaf / LaTeX Academic Color Palette & Page Geometry
# ---------------------------------------------------------------------------
DIU_BLUE = colors.HexColor("#0D4774")      # Major titles, section/subsection headings, captions
ICE_BLUE = colors.HexColor("#EEF4FA")      # Soft table header & cover/insights label fill
GRID_GRAY = colors.HexColor("#64748B")     # Crisp 0.5pt table borders & header/footer rules
FIG_BORDER = colors.HexColor("#CBD5E1")    # Subtle 0.6pt frame border around figures
MUTED_GRAY = colors.HexColor("#475569")    # Running header & copyright footer text
BODY_BLACK = colors.HexColor("#111111")    # Crisp academic prose & bold page numbers
CODE_BG = colors.HexColor("#F8FAFC")       # Light tint for reproducibility command blocks

PAGE_W, PAGE_H = letter                    # 8.5 x 11 in (612 x 792 pt, matching DIU template)
MARGIN_L = 0.80 * inch                     # 57.6 pt
MARGIN_R = 0.80 * inch                     # 57.6 pt
MARGIN_T = 0.86 * inch                     # 61.9 pt (leaves clean room below running header)
MARGIN_B = 0.82 * inch                     # 59.0 pt (leaves clean room above running footer)
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R   # 6.90 in (496.8 pt)

# Symbol-font math glyphs not present in Type1 WinAnsi Times-Roman
_SYMBOL_CHARS = ("→", "↔", "∈", "∝", "α", "≤", "≥", "≈")


def fmt_math(text: str) -> str:
    """Wrap mathematical Unicode glyphs in ReportLab's Symbol font to avoid missing-glyph boxes."""
    out = text
    for ch in _SYMBOL_CHARS:
        if ch in out:
            out = out.replace(ch, f'<font name="Symbol">{ch}</font>')
    return out


def code_inline(text: str) -> str:
    """Render an inline monospace code/identifier token matching LaTeX \\texttt{}."""
    return f'<font name="Courier" size="9.2">{text}</font>'


# ---------------------------------------------------------------------------
# Custom Flowables & 2-Pass Document Template
# ---------------------------------------------------------------------------
class CheckboxFlowable(Flowable):
    """Crisp vector checkbox with DIU Deep Blue checkmark (zero missing-glyph risk)."""

    def __init__(self, checked: bool = False, size: float = 9.0):
        super().__init__()
        self.checked = checked
        self.size = size
        self.width = size
        self.height = size

    def draw(self) -> None:
        c = self.canv
        c.saveState()
        s = self.size
        c.setStrokeColor(GRID_GRAY)
        c.setFillColor(colors.white)
        c.setLineWidth(0.65)
        c.rect(0, 0, s, s, stroke=1, fill=1)
        if self.checked:
            c.setStrokeColor(DIU_BLUE)
            c.setLineWidth(1.35)
            c.setLineCap(1)
            c.setLineJoin(1)
            path = c.beginPath()
            path.moveTo(s * 0.18, s * 0.50)
            path.lineTo(s * 0.42, s * 0.22)
            path.lineTo(s * 0.84, s * 0.78)
            c.drawPath(path, stroke=1, fill=0)
        c.restoreState()


class SignatureBlockFlowable(Flowable):
    """Right-aligned supervisor/course-teacher signature rule for the DIU Cover Certificate."""

    def __init__(self, width: float, caption: str = "(Signature of Course Teacher & Date)"):
        super().__init__()
        self.width = width
        self.height = 54.0
        self.caption = caption

    def draw(self) -> None:
        c = self.canv
        c.saveState()
        line_w = 2.25 * inch
        x2 = self.width
        x1 = max(0.0, x2 - line_w)
        y_line = 16.0
        c.setStrokeColor(BODY_BLACK)
        c.setLineWidth(0.6)
        c.line(x1, y_line, x2, y_line)
        c.setFont("Times-Roman", 8.8)
        c.setFillColor(BODY_BLACK)
        c.drawCentredString((x1 + x2) / 2.0, 4.0, self.caption)
        c.restoreState()


class DIUTableOfContents(TableOfContents):
    """LaTeX/Overleaf-style TOC / LOF / LOT with isolated callbacks & crisp right-aligned leaders."""

    def __init__(self, notifyKind: str = "TOCEntry", dotsMinLevel: int = 1, **kwds):
        super().__init__(notifyKind=notifyKind, dotsMinLevel=dotsMinLevel, **kwds)
        self._cb_name = f"drawTOCEntryEnd_{notifyKind}"

    def wrap(self, availWidth, availHeight):
        if len(self._lastEntries) == 0:
            temp_entries = [(0, "Placeholder", 0, None)]
        else:
            temp_entries = self._lastEntries

        cb_name = self._cb_name

        def draw_entry_end(canvas, kind, label):
            parts = label.split(",", 2)
            page = int(parts[0])
            level = int(parts[1])
            key = literal_eval(parts[2])
            style = self.getLevelStyle(level)
            pagestr = str(page)
            font_name = style.fontName
            font_size = style.fontSize
            x = canvas._curr_tx_info["cur_x"]
            y = canvas._curr_tx_info["cur_y"]
            pagestrw = stringWidth(pagestr, font_name, font_size)
            pagex = availWidth - pagestrw

            if self.dotsMinLevel >= 0 and level >= self.dotsMinLevel:
                dot_unit = " . "
                dot_w = stringWidth(dot_unit, "Times-Roman", font_size)
                lead_start = x + 4.0
                lead_end = pagex - 5.0
                avail_dots = lead_end - lead_start
                if avail_dots > dot_w:
                    n_dots = int(avail_dots / dot_w)
                    dots_str = dot_unit * n_dots
                    dots_x = lead_end - n_dots * dot_w
                    tx_d = canvas.beginText(dots_x, y)
                    tx_d.setFont("Times-Roman", font_size)
                    tx_d.setFillColor(style.textColor)
                    tx_d.textLine(dots_str)
                    canvas.drawText(tx_d)

            tx_p = canvas.beginText(pagex, y)
            tx_p.setFont(font_name, font_size)
            tx_p.setFillColor(style.textColor)
            tx_p.textLine(pagestr)
            canvas.drawText(tx_p)

            if key:
                canvas.linkRect(
                    "",
                    key,
                    (pagex, y - 2, pagex + pagestrw, y + style.leading - 2),
                    relative=1,
                )

        self.canv.setNamedCB(cb_name, draw_entry_end)

        table_data = []
        for level, text, page_num, key in temp_entries:
            style = self.getLevelStyle(level)
            if key:
                linked_text = f'<a href="#{key}">{text}</a>'
                key_val = repr(key).replace(",", "\\x2c").replace('"', "\\x2c")
            else:
                linked_text = text
                key_val = "None"
            para = Paragraph(
                f'{linked_text}<onDraw name="{cb_name}" label="{page_num},{level},{key_val}"/>',
                style,
            )
            if style.spaceBefore:
                table_data.append([Spacer(1, style.spaceBefore)])
            table_data.append([para])

        self._table = Table(table_data, colWidths=(availWidth,), style=self.tableStyle)
        self.width, self.height = self._table.wrapOn(self.canv, availWidth, availHeight)
        return (self.width, self.height)


def _draw_footer(canvas, doc) -> None:
    """Draw the official DIU CSE copyright footer + bold page number on every page."""
    canvas.saveState()
    y_rule = 0.62 * inch
    y_text = 0.47 * inch
    canvas.setStrokeColor(GRID_GRAY)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_L, y_rule, PAGE_W - MARGIN_R, y_rule)

    canvas.setFont("Times-Roman", 8.8)
    canvas.setFillColor(MUTED_GRAY)
    canvas.drawString(
        MARGIN_L,
        y_text,
        f"\u00a9 Copyright 2026 {DEPARTMENT_NAME}, {UNIVERSITY_NAME}",
    )

    canvas.setFont("Times-Bold", 9.0)
    canvas.setFillColor(BODY_BLACK)
    canvas.drawRightString(PAGE_W - MARGIN_R, y_text, str(canvas.getPageNumber()))
    canvas.restoreState()


def _register_topsheet_fonts() -> tuple[str, str]:
    """Register exact Windows Calibri TrueType fonts matching the DIU DOCX top sheet."""
    cal_reg = Path(r"C:\Windows\Fonts\calibri.ttf")
    cal_bold = Path(r"C:\Windows\Fonts\calibrib.ttf")
    if cal_reg.exists() and cal_bold.exists():
        if "Calibri" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("Calibri", str(cal_reg)))
            pdfmetrics.registerFont(TTFont("Calibri-Bold", str(cal_bold)))
            registerFontFamily("Calibri", normal="Calibri", bold="Calibri-Bold")
        return "Calibri", "Calibri-Bold"
    return "Helvetica", "Helvetica-Bold"


def on_cover_page(canvas, doc) -> None:
    """Page 1 template: exact official DIU Assignment Evaluation Sheet with centered CSE seal watermark."""
    wm_path = DIU_LOGO_PATH.parent / "diu_cse_watermark.png"
    if wm_path.exists():
        canvas.saveState()
        wm_sz = 355.5  # Exact 355.5pt x 355.5pt from header1.xml WordPictureWatermark2
        wx = (PAGE_W - wm_sz) / 2.0
        wy = (PAGE_H - wm_sz) / 2.0
        canvas.drawImage(str(wm_path), wx, wy, width=wm_sz, height=wm_sz, preserveAspectRatio=True, mask="auto")
        canvas.restoreState()


def on_body_page(canvas, doc) -> None:
    """Pages 2+ template: clean DIU running header with thin rule + official DIU footer."""
    canvas.saveState()
    y_text = PAGE_H - 0.51 * inch
    y_rule = PAGE_H - 0.58 * inch
    canvas.setFont("Times-Roman", 8.8)
    canvas.setFillColor(MUTED_GRAY)
    canvas.drawString(
        MARGIN_L,
        y_text,
        "CSE432: Natural Language Processing Project Report [VulnGuard NLP]",
    )
    canvas.setStrokeColor(GRID_GRAY)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_L, y_rule, PAGE_W - MARGIN_R, y_rule)
    canvas.restoreState()
    _draw_footer(canvas, doc)


class DIUDocTemplate(BaseDocTemplate):
    """2-pass BaseDocTemplate capturing TOC, LOF, and LOT entries even inside KeepTogether."""

    def __init__(self, filename: str, **kwds):
        super().__init__(filename, **kwds)
        self._pass_seen_keys: set[str] = set()

        ts_w = 480.0  # Exact 9595 twips (479.75pt) table width from official DOCX top sheet
        cover_frame = Frame(
            (PAGE_W - ts_w) / 2.0,
            0.38 * inch,
            ts_w,
            PAGE_H - 0.76 * inch,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="cover_frame",
        )
        body_frame = Frame(
            MARGIN_L,
            MARGIN_B,
            CONTENT_W,
            PAGE_H - MARGIN_T - MARGIN_B,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
            id="body_frame",
        )
        self.addPageTemplates([
            PageTemplate(id="Cover", frames=[cover_frame], onPage=on_cover_page),
            PageTemplate(id="Body", frames=[body_frame], onPage=on_body_page),
        ])

    def handle_documentBegin(self) -> None:
        super().handle_documentBegin()
        self._pass_seen_keys = set()

    def _register_flowable(self, flowable) -> None:
        if isinstance(flowable, KeepTogether):
            for sub in flowable._content:
                self._register_flowable(sub)
            return
        meta = getattr(flowable, "_toc_meta", None)
        if meta is not None:
            kind, level, text, key = meta
            if key:
                if key in self._pass_seen_keys:
                    return
                self._pass_seen_keys.add(key)
                self.canv.bookmarkPage(key)
            self.notify(kind, (level, text, self.page, key))

    def afterFlowable(self, flowable) -> None:
        self._register_flowable(flowable)


# ---------------------------------------------------------------------------
# Typography & Styles (100% Times-Roman Serif + Courier Monospace)
# ---------------------------------------------------------------------------
def make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    s: dict[str, ParagraphStyle] = {}

    # Cover typography
    s["cov_uni"] = ParagraphStyle(
        "CovUni", parent=base["Normal"], fontName="Times-Bold", fontSize=12.5,
        leading=16, textColor=BODY_BLACK, alignment=TA_CENTER, spaceAfter=2,
    )
    s["cov_dept"] = ParagraphStyle(
        "CovDept", parent=base["Normal"], fontName="Times-Bold", fontSize=11.0,
        leading=14.5, textColor=BODY_BLACK, alignment=TA_CENTER, spaceAfter=6,
    )
    s["cov_report"] = ParagraphStyle(
        "CovReport", parent=base["Normal"], fontName="Times-Bold", fontSize=17.0,
        leading=21.5, textColor=DIU_BLUE, alignment=TA_CENTER, spaceAfter=4,
    )
    s["cov_period"] = ParagraphStyle(
        "CovPeriod", parent=base["Normal"], fontName="Times-Roman", fontSize=10.5,
        leading=14, textColor=BODY_BLACK, alignment=TA_CENTER, spaceAfter=18,
    )
    s["cov_sec"] = ParagraphStyle(
        "CovSec", parent=base["Normal"], fontName="Times-Bold", fontSize=12.0,
        leading=15, textColor=DIU_BLUE, alignment=TA_LEFT, spaceBefore=4, spaceAfter=7,
    )
    s["cov_lbl"] = ParagraphStyle(
        "CovLbl", parent=base["Normal"], fontName="Times-Bold", fontSize=10.0,
        leading=13.5, textColor=BODY_BLACK, alignment=TA_LEFT,
    )
    s["cov_val"] = ParagraphStyle(
        "CovVal", parent=base["Normal"], fontName="Times-Roman", fontSize=10.0,
        leading=13.8, textColor=BODY_BLACK, alignment=TA_LEFT,
    )
    s["cov_val_r"] = ParagraphStyle(
        "CovValR", parent=s["cov_val"], alignment=TA_RIGHT,
    )
    s["cov_val_b"] = ParagraphStyle(
        "CovValB", parent=s["cov_val"], fontName="Times-Bold", fontSize=10.5, leading=14.2,
    )
    s["cov_cert"] = ParagraphStyle(
        "CovCert", parent=base["Normal"], fontName="Times-Italic", fontSize=10.0,
        leading=14.2, textColor=BODY_BLACK, alignment=TA_JUSTIFY,
    )

    # Section & Subsection Headings
    s["h1"] = ParagraphStyle(
        "H1", parent=base["Heading1"], fontName="Times-Bold", fontSize=13.0,
        leading=16.5, textColor=DIU_BLUE, spaceBefore=13, spaceAfter=2, keepWithNext=True,
    )
    s["h1_top"] = ParagraphStyle(
        "H1Top", parent=s["h1"], spaceBefore=2,
    )
    s["h2"] = ParagraphStyle(
        "H2", parent=base["Heading2"], fontName="Times-Bold", fontSize=11.0,
        leading=14.5, textColor=DIU_BLUE, spaceBefore=10, spaceAfter=4, keepWithNext=True,
    )

    # Body Prose & Lists
    s["body"] = ParagraphStyle(
        "Body", parent=base["BodyText"], fontName="Times-Roman", fontSize=10.5,
        leading=14.5, textColor=BODY_BLACK, alignment=TA_JUSTIFY, spaceAfter=6.5,
    )
    s["bullet"] = ParagraphStyle(
        "Bullet", parent=s["body"], leftIndent=16, firstLineIndent=0, bulletIndent=6,
        bulletFontName="Times-Roman", bulletFontSize=10.5, spaceAfter=4.0,
    )
    s["keywords"] = ParagraphStyle(
        "Keywords", parent=s["body"], fontSize=9.8, leading=13.8,
        backColor=ICE_BLUE, borderColor=FIG_BORDER, borderWidth=0.6,
        borderPadding=7, spaceBefore=4, spaceAfter=8,
    )

    # Table & Figure Captions + Footnotes
    s["tbl_caption"] = ParagraphStyle(
        "TblCaption", parent=base["Normal"], fontName="Times-Roman", fontSize=9.5,
        leading=12.8, textColor=BODY_BLACK, alignment=TA_LEFT,
        spaceBefore=9, spaceAfter=4, keepWithNext=True,
    )
    s["fig_caption"] = ParagraphStyle(
        "FigCaption", parent=base["Normal"], fontName="Times-Roman", fontSize=9.5,
        leading=12.8, textColor=BODY_BLACK, alignment=TA_LEFT,
        spaceBefore=5, spaceAfter=10,
    )
    s["footnote"] = ParagraphStyle(
        "Footnote", parent=base["Normal"], fontName="Times-Italic", fontSize=8.5,
        leading=11.5, textColor=BODY_BLACK, alignment=TA_JUSTIFY,
        spaceBefore=3, spaceAfter=8,
    )

    # Table Cells (DIU soft ice-blue header + crisp white body)
    s["cell"] = ParagraphStyle(
        "Cell", parent=base["Normal"], fontName="Times-Roman", fontSize=8.8,
        leading=11.5, textColor=BODY_BLACK, alignment=TA_LEFT,
    )
    s["cell_c"] = ParagraphStyle("CellC", parent=s["cell"], alignment=TA_CENTER)
    s["cell_b"] = ParagraphStyle("CellB", parent=s["cell"], fontName="Times-Bold")
    s["cell_cb"] = ParagraphStyle("CellCB", parent=s["cell_c"], fontName="Times-Bold")
    s["cell_h"] = ParagraphStyle(
        "CellH", parent=base["Normal"], fontName="Times-Bold", fontSize=8.8,
        leading=11.5, textColor=BODY_BLACK, alignment=TA_LEFT,
    )
    s["cell_hc"] = ParagraphStyle("CellHC", parent=s["cell_h"], alignment=TA_CENTER)

    # Compact cells for dense 9-column leaderboard
    s["cell_sm"] = ParagraphStyle(
        "CellSm", parent=s["cell"], fontSize=8.2, leading=10.6,
    )
    s["cell_smc"] = ParagraphStyle("CellSmC", parent=s["cell_sm"], alignment=TA_CENTER)
    s["cell_smb"] = ParagraphStyle("CellSmB", parent=s["cell_sm"], fontName="Times-Bold")
    s["cell_smh"] = ParagraphStyle(
        "CellSmH", parent=s["cell_h"], fontSize=8.2, leading=10.6, alignment=TA_CENTER,
    )

    # Code Block & References
    s["code"] = ParagraphStyle(
        "Code", parent=base["Normal"], fontName="Courier", fontSize=8.1,
        leading=11.4, textColor=BODY_BLACK, leftIndent=0, rightIndent=0,
        spaceBefore=0, spaceAfter=0,
    )
    s["ref"] = ParagraphStyle(
        "Ref", parent=base["Normal"], fontName="Times-Roman", fontSize=9.3,
        leading=12.8, textColor=BODY_BLACK, alignment=TA_JUSTIFY,
        leftIndent=22, firstLineIndent=-22, spaceAfter=4.2,
    )

    # TOC / LOF / LOT Level Styles
    s["toc_l0"] = ParagraphStyle(
        "TOCL0", parent=base["Normal"], fontName="Times-Bold", fontSize=10.2,
        leading=13.5, textColor=BODY_BLACK, leftIndent=0, rightIndent=34,
        spaceBefore=6.5, spaceAfter=1.0,
    )
    s["toc_l1"] = ParagraphStyle(
        "TOCL1", parent=base["Normal"], fontName="Times-Roman", fontSize=9.8,
        leading=13.0, textColor=BODY_BLACK, leftIndent=18, rightIndent=34,
        spaceBefore=1.5, spaceAfter=0.8,
    )
    s["lof_l0"] = ParagraphStyle(
        "LOFL0", parent=base["Normal"], fontName="Times-Roman", fontSize=9.5,
        leading=12.8, textColor=BODY_BLACK, leftIndent=24, firstLineIndent=-24,
        rightIndent=34, spaceBefore=3.0, spaceAfter=1.2,
    )
    return s


# ---------------------------------------------------------------------------
# Document Construction Helpers
# ---------------------------------------------------------------------------
class ReportBuilder:
    """Stateful helper tracking figure/table numbering and TOC/LOF/LOT registration."""

    def __init__(self, styles: dict[str, ParagraphStyle]):
        self.styles = styles
        self.story: list = []
        self.fig_num = 0
        self.tbl_num = 0
        self._bm_counter = 0

    def _next_key(self, prefix: str) -> str:
        self._bm_counter += 1
        return f"{prefix}_{self._bm_counter}"

    def unnumbered_heading(
        self,
        title: str,
        *,
        register_toc: bool = True,
        top_of_page: bool = False,
    ) -> None:
        style = self.styles["h1_top"] if top_of_page else self.styles["h1"]
        p = Paragraph(fmt_math(title), style)
        if register_toc:
            p._toc_meta = ("TOCEntry", 0, fmt_math(title), self._next_key("sec"))
        hr = HRFlowable(width="100%", thickness=0.75, color=DIU_BLUE, spaceBefore=0, spaceAfter=8)
        hr.keepWithNext = True
        self.story.append(p)
        self.story.append(hr)

    def section_heading(self, num: int, title: str, *, top_of_page: bool = False) -> None:
        style = self.styles["h1_top"] if top_of_page else self.styles["h1"]
        p = Paragraph(fmt_math(f"{num}. {title}"), style)
        toc_label = fmt_math(f"{num}&nbsp;&nbsp;&nbsp;{title}")
        p._toc_meta = ("TOCEntry", 0, toc_label, self._next_key(f"sec{num}"))
        hr = HRFlowable(width="100%", thickness=0.75, color=DIU_BLUE, spaceBefore=0, spaceAfter=8)
        hr.keepWithNext = True
        self.story.append(p)
        self.story.append(hr)

    def subsection_heading(self, label: str, title: str | None = None) -> None:
        if title is not None:
            heading_text = f"{label} {title}"
            toc_text = f"{label}&nbsp;&nbsp;&nbsp;{title}"
        else:
            heading_text = label
            toc_text = label
        p = Paragraph(fmt_math(heading_text), self.styles["h2"])
        p._toc_meta = ("TOCEntry", 1, fmt_math(toc_text), self._next_key("sub"))
        self.story.append(p)

    def body(self, text: str) -> None:
        self.story.append(Paragraph(fmt_math(text), self.styles["body"]))

    def bullet(self, text: str) -> None:
        self.story.append(Paragraph(fmt_math(text), self.styles["bullet"], bulletText="\u2022"))

    def add_figure(
        self,
        img_path: Path,
        caption: str,
        *,
        max_w: float = 6.60 * inch,
        max_h: float = 4.00 * inch,
    ) -> int | None:
        """Embed a framed figure with DIU-blue left-aligned caption and LOF registration."""
        if not img_path.exists():
            return None
        self.fig_num += 1
        num = self.fig_num
        with PILImage.open(img_path) as im:
            iw, ih = im.size
        ratio = iw / ih
        w = max_w
        h = w / ratio
        if h > max_h:
            h = max_h
            w = h * ratio

        rl_img = Image(str(img_path), width=w, height=h)
        rl_img.hAlign = "CENTER"

        frame_tbl = Table([[rl_img]], colWidths=[CONTENT_W])
        frame_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.white),
            ("BOX", (0, 0), (-1, -1), 0.6, FIG_BORDER),
            ("ROUNDEDCORNERS", [4, 4, 4, 4]),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ]))

        clean_cap = fmt_math(caption)
        cap_para = Paragraph(
            f'<font color="#0D4774"><b>Figure {num}:</b></font> {clean_cap}',
            self.styles["fig_caption"],
        )
        cap_para._toc_meta = (
            "LOFEntry",
            0,
            f"{num}&nbsp;&nbsp;&nbsp;{clean_cap}",
            self._next_key(f"fig{num}"),
        )

        self.story.append(KeepTogether([Spacer(1, 4), frame_tbl, cap_para]))
        return num

    def add_table(
        self,
        title: str,
        headers: list[str],
        rows: list[list[str]],
        col_widths: list[float],
        *,
        center_cols: set[int] | None = None,
        bold_first_col: bool = False,
        bold_last_row: bool = False,
        compact: bool = False,
        valign: str = "MIDDLE",
        footnote: str | None = None,
    ) -> int:
        """Render a DIU Overleaf table (#EEF4FA header, white body, 0.5pt grid) with LOT entry."""
        self.tbl_num += 1
        num = self.tbl_num
        center_cols = center_cols or set()

        hdr_style = self.styles["cell_smh"] if compact else self.styles["cell_hc"]
        hdr_left = self.styles["cell_smh"] if compact else self.styles["cell_h"]
        data = [
            [
                Paragraph(
                    fmt_math(h),
                    hdr_style if (compact or c_i in center_cols) else hdr_left,
                )
                for c_i, h in enumerate(headers)
            ]
        ]

        n_rows = len(rows)
        for r_i, row in enumerate(rows):
            is_total = bold_last_row and (r_i == n_rows - 1)
            styled_row = []
            for c_i, val in enumerate(row):
                if compact:
                    if is_total or (bold_first_col and c_i == 0):
                        st = self.styles["cell_smb"]
                    elif c_i in center_cols:
                        st = self.styles["cell_smc"]
                    else:
                        st = self.styles["cell_sm"]
                else:
                    if is_total and c_i in center_cols:
                        st = self.styles["cell_cb"]
                    elif is_total or (bold_first_col and c_i == 0):
                        st = self.styles["cell_b"]
                    elif c_i in center_cols:
                        st = self.styles["cell_c"]
                    else:
                        st = self.styles["cell"]
                styled_row.append(Paragraph(fmt_math(str(val)), st))
            data.append(styled_row)

        pad_v = 3.8 if compact else 4.5
        pad_h = 3.8 if compact else 5.0
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), ICE_BLUE),
            ("BACKGROUND", (0, 1), (-1, -1), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, GRID_GRAY),
            ("VALIGN", (0, 0), (-1, -1), valign),
            ("TOPPADDING", (0, 0), (-1, -1), pad_v),
            ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
            ("LEFTPADDING", (0, 0), (-1, -1), pad_h),
            ("RIGHTPADDING", (0, 0), (-1, -1), pad_h),
        ]))

        clean_title = fmt_math(title)
        cap_para = Paragraph(
            f'<font color="#0D4774"><b>Table {num}:</b></font> {clean_title}',
            self.styles["tbl_caption"],
        )
        cap_para._toc_meta = (
            "LOTEntry",
            0,
            f"{num}&nbsp;&nbsp;&nbsp;{clean_title}",
            self._next_key(f"tbl{num}"),
        )

        self.story.append(cap_para)
        self.story.append(tbl)
        if footnote:
            self.story.append(Paragraph(fmt_math(footnote), self.styles["footnote"]))
        else:
            self.story.append(Spacer(1, 8))
        return num


# ---------------------------------------------------------------------------
# Front Matter Builders (Page 1 Cover, Page 2 Project Insights, TOC/LOF/LOT, Abbr)
# ---------------------------------------------------------------------------
def build_cover_page(rb: ReportBuilder) -> None:
    """Page 1: Exact Pixel-Faithful Replica of Official DIU CSE Assignment Evaluation Sheet DOCX."""
    fn_reg, fn_bold = _register_topsheet_fonts()
    ts_blue = colors.HexColor("#DBE5F1")
    ts_rubric = colors.HexColor("#E6EEF5")
    ts_black = colors.black
    ts_w = 480.0  # Exact 9595 twips = 479.75pt from DOCX

    # Exact Word half-point sizes: sz=32 (16pt), sz=26 (13pt), sz=24 (12pt), sz=22 (11pt), sz=20 (10pt), sz=18 (9pt)
    st_uni = ParagraphStyle("TSUni", fontName=fn_bold, fontSize=16.0, leading=19.0, textColor=ts_black, alignment=TA_CENTER, spaceAfter=1)
    st_dept = ParagraphStyle("TSDept", fontName=fn_bold, fontSize=13.0, leading=15.5, textColor=ts_black, alignment=TA_CENTER, spaceAfter=1)
    st_sheet = ParagraphStyle("TSSheet", fontName=fn_bold, fontSize=16.0, leading=19.0, textColor=ts_black, alignment=TA_CENTER, spaceBefore=8, spaceAfter=2)
    st_sub = ParagraphStyle("TSSub", fontName=fn_reg, fontSize=9.0, leading=11.5, textColor=ts_black, alignment=TA_CENTER, spaceAfter=10)
    st_cell = ParagraphStyle("TSCell", fontName=fn_reg, fontSize=11.5, leading=14.0, textColor=ts_black, alignment=TA_LEFT)
    st_cell_c = ParagraphStyle("TSCellC", fontName=fn_reg, fontSize=11.5, leading=14.0, textColor=ts_black, alignment=TA_CENTER)
    st_hdr_c = ParagraphStyle("TSHdrC", fontName=fn_bold, fontSize=12.0, leading=14.5, textColor=ts_black, alignment=TA_CENTER)
    st_rub_h = ParagraphStyle("TSRubH", fontName=fn_bold, fontSize=9.5, leading=11.2, textColor=ts_black, alignment=TA_CENTER)
    st_rub_c = ParagraphStyle("TSRubC", fontName=fn_reg, fontSize=10.5, leading=13.0, textColor=ts_black, alignment=TA_CENTER)
    st_sec_h = ParagraphStyle("TSSecH", fontName=fn_bold, fontSize=10.0, leading=13.0, textColor=ts_black, alignment=TA_LEFT, spaceBefore=7, spaceAfter=4)
    st_note = ParagraphStyle("TSNote", fontName=fn_reg, fontSize=9.8, leading=13.0, textColor=ts_black, alignment=TA_JUSTIFY, spaceBefore=6, spaceAfter=14)
    st_sig = ParagraphStyle("TSSig", fontName=fn_bold, fontSize=12.0, leading=15.0, textColor=ts_black, alignment=TA_LEFT)

    # Top centered DIU crest logo (exact 679,725 EMU = 53.5pt x 53.5pt from DOCX)
    topsheet_logo = DIU_LOGO_PATH.parent / "diu_topsheet_logo.png"
    logo_file = topsheet_logo if topsheet_logo.exists() else DIU_LOGO_PATH
    if logo_file.exists():
        logo = Image(str(logo_file), width=53.5, height=53.5)
        logo.hAlign = "CENTER"
        rb.story.append(logo)
        rb.story.append(Spacer(1, 4))

    rb.story.append(Paragraph(UNIVERSITY_NAME, st_uni))
    rb.story.append(Paragraph(DEPARTMENT_NAME, st_dept))
    rb.story.append(Paragraph("Faculty of Science and Information Technology", st_dept))
    rb.story.append(Paragraph("ASSIGNMENT EVALUATION SHEET", st_sheet))
    rb.story.append(Paragraph("Group Assessment - Individual Student Rubric-wise Marks", st_sub))

    # Table 1: Course & Topic info (exact 9595 twips = 480pt, #DBE5F1 fill, 12pt Calibri Regular labels)
    t1_data = [
        [
            Paragraph("Course Code: CSE432", st_cell),
            Paragraph("Course Title: Natural Language Processing", st_cell),
        ],
        [
            Paragraph(f"Semester: {SEMESTER_LABEL}", st_cell),
            Paragraph(f"Section: {SECTION_LABEL}", st_cell),
        ],
        [
            Paragraph(f"Topic/Title: {PROJECT_TITLE}", st_cell),
            "",
        ],
    ]
    t1 = Table(t1_data, colWidths=[ts_w * 0.50, ts_w * 0.50])
    t1.setStyle(TableStyle([
        ("SPAN", (0, 2), (1, 2)),
        ("BACKGROUND", (0, 0), (-1, -1), ts_blue),
        ("GRID", (0, 0), (-1, -1), 0.5, ts_black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.4),
    ]))
    rb.story.append(t1)
    rb.story.append(Spacer(1, 7))

    # Table 2: Submitted To (exact 7860 twips = 393pt centered, transparent data rows over CSE watermark)
    t2_w = 393.0
    t2_data = [
        [Paragraph("Submitted To", st_hdr_c), ""],
        [Paragraph("Teacher Name:", st_cell), Paragraph(INSTRUCTOR_NAME, st_cell)],
        [Paragraph("Designation:", st_cell), Paragraph(INSTRUCTOR_DESIGNATION, st_cell)],
    ]
    t2 = Table(t2_data, colWidths=[130.0, 263.0])
    t2.hAlign = "CENTER"
    t2.setStyle(TableStyle([
        ("SPAN", (0, 0), (1, 0)),
        ("BACKGROUND", (0, 0), (-1, 0), ts_blue),
        ("GRID", (0, 0), (-1, -1), 0.5, ts_black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.4),
    ]))
    rb.story.append(t2)
    rb.story.append(Spacer(1, 7))

    # Table 3: Submitted By (exact 7845 twips = 392.25pt centered, transparent rows over CSE watermark)
    t3_data = [
        [Paragraph("Submitted By", st_hdr_c), "", ""],
        [Paragraph("SL", st_hdr_c), Paragraph("ID", st_hdr_c), Paragraph("Name", st_hdr_c)],
    ]
    for idx_m, m in enumerate(TEAM_MEMBERS, start=1):
        t3_data.append([
            Paragraph(str(idx_m), st_cell_c),
            Paragraph(m["student_id"], st_cell_c),
            Paragraph(m["name"], st_cell),
        ])
    t3 = Table(t3_data, colWidths=[28.6, 129.65, 234.0])
    t3.hAlign = "CENTER"
    t3.setStyle(TableStyle([
        ("SPAN", (0, 0), (2, 0)),
        ("BACKGROUND", (0, 0), (-1, 0), ts_blue),
        ("GRID", (0, 0), (-1, -1), 0.5, ts_black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.4),
    ]))
    rb.story.append(t3)

    # Table 4: Group Members Rubric-wise Marks (exact 9607 twips = 480pt, transparent data rows over watermark)
    rb.story.append(Paragraph("Group Members Rubric-wise Marks:", st_sec_h))
    raw_cols = [558, 1919, 1316, 1218, 1435, 1103, 936, 1122]
    total_raw = sum(raw_cols)
    rub_widths = [ts_w * (c / total_raw) for c in raw_cols]

    t4_data = [
        [
            Paragraph("Assessment Type", st_rub_h),
            "",
            Paragraph("Individual (1)", st_rub_h),
            Paragraph("Group Assessment(4)", st_rub_h),
            "",
            "",
            "",
            "",
        ],
        [
            Paragraph("SL", st_rub_h),
            Paragraph("Student ID", st_rub_h),
            Paragraph("Relevant<br/>Knowledge(1)", st_rub_h),
            Paragraph("Defining<br/>Problem<br/>Statement(1)", st_rub_h),
            Paragraph("Use of<br/>Appropriate<br/>Method /<br/>Formula(2)", st_rub_h),
            Paragraph("Findings/<br/>Solution(1)", st_rub_h),
            Paragraph("Total(5)", st_rub_h),
            Paragraph("Remarks", st_rub_h),
        ],
    ]
    for idx_m, m in enumerate(TEAM_MEMBERS, start=1):
        t4_data.append([
            Paragraph(str(idx_m), st_rub_c),
            Paragraph(m["student_id"], st_rub_c),
            "", "", "", "", "", "",
        ])

    t4 = Table(t4_data, colWidths=rub_widths, rowHeights=[17, 48, 20, 20, 20, 20, 20])
    t4.setStyle(TableStyle([
        ("SPAN", (0, 0), (1, 0)),
        ("SPAN", (3, 0), (5, 0)),
        ("BACKGROUND", (0, 0), (-1, 1), ts_rubric),
        ("GRID", (0, 0), (-1, -1), 0.5, ts_black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    rb.story.append(t4)

    rb.story.append(Paragraph(
        "<b>Assessment Note</b>: Relevant Knowledge (1 mark) will be assessed individually through "
        "questions on each student's contribution and understanding. The remaining criteria (4 marks) "
        "will be assessed as a group.",
        st_note,
    ))
    rb.story.append(Paragraph("Course Teacher Signature with Date: __________________", st_sig))

    rb.story.append(NextPageTemplate("Body"))
    rb.story.append(PageBreak())


def build_project_insights_page(rb: ReportBuilder) -> None:
    """Page 2: Official DIU Project Insights checkbox & stack table replicating ref_p02.png."""
    s = rb.styles
    rb.story.append(Paragraph("Project Insights:", s["cov_sec"]))

    thematic_areas = [
        ("Artificial Intelligence and Machine Learning", True),
        ("Deep Learning", True),
        ("Health Informatics", False),
        ("Cybersecurity", True),
        ("Software Engineering and Development", True),
        ("Blockchain Technology", False),
        ("Internet of Things (IoT)", False),
        ("Computer Networks", False),
        ("Computer Vision", False),
        ("Natural Language Processing (NLP)", True),
        ("Robotics", False),
        ("Game Development", False),
        ("Cloud Computing", False),
        ("Image Processing", False),
    ]

    left_thematic = Paragraph(
        "<b>Thematic Area(s):</b><br/><font size='8.8'>[Selected areas marked]</font>",
        ParagraphStyle("ThLbl", parent=s["cov_val"], alignment=TA_CENTER, leading=13),
    )

    rows = []
    for idx, (label, is_checked) in enumerate(thematic_areas):
        rows.append([
            left_thematic if idx == 0 else "",
            Paragraph(label, s["cov_val"]),
            CheckboxFlowable(checked=is_checked, size=9.0),
        ])

    # Row 14: Others (spans cols 1..2)
    rows.append([
        "",
        Paragraph(
            "<b>Others (please specify):</b> Explainable AI (XAI), Automated CVE Vulnerability Triage",
            s["cov_val"],
        ),
        "",
    ])

    # Row 15: Software packages, tools, and programming languages
    stack_html = (
        "<b>Languages &amp; Data Formats:</b> Python 3.14.6, Parquet, JSON, CSV, HTML/CSS.<br/>"
        "<b>NLP, Deep Learning &amp; Transformers:</b> PyTorch (2.15.0+cpu), Hugging Face "
        "Transformers (5.27.0: " + code_inline("all-MiniLM-L6-v2") + "), NLTK (3.10.4).<br/>"
        "<b>Classical ML, Boosting &amp; Optimization:</b> Scikit-Learn (1.9.1), LightGBM (4.7.0), "
        "Optuna (5.1.0), imbalanced-learn (SMOTE).<br/>"
        "<b>Explainable AI, App &amp; Reporting:</b> SHAP (0.54.1), LIME (0.2.0.1), Streamlit "
        "(1.68.0), Plotly, Matplotlib/Seaborn, ReportLab (5.1.3).<br/>"
        "<b>Platform &amp; Tooling:</b> Windows 11 Local CPU Workstation (Intel Core i5-1135G7 "
        "4C/8T, 8 GB RAM), Git / GitHub."
    )
    rows.append([
        Paragraph("Software packages, tools, and programming languages", s["cov_lbl"]),
        Paragraph(stack_html, ParagraphStyle("StackVal", parent=s["cov_val"], leading=13.8)),
        "",
    ])

    insights_tbl = Table(rows, colWidths=[1.65 * inch, 4.70 * inch, 0.55 * inch])
    insights_tbl.setStyle(TableStyle([
        ("SPAN", (0, 0), (0, 14)),
        ("SPAN", (1, 14), (2, 14)),
        ("SPAN", (1, 15), (2, 15)),
        ("BACKGROUND", (0, 0), (0, -1), ICE_BLUE),
        ("BACKGROUND", (1, 0), (-1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID_GRAY),
        ("VALIGN", (0, 0), (0, 14), "MIDDLE"),
        ("VALIGN", (1, 0), (2, 14), "MIDDLE"),
        ("VALIGN", (0, 15), (-1, 15), "TOP"),
        ("ALIGN", (2, 0), (2, 13), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, 13), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, 13), 4.0),
        ("TOPPADDING", (0, 14), (-1, 15), 6.5),
        ("BOTTOMPADDING", (0, 14), (-1, 15), 6.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))

    rb.story.append(insights_tbl)
    rb.story.append(Paragraph(
        "* All experiments, feature pipelines, neural/transformer runs, Optuna Bayesian trials, "
        "XAI audits, and live Streamlit CPU latency measurements were executed deterministically "
        "inside an isolated Python 3.14.6 virtual environment (global seed = 42).",
        s["footnote"],
    ))

    # Prominent Project Links & Live Web Application box right on Page 2 for easy instructor access
    rb.story.append(Spacer(1, 10))
    rb.story.append(Paragraph("Live Web Application &amp; Project Links:", s["cov_sec"]))
    links_rows = [
        [
            Paragraph("Live Web App (Streamlit)", s["cov_lbl"]),
            Paragraph(
                f'<a href="{LIVE_APP_URL}" color="#0D4774"><b>{LIVE_APP_URL}</b></a>',
                s["cov_val"],
            ),
        ],
        [
            Paragraph("GitHub Repository", s["cov_lbl"]),
            Paragraph(
                f'<a href="{REPO_URL}" color="#0D4774"><b>{REPO_URL}</b></a>',
                s["cov_val"],
            ),
        ],
        [
            Paragraph("Dataset Source (NVD 2025)", s["cov_lbl"]),
            Paragraph(
                f'<a href="{HF_DATASET_URL}" color="#0D4774">{HF_DATASET_URL}</a>',
                s["cov_val"],
            ),
        ],
    ]
    links_tbl = Table(links_rows, colWidths=[1.85 * inch, CONTENT_W - 1.85 * inch])
    links_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), ICE_BLUE),
        ("BACKGROUND", (1, 0), (1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    rb.story.append(links_tbl)
    rb.story.append(PageBreak())


def build_front_matter_lists(rb: ReportBuilder) -> None:
    """Pages 3+: 2-pass Contents, List of Figures, List of Tables, and List of Abbreviations."""
    s = rb.styles
    toc_tbl_style = TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.0),
    ])

    # 1. Contents
    rb.unnumbered_heading("Contents", register_toc=False, top_of_page=True)
    toc = DIUTableOfContents(
        notifyKind="TOCEntry",
        dotsMinLevel=1,
        levelStyles=[s["toc_l0"], s["toc_l1"]],
        tableStyle=toc_tbl_style,
    )
    rb.story.append(toc)
    rb.story.append(PageBreak())

    # 2. List of Figures
    rb.unnumbered_heading("List of Figures", register_toc=False, top_of_page=True)
    lof = DIUTableOfContents(
        notifyKind="LOFEntry",
        dotsMinLevel=0,
        levelStyles=[s["lof_l0"]],
        tableStyle=toc_tbl_style,
    )
    rb.story.append(lof)
    rb.story.append(PageBreak())

    # 3. List of Tables
    rb.unnumbered_heading("List of Tables", register_toc=False, top_of_page=True)
    lot = DIUTableOfContents(
        notifyKind="LOTEntry",
        dotsMinLevel=0,
        levelStyles=[s["lof_l0"]],
        tableStyle=toc_tbl_style,
    )
    rb.story.append(lot)
    rb.story.append(PageBreak())

    # 4. List of Abbreviations (registered in Contents at Level 0, matching ref_p04 & ref_p08)
    rb.unnumbered_heading("List of Abbreviations", register_toc=True, top_of_page=True)
    abbr_rows = [
        ["API", "Application Programming Interface (e.g., NIST NVD REST API v2.0)"],
        ["BERT", "Bidirectional Encoder Representations from Transformers"],
        ["BiLSTM", "Bidirectional Long Short-Term Memory Recurrent Neural Network"],
        ["BoW", "Bag-of-Words Unigram Count Text Representation"],
        ["CNA", "CVE Numbering Authority (authorized vulnerability disclosure issuer)"],
        ["CNN", "Convolutional Neural Network (1D-CNN / TextCNN for n-gram feature extraction)"],
        ["CVE", "Common Vulnerabilities and Exposures (standardized vulnerability identifier)"],
        ["CVSS", "Common Vulnerability Scoring System (v3.1 qualitative severity tiers 0.1–10.0)"],
        ["CWE", "Common Weakness Enumeration (software weakness root-cause taxonomy)"],
        ["DIU", "Daffodil International University (Department of Computer Science and Engineering)"],
        ["EDA", "Exploratory Data Analysis"],
        ["F1", "Harmonic Mean of Precision and Recall (Macro-F1 weights all four classes equally)"],
        ["FIRST", "Forum of Incident Response and Security Teams (CVSS v3.1 standards body)"],
        ["LIME", "Local Interpretable Model-Agnostic Explanations"],
        ["LightGBM", "Light Gradient Boosting Machine (leaf-wise histogram GBDT framework)"],
        ["NLP", "Natural Language Processing"],
        ["NVD", "National Vulnerability Database (maintained by NIST)"],
        ["OvR", "One-vs-Rest Multi-Class Evaluation Strategy"],
        ["RCE", "Remote Code Execution (critical arbitrary code execution vulnerability class)"],
        ["ROC-AUC", "Area Under the Receiver Operating Characteristic Curve"],
        ["SHAP", "SHapley Additive exPlanations (game-theoretic LinearSHAP and TreeSHAP)"],
        ["SMOTE", "Synthetic Minority Over-Sampling Technique"],
        ["SOC", "Security Operations Center"],
        ["SQLi", "Structured Query Language Injection (CWE-89)"],
        ["TF-IDF", "Term Frequency–Inverse Document Frequency (sublinear 1–2g and 1–3g weighting)"],
        ["XAI", "Explainable Artificial Intelligence"],
        ["XSS", "Cross-Site Scripting (Stored, Reflected, and DOM-Based; CWE-79)"],
    ]
    abbr_data = [
        [
            Paragraph("Abbreviation / Symbol", s["cell_h"]),
            Paragraph("Full Form and Operational Meaning", s["cell_h"]),
        ]
    ] + [
        [Paragraph(f"<b>{k}</b>", s["cell"]), Paragraph(v, s["cell"])]
        for k, v in abbr_rows
    ]
    abbr_tbl = Table(abbr_data, colWidths=[1.55 * inch, 5.35 * inch], repeatRows=1)
    abbr_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), ICE_BLUE),
        ("BACKGROUND", (0, 1), (-1, -1), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, GRID_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    rb.story.append(abbr_tbl)
    rb.story.append(PageBreak())


# ---------------------------------------------------------------------------
# Main Report Assembly (All 17 Mandatory CSE432 Sections)
# ---------------------------------------------------------------------------
def build_report() -> None:
    ensure_directories()
    styles = make_styles()

    # Load all authentic experimental JSON & CSV logs
    ds = json.loads((RESULTS_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    eda = json.loads((RESULTS_DIR / "eda_stats.json").read_text(encoding="utf-8"))
    sl = json.loads((RESULTS_DIR / "stem_vs_lemma.json").read_text(encoding="utf-8"))
    imb = json.loads((RESULTS_DIR / "imbalance_study.json").read_text(encoding="utf-8"))
    fe = json.loads((RESULTS_DIR / "feature_ablation.json").read_text(encoding="utf-8"))
    tune = json.loads((RESULTS_DIR / "tuning_comparison.json").read_text(encoding="utf-8"))
    err = json.loads((RESULTS_DIR / "error_analysis.json").read_text(encoding="utf-8"))
    lb = pd.read_csv(RESULTS_DIR / "master_leaderboard.csv")

    rb = ReportBuilder(styles)

    # Front Matter: Cover Page (Section 1 of Guidelines) + DIU Insights + TOC/LOF/LOT/Abbr
    build_cover_page(rb)
    build_project_insights_page(rb)
    build_front_matter_lists(rb)

    # =======================================================================
    # 1. ABSTRACT
    # =======================================================================
    rb.section_heading(1, "Abstract", top_of_page=True)
    rb.body(
        "The exponential rise in publicly disclosed software vulnerabilities—exceeding 30,000 Common "
        "Vulnerabilities and Exposures (CVEs) annually—has created severe triage backlogs in the "
        "National Vulnerability Database (NVD), leaving Security Operations Centers (SOCs) exposed "
        "while awaiting manual Common Vulnerability Scoring System (CVSS) ratings. This project "
        "presents <b>VulnGuard NLP</b>, a complete end-to-end Natural Language Processing system "
        "that automatically classifies raw English vulnerability advisory descriptions into the "
        "four official CVSS v3.x qualitative severity tiers (<b>LOW</b>, <b>MEDIUM</b>, <b>HIGH</b>, "
        "and <b>CRITICAL</b>) while providing transparent word-level explanations."
    )
    rb.body(
        f"Starting from {ds['raw_total_rows']:,} historical NVD records (1999–2025), we establish "
        f"a principled, leakage-free 2025 CVSS v3.x benchmark corpus of <b>{fe['final_unique_rows']:,} "
        f"unique vulnerabilities</b> spanning {ds['unique_cwe_count']} Common Weakness Enumeration "
        f"(CWE) categories with a natural {ds['imbalance_ratio']}× class imbalance. We conduct "
        "thorough exploratory analytics, evaluate security-aware preprocessing and four "
        "class-imbalance remedies (boosting minority LOW-class recall by 3.4× from 15.4% to 52.3%), "
        "and benchmark five feature representations—Bag-of-Words, sublinear TF-IDF (1–2g), "
        "20 CVSS-aligned cybersecurity domain features, 100-dimensional Skip-Gram Word2Vec "
        "embeddings trained in-domain, and 384-dimensional contextual MiniLM-BERT embeddings."
    )
    rb.body(
        "We systematically develop and evaluate <b>10 distinct NLP models across 7 algorithm "
        "families</b> (Linear Models, Probabilistic/Bayesian, Tree-Based, Ensemble/Boosting, "
        "Multi-Kernel 1D-CNN, 2-Layer BiLSTM with Additive Self-Attention, and Fine-Tuned BERT "
        "Transformer) alongside a 5-family Soft-Voting Meta-Ensemble. Hyperparameter optimization "
        "across four architectures using GridSearchCV, RandomizedSearchCV, Optuna Bayesian "
        "Optimization, and structured neural search improves held-out Test Macro-F1 by up to "
        "<b>+4.48 points</b>. On the held-out test split (<i>n</i> = 1,758), <b>Tuned Random "
        "Forest</b> achieves the top single-model score (<b>0.6691 Macro-F1</b>, <b>73.21% "
        "Accuracy</b>, <b>0.9001 Macro ROC-AUC</b>), while our <b>Hybrid Multi-Family Ensemble</b> "
        "achieves peak <b>0.9029 Macro ROC-AUC</b> and <b>0.5397 minority LOW F1</b>. Crucially, "
        "<b>84.93%</b> of all errors fall strictly between adjacent CVSS tiers, with <b>0.0%</b> "
        "of CRITICAL flaws misclassified as LOW by Tuned LightGBM and TextCNN. Four Explainable AI "
        "methods (LIME, LinearSHAP, TreeSHAP, and BiLSTM/BERT attention saliency) confirm alignment "
        "with FIRST CVSS v3.1 rules while surfacing CNA template-wording bias. Finally, we deploy "
        "all models in an interactive five-view <b>Fluent Streamlit</b> web application delivering "
        "real-time single-CVE and bulk CSV triage with live explainability."
    )
    rb.story.append(Paragraph(
        "<b>Keywords:</b> Natural Language Processing, Cybersecurity, CVE Severity Classification, "
        "CVSS v3.1, Multi-Class Text Classification, Deep Learning, TextCNN, BiLSTM-Attention, "
        "BERT Fine-Tuning, Explainable AI, LIME, SHAP, Streamlit.",
        styles["keywords"],
    ))

    # =======================================================================
    # 2. INTRODUCTION
    # =======================================================================
    rb.section_heading(2, "Introduction")
    rb.subsection_heading("2.1", "Background & Real-World Motivation")
    rb.body(
        "Modern digital infrastructure relies on millions of open-source and proprietary software "
        "components. Whenever a security flaw is discovered, it is assigned a Common Vulnerabilities "
        "and Exposures (CVE) identifier and published with a concise natural-language advisory "
        "describing the affected software, attack vector, authentication prerequisites, and technical "
        "impact [1]. Downstream enterprise vulnerability management depends heavily on the NIST "
        "National Vulnerability Database (NVD), where human analysts map each textual advisory to "
        "a standardized Common Vulnerability Scoring System (CVSS v3.1) base score ranging from "
        "0.1 to 10.0 and corresponding severity ratings: <b>LOW (0.1–3.9)</b>, <b>MEDIUM "
        "(4.0–6.9)</b>, <b>HIGH (7.0–8.9)</b>, and <b>CRITICAL (9.0–10.0)</b> [2]."
    )
    rb.body(
        "However, vulnerability disclosure volume has severely outpaced manual triage capacity. "
        "Since 2024, NVD has experienced sustained enrichment delays in which thousands of published "
        "CVEs remain unanalyzed for days or weeks. During this window of exposure, threat actors "
        "weaponize newly disclosed flaws within hours while defenders lack reliable severity labels "
        "to prioritize remediation. Because every newly published CVE immediately includes an "
        "English textual description, automated Natural Language Processing (NLP) provides a "
        "high-leverage mechanism to estimate severity instantaneously upon disclosure."
    )

    rb.subsection_heading("2.2", "Problem Definition & Expected Outputs")
    rb.body(
        "We formulate automated CVE vulnerability triage as a <b>4-Class Supervised Multi-Class "
        "Text Classification</b> problem. Given an unstructured English CVE disclosure text "
        "<i>x</i>, a learned scoring pipeline estimates <i>f(x)</i> → (<i>y</i><sub rise='2.0' size='7.2'>pred</sub>, "
        "<i>p</i>, <i>E</i>), producing three operational outputs:"
    )
    for b in [
        "<b>Predicted Qualitative Severity (<i>y</i><sub rise='2.0' size='7.2'>pred</sub> ∈ {LOW, MEDIUM, HIGH, CRITICAL}):</b> Directly actionable triage tier aligned with official FIRST CVSS v3.1 score thresholds.",
        "<b>Calibrated Class Probabilities (<i>p</i> ∈ [0, 1]<super rise='3.2' size='7.2'>4</super>):</b> Risk-ranking probabilities allowing SOC analysts to inspect confidence and prioritize top CRITICAL candidates first.",
        "<b>Explainable Attribution (<i>E</i>):</b> Token-level LIME, LinearSHAP, TreeSHAP, and neural attention attributions plus detected attack-vector cues so analysts can audit <i>why</i> an alert was escalated.",
    ]:
        rb.bullet(b)

    rb.subsection_heading("2.3", "Project Objectives")
    for b in [
        "Construct a clean, temporally coherent, leakage-free 2025 NVD CVSS v3.x benchmark corpus with deterministic label verification and documented data auditing.",
        "Perform exhaustive Exploratory Data Analysis covering class imbalance, CVSS score modality, sequence length profiles, word clouds, n-grams, stopword density, term co-occurrence topology, and CWE risk mappings.",
        "Design security-aware text preprocessing, controlled stemming versus lemmatization validation, class-imbalance remedies, and five complementary NLP feature representations verified via 7-way ablation.",
        "Develop, tune, and benchmark 10 distinct models across 7 algorithm families—spanning classical ML, tree ensembles, TextCNN, BiLSTM-Attention, and Fine-Tuned BERT—alongside a 5-family Meta-Ensemble on realistic CPU hardware (Intel Core i5, 8 GB RAM).",
        "Audit model trustworthiness with four XAI methods (LIME, LinearSHAP, TreeSHAP, and Neural Attention) and deploy a verified interactive five-view Fluent Streamlit SOC triage application.",
    ]:
        rb.bullet(b)

    # =======================================================================
    # 3. LITERATURE REVIEW / RELATED WORK
    # =======================================================================
    rb.section_heading(3, "Literature Review / Related Work")
    rb.subsection_heading("3.1", "Automated CVE Severity Prediction")
    rb.body(
        "Automated vulnerability scoring from unstructured security advisories sits at the "
        "intersection of cybersecurity informatics and applied NLP. Early foundational work by "
        "Bozorgi et al. [3] and Spanos et al. [4] demonstrated that Bag-of-Words and TF-IDF "
        "representations extracted from NVD descriptions—paired with Support Vector Machines (SVM), "
        "Logistic Regression, and Decision Trees—accurately predict qualitative vulnerability "
        "severity and exploitability. Sahin and Tosun [5] replicated and expanded these findings, "
        "showing that tree-based ensembles such as Random Forests and Gradient Boosted Decision "
        "Trees (LightGBM [11]) capture non-linear interactions between attack-vector keywords "
        "and weakness patterns."
    )

    rb.subsection_heading("3.2", "Classical, Neural & Transformer Text Classification")
    rb.body(
        "With the rise of distributed word embeddings such as Skip-Gram Word2Vec [7], researchers "
        "introduced deep sequence architectures to cybersecurity text. Kim [8] established "
        "multi-kernel 1D Convolutional Neural Networks (TextCNN) for sentence classification, "
        "directly motivating Han et al. [6] to combine Word2Vec and CNNs for NVD severity "
        "prediction via local n-gram signatures (e.g., <i>'arbitrary code execution'</i>, "
        "<i>'stack-based buffer overflow'</i>). Recurrent models such as Bidirectional LSTMs "
        "augmented with additive self-attention (Bahdanau et al. [9]; Yang et al. [10]) improved "
        "multi-sentence dependency tracking while exposing token-level attention weights. "
        "Subsequently, Pretrained Transformers such as BERT [12] and compact distilled variants "
        "like MiniLM [13] enabled contextual transfer learning for vulnerability triage and "
        "CVSS metric estimation (Kuehn et al. [14]; Shahid and Debar [15])."
    )

    rb.subsection_heading("3.3", "Class Imbalance & Explainable Cybersecurity NLP")
    rb.body(
        "Real-world NVD feeds exhibit pronounced class skew—LOW vulnerabilities represent under "
        "4% of disclosures—meaning naïve models maximizing raw accuracy systematically neglect "
        "minority tiers unless augmented by cost-sensitive weighting or synthetic oversampling "
        "such as SMOTE [16]. Moreover, operational SOC deployment demands transparent evidence "
        "rather than opaque confidence scores: local perturbation explanations (LIME [17]), "
        "game-theoretic Shapley attributions (SHAP [18, 19]), and neural attention visualization "
        "are increasingly recognized as essential safeguards for verifying whether security models "
        "rely on genuine technical root causes or spurious vendor-template phrasing."
    )

    rb.subsection_heading("3.4", "Research Gap Synthesis")
    rb.body(
        "Synthesizing prior studies reveals three practical gaps directly addressed by VulnGuard "
        "NLP: (1) <b>Imbalance-Blind Evaluation</b>, where prior benchmarks emphasize accuracy over "
        "Macro-F1 and minority LOW/CRITICAL recall; (2) <b>Missing CPU Compute Parity</b>, leaving "
        "practitioners without rigorous head-to-head evidence comparing domain-engineered classical "
        "models, compact 1D-CNNs, BiLSTM-Attention, and fine-tuned Transformers under realistic "
        "local CPU budgets; and (3) <b>Single-Method or Absent XAI</b>, whereas combining LIME, "
        "LinearSHAP, TreeSHAP, and neural attention uniquely uncovers both CVSS-aligned technical "
        "reasoning and subtle CNA boilerplate shortcuts."
    )

    # =======================================================================
    # 4. DATASET DESCRIPTION
    # =======================================================================
    rb.section_heading(4, "Dataset Description")
    rb.body(
        f"We utilize the publicly available real-world <b>NVD CVE and CWE Dataset (1999–2025)</b> "
        f"hosted on Hugging Face Datasets (<font color='#0D4774'>{HF_DATASET_URL}</font>) [20], "
        f"curated directly from official NIST National Vulnerability Database feeds [1]. The raw "
        f"archive comprises <b>{ds['raw_total_rows']:,}</b> vulnerability records spanning 27 years "
        "across 8 raw columns. To guarantee schema integrity, label consistency, and zero arbitrary "
        "random subsampling, we conducted a forensic audit and enforced three principled filtering rules:"
    )
    for b in [
        f"<b>CVSS v3.x Schema Consistency &amp; 98.54% Audit:</b> Out of {ds['raw_total_rows']:,} raw entries, 76,036 lacked a numeric CVSS v3 base score (predominantly legacy CVSS v2-only entries without a CRITICAL tier). Auditing all {ds['all_years_valid_cvss3_rows']:,} valid CVSS v3 records confirmed <b>{ds['cvss3_severity_match_rate_pct']}%</b> exact agreement between the raw SEVERITY string and numeric CVSS-V3 (the remaining 1.46% reflected CVSS v4/v2 overrides). Targets were deterministically mapped from numeric CVSS-V3 using official FIRST CVSS v3.1 cutoffs (0.1–3.9 LOW, 4.0–6.9 MEDIUM, 7.0–8.9 HIGH, 9.0–10.0 CRITICAL) for 100% label integrity.",
        "<b>Placeholder &amp; Rejected Entry Removal:</b> Excluded reserved/rejected NVD stubs ('** REJECT **', '** RESERVED **', 'Rejected reason:') and degenerate descriptions shorter than 20 characters.",
        f"<b>Complete 2025 Temporal Cohort:</b> Retained 100% of all valid 2025 CVSS v3 vulnerabilities (<b>{ds['filtered_rows']:,} records</b> across <b>{ds['unique_cwe_count']} distinct CWE categories</b>, 1.42 MB Parquet). Selecting one complete modern calendar year eliminates arbitrary downsampling, captures contemporary 2025 attack surfaces (WordPress/web XSS, PHP/API SQLi, memory corruption), and enables exhaustive 10-model training and tuning on local 8 GB RAM CPU hardware.",
    ]:
        rb.bullet(b)

    rb.add_table(
        "Filtered Working Dataset Schema (data/cve_cvss3_clean.parquet, N = 12,137).",
        ["Column Name", "Data Type", "Missing", "Description & Role in Pipeline"],
        [
            [code_inline("cve_id"), "string", "0", "Unique NIST CVE identifier (e.g., CVE-2025-0014); metadata &amp; error tracing."],
            [code_inline("year"), "int64", "0", "Publication year extracted from cve_id (complete 2025 temporal cohort)."],
            [code_inline("description"), "string", "0", "Primary unstructured English vulnerability disclosure text (NLP input)."],
            [code_inline("cvss_v3"), "float64", "0", "Numeric FIRST CVSS v3.x base score (0.1–10.0) verifying ground-truth tiers."],
            [code_inline("severity"), "string", "0", "Qualitative 4-class target label: LOW, MEDIUM, HIGH, CRITICAL."],
            [code_inline("label"), "int64", "0", "Integer target encoding (LOW = 0, MEDIUM = 1, HIGH = 2, CRITICAL = 3)."],
            [code_inline("cwe_id"), "string", "0", "Common Weakness Enumeration tag (379 unique CWEs; EDA audit only, strictly excluded from text model inputs to prevent label leakage)."],
        ],
        [1.15 * inch, 0.72 * inch, 0.63 * inch, 4.40 * inch],
        center_cols={1, 2},
        valign="TOP",
    )

    rb.add_table(
        "Class distribution of the 2025 CVSS v3.x corpus before and after leakage-free deduplication.",
        ["Severity Class", "CVSS v3.1 Cutoff", "Raw 2025 Count", "Raw Share (%)", "Deduplicated Count", "Mean Word Len"],
        [
            [
                "LOW", "0.1 – 3.9",
                f"{ds['filtered_class_counts']['LOW']:,}",
                f"{ds['filtered_class_percentages']['LOW']:.2f}%",
                f"{fe['split_class_counts']['train']['LOW'] + fe['split_class_counts']['val']['LOW'] + fe['split_class_counts']['test']['LOW']:,}",
                f"{eda['class_breakdown']['LOW']['word_mean']:.1f}",
            ],
            [
                "MEDIUM", "4.0 – 6.9",
                f"{ds['filtered_class_counts']['MEDIUM']:,}",
                f"{ds['filtered_class_percentages']['MEDIUM']:.2f}%",
                f"{fe['split_class_counts']['train']['MEDIUM'] + fe['split_class_counts']['val']['MEDIUM'] + fe['split_class_counts']['test']['MEDIUM']:,}",
                f"{eda['class_breakdown']['MEDIUM']['word_mean']:.1f}",
            ],
            [
                "HIGH", "7.0 – 8.9",
                f"{ds['filtered_class_counts']['HIGH']:,}",
                f"{ds['filtered_class_percentages']['HIGH']:.2f}%",
                f"{fe['split_class_counts']['train']['HIGH'] + fe['split_class_counts']['val']['HIGH'] + fe['split_class_counts']['test']['HIGH']:,}",
                f"{eda['class_breakdown']['HIGH']['word_mean']:.1f}",
            ],
            [
                "CRITICAL", "9.0 – 10.0",
                f"{ds['filtered_class_counts']['CRITICAL']:,}",
                f"{ds['filtered_class_percentages']['CRITICAL']:.2f}%",
                f"{fe['split_class_counts']['train']['CRITICAL'] + fe['split_class_counts']['val']['CRITICAL'] + fe['split_class_counts']['test']['CRITICAL']:,}",
                f"{eda['class_breakdown']['CRITICAL']['word_mean']:.1f}",
            ],
            [
                "TOTAL", "0.1 – 10.0",
                f"{ds['filtered_rows']:,}",
                "100.00%",
                f"{fe['final_unique_rows']:,}",
                f"{eda['overall_text_length']['word_mean']:.1f}",
            ],
        ],
        [1.12 * inch, 1.05 * inch, 1.18 * inch, 1.05 * inch, 1.38 * inch, 1.12 * inch],
        center_cols={1, 2, 3, 4, 5},
        bold_first_col=True,
        bold_last_row=True,
        footnote=(
            f"* Natural majority-to-minority imbalance ratio (MEDIUM : LOW) is {ds['imbalance_ratio']}×. "
            f"Removing {fe['duplicates_removed']} exact and case-normalized duplicate advisories prior to "
            "stratified splitting yields 11,720 unique CVEs with zero cross-partition text overlap."
        ),
    )

    # =======================================================================
    # 5. EXPLORATORY DATA ANALYSIS
    # =======================================================================
    rb.section_heading(5, "Exploratory Data Analysis")
    rb.body(
        f"Comprehensive Exploratory Data Analysis was executed across all {eda['total_samples']:,} "
        "2025 CVE records to characterize class skew, numeric CVSS modalities, sequence lengths, "
        "lexical diversity, stopword load, multi-word security phrases, term co-occurrence "
        "topology, and CWE weakness-to-severity distributions."
    )

    rb.subsection_heading("5.1", "Class Imbalance & CVSS Score Modality")
    rb.body(
        f"As illustrated in Figure 1, the corpus exhibits a pronounced <b>{ds['imbalance_ratio']}× "
        "imbalance</b> between MEDIUM (45.02%) and minority LOW (3.67%), with HIGH accounting for "
        "37.41% and CRITICAL for 13.90%. The numeric CVSS histogram exposes sharp discrete spikes "
        "at canonical CVSS v3.1 vector scores—specifically 5.3, 6.5 (authenticated/stored XSS), "
        "7.1–7.5 (reflected XSS, DoS, or high-impact local flaws), 8.8 (authenticated RCE/SQLi), "
        "and 9.8 (unauthenticated remote code execution or SQLi). Substantial probability mass lies "
        "directly adjacent to the 7.0 and 9.0 tier thresholds, foreshadowing boundary confusion "
        "between neighboring tiers."
    )
    rb.add_figure(
        FIGURES_DIR / "eda_01_class_distribution.png",
        "CVSS v3.x qualitative class distribution (left) and numeric base-score histogram with official FIRST severity cutoffs (right).",
    )

    rb.subsection_heading("5.2", "Sequence Length Profile")
    ol = eda["overall_text_length"]
    rb.body(
        f"CVE descriptions average <b>{ol['word_mean']} words</b> (median {ol['word_median']}, "
        f"SD {ol['word_std']}), with a 95th percentile of <b>{ol['word_p95']} words</b> and "
        f"<b>{ol['pct_within_max_seq_len_128']}%</b> fitting completely within 128 words (Figure 2). "
        f"This empirical length distribution justifies setting {code_inline('MAX_SEQ_LEN = 128')} "
        "for TextCNN and BiLSTM-Attention and 96 subwords for CPU BERT fine-tuning, eliminating "
        "quadratic attention overhead while preserving virtually complete advisory context."
    )
    rb.add_figure(
        FIGURES_DIR / "eda_02_text_length_distribution.png",
        "CVE description word-count histogram/KDE with 95th percentile and sequence-limit markers (left) and severity-wise length boxplots (right).",
    )

    rb.subsection_heading("5.3", "Word Clouds, N-Grams & Stopword Density")
    rb.body(
        "Severity-stratified word clouds (Figure 3) demonstrate coherent semantic separation prior "
        "to modeling. LOW advisories emphasize qualifiers such as <i>'problematic'</i>, "
        "<i>'complexity'</i>, and <i>'difficult'</i>; MEDIUM highlights <i>'Cross-Site Scripting'</i>, "
        "<i>'Stored XSS'</i>, and <i>'Missing Authorization'</i>; HIGH elevates <i>'Reflected XSS'</i>, "
        "<i>'Request Forgery'</i>, <i>'buffer overflow'</i>, and <i>'code execution'</i>; and "
        "CRITICAL concentrates on <i>'sql injection'</i>, <i>'launched remotely'</i>, "
        "<i>'unauthenticated attacker'</i>, and <i>'arbitrary code'</i>."
    )
    rb.add_figure(
        FIGURES_DIR / "eda_03_wordclouds_by_severity.png",
        "High-contrast severity-specific word clouds contrasting discriminative security vocabulary across LOW, MEDIUM, HIGH, and CRITICAL CVEs.",
        max_h=4.15 * inch,
    )

    vc = eda["vocabulary"]
    rb.body(
        f"Across the raw corpus, we observe <b>{vc['raw_total_tokens']:,} total tokens</b> and "
        f"<b>{vc['raw_vocab_size']:,} unique vocabulary terms</b> (Type-Token Ratio = {vc['raw_ttr']}). "
        f"Standard English stopwords (<i>'the'</i>, <i>'to'</i>, <i>'in'</i>, <i>'of'</i>, "
        f"<i>'this'</i>, <i>'and'</i>) account for <b>{vc['stopword_pct']}%</b> of all tokens "
        "(180,414 occurrences; Figure 5). Frequent bigrams and trigrams (Figure 4)—such as "
        "<i>'cross-site scripting'</i> (2,294), <i>'improper neutralization'</i> (1,997), "
        "<i>'exploit disclosed public'</i> (1,823), and <i>'allows stored xss'</i> (1,057)—confirm "
        "the strong discriminative value of multi-word n-gram TF-IDF and multi-kernel 1D-CNNs."
    )
    rb.add_figure(
        FIGURES_DIR / "eda_04_top_ngrams.png",
        "Top 15 most frequent unigrams, bigrams, and trigrams in the 2025 NVD CVE corpus after English stopword filtering.",
    )
    rb.add_figure(
        FIGURES_DIR / "eda_05_stopwords_and_vocab.png",
        "Top 15 English stopword frequencies (left) and total token versus unique vocabulary reduction after stopword filtering (right).",
    )

    rb.subsection_heading("5.4", "Co-occurrence Topology & CWE Risk Profiles")
    rb.body(
        "Window-5 term co-occurrence analysis (Figure 6) reveals two dense lexical communities: "
        "(1) a <i>Web Input Validation Cluster</i> (<i>cross-site</i>, <i>scripting</i>, <i>xss</i>, "
        "<i>neutralization</i>, <i>input</i>, <i>stored</i>) and (2) a <i>Remote Exploitation "
        "Cluster</i> (<i>exploit</i>, <i>disclosed</i>, <i>public</i>, <i>remotely</i>, "
        "<i>injection</i>, <i>manipulation</i>, <i>critical</i>, <i>code</i>). Cross-tabulating "
        "the top 15 CWEs (Figure 7) highlights stark risk stratification: <b>CWE-74 (Injection)</b> "
        "is 56.4% CRITICAL, <b>CWE-89 (SQL Injection)</b> is 85.8% HIGH/CRITICAL, <b>CWE-98 "
        "(PHP File Inclusion)</b> is 91.8% HIGH, and <b>CWE-416 (Use-After-Free)</b> is 86.4% HIGH, "
        "whereas <b>CWE-476 (NULL Pointer Dereference)</b> is 85.1% MEDIUM and 0.0% CRITICAL."
    )
    rb.add_figure(
        FIGURES_DIR / "eda_06_cooccurrence_network.png",
        "Window-5 cybersecurity term co-occurrence heatmap (left) and force-directed co-occurrence network graph (right).",
    )
    rb.add_figure(
        FIGURES_DIR / "eda_07_cwe_severity_heatmap.png",
        "Row-normalized CVSS v3.x severity distribution across the top 15 Common Weakness Enumeration (CWE) categories in 2025.",
        max_h=4.15 * inch,
    )

    # =======================================================================
    # 6. DATA PREPROCESSING
    # =======================================================================
    rb.section_heading(6, "Data Preprocessing")
    rb.subsection_heading("6.1", "Leakage-Free Deduplication & Security-Aware Normalization")
    rb.body(
        f"To enforce zero train–test data leakage while preserving cybersecurity semantics, our "
        f"preprocessing pipeline executes in deterministic stages implemented in "
        f"{code_inline('src/text_utils.py')} and {code_inline('src/03_preprocess_features.py')}:"
    )
    for b in [
        f"<b>Leakage-Free Deduplication:</b> Removed <b>{fe['duplicates_removed']}</b> exact and case-normalized duplicate CVE descriptions prior to splitting ({fe['initial_rows']:,} → <b>{fe['final_unique_rows']:,} unique CVEs</b>), ensuring zero identical advisories span train and test folds.",
        f"<b>Security-Aware Normalization:</b> Replaced raw URLs ({code_inline('urltoken')}), CVE cross-references ({code_inline('cveref')}), long hex hashes ({code_inline('hextoken')}), and dotted version numbers such as 2.14.3 ({code_inline('vernum')}), while preserving compound security terms ({code_inline('cross_site')}, {code_inline('use_after_free')}, {code_inline('out_of_bounds')}, {code_inline('server_side')}, {code_inline('denial_of_service')}, {code_inline('pre_auth')}).",
        "<b>Custom Security Stopword Filtering:</b> Standard NLTK English stopwords were pruned of 14 security-critical negation and scope qualifiers (<i>'not'</i>, <i>'no'</i>, <i>'nor'</i>, <i>'without'</i>, <i>'before'</i>, <i>'through'</i>, <i>'after'</i>, <i>'all'</i>, <i>'any'</i>, <i>'only'</i>, <i>'under'</i>, <i>'above'</i>, <i>'below'</i>, <i>'between'</i>) so phrases like <i>'without authentication'</i> retain full severity semantics.",
    ]:
        rb.bullet(b)

    rb.subsection_heading("6.2", "Controlled Stemming vs. Lemmatization Benchmark")
    rb.body(
        "Rather than choosing morphological reduction heuristically, we benchmarked raw cleaned "
        "tokens, Snowball Stemming, and WordNet Lemmatization under an identical balanced Logistic "
        "Regression classifier on the validation split (Table 3). WordNet Lemmatization compacted "
        "training vocabulary by 10.4% (19,505 → 17,480) and outperformed Snowball Stemming on "
        "Macro-F1 (0.6014 vs. 0.5972) and ROC-AUC (0.8781 vs. 0.8761) while preserving "
        "human-readable English words critical for LIME and SHAP explainability."
    )
    rb.add_table(
        "Controlled stemming versus lemmatization comparison on the validation set (Balanced Logistic Regression).",
        ["Text Normalization Variant", "Train Vocab Size", "Val Accuracy", "Val Macro-F1", "Val Weighted-F1", "Val ROC-AUC"],
        [
            [
                k,
                f"{sl[k]['train_unique_tokens']:,}",
                f"{sl[k]['accuracy']:.4f}",
                f"{sl[k]['macro_f1']:.4f}",
                f"{sl[k]['weighted_f1']:.4f}",
                f"{sl[k]['roc_auc_macro']:.4f}",
            ]
            for k in ["Raw Cleaned (No Reduction)", "Snowball Stemming", "WordNet Lemmatization"]
        ],
        [2.15 * inch, 1.05 * inch, 0.90 * inch, 0.95 * inch, 0.95 * inch, 0.90 * inch],
        center_cols={1, 2, 3, 4, 5},
    )

    rb.subsection_heading("6.3", "Zero-Leakage Stratified Train / Validation / Test Split")
    rb.body(
        f"The {fe['final_unique_rows']:,} deduplicated CVEs were partitioned via stratified sampling "
        f"({code_inline('random_state = 42')}) into 70% Train (8,204), 15% Validation (1,758), and "
        "15% Held-Out Test (1,758) splits (Table 4). Every TF-IDF vectorizer, StandardScaler, "
        "Word2Vec model, and class-imbalance resampler was fitted exclusively on the training partition."
    )
    rb.add_table(
        "Stratified Train / Validation / Test split class counts (N = 11,720 unique CVEs, zero cross-split leakage).",
        ["Split", "Ratio", "LOW", "MEDIUM", "HIGH", "CRITICAL", "Total"],
        [
            [
                "Train (70%)", "70.0%",
                str(fe["split_class_counts"]["train"]["LOW"]),
                str(fe["split_class_counts"]["train"]["MEDIUM"]),
                str(fe["split_class_counts"]["train"]["HIGH"]),
                str(fe["split_class_counts"]["train"]["CRITICAL"]),
                f"{fe['split_sizes']['train']:,}",
            ],
            [
                "Validation (15%)", "15.0%",
                str(fe["split_class_counts"]["val"]["LOW"]),
                str(fe["split_class_counts"]["val"]["MEDIUM"]),
                str(fe["split_class_counts"]["val"]["HIGH"]),
                str(fe["split_class_counts"]["val"]["CRITICAL"]),
                f"{fe['split_sizes']['val']:,}",
            ],
            [
                "Held-Out Test (15%)", "15.0%",
                str(fe["split_class_counts"]["test"]["LOW"]),
                str(fe["split_class_counts"]["test"]["MEDIUM"]),
                str(fe["split_class_counts"]["test"]["HIGH"]),
                str(fe["split_class_counts"]["test"]["CRITICAL"]),
                f"{fe['split_sizes']['test']:,}",
            ],
        ],
        [1.55 * inch, 0.75 * inch, 0.85 * inch, 0.95 * inch, 0.88 * inch, 0.95 * inch, 0.97 * inch],
        center_cols={1, 2, 3, 4, 5, 6},
        bold_first_col=True,
    )

    rb.subsection_heading("6.4", "Class Imbalance Handling Experiments")
    rb.body(
        "Because LOW vulnerabilities represent only 3.67% of the corpus, unweighted empirical risk "
        "minimization severely suppresses minority detection (<b>LOW Recall = 15.38%</b>, Table 5). "
        "We benchmarked three remedies fitted strictly on Train: inverse-frequency balanced class "
        "weights, Random Oversampling, and sparse TF-IDF SMOTE [16] (balancing training counts from "
        "[302, 3,715, 3,014, 1,173] to 3,715 samples per tier). Balanced class weights boosted LOW "
        "Recall <b>3.4×</b> (15.38% → 52.31%), while sparse SMOTE achieved peak validation Macro-F1 "
        "(<b>0.6140</b>, +2.88 pts; Figure 8). For deep learning and tuning, we adopt continuous "
        "power-smoothed inverse-frequency weights <i>w</i><sub>c</sub> ∝ (<i>N</i> / (<i>K</i> · "
        "<i>n</i><sub>c</sub>))<super><i>p</i></super> with <i>p</i> ∈ [0.45, 0.95], retaining "
        "minority sensitivity without synthetic-sample overhead."
    )
    rb.add_table(
        "Class imbalance handling comparison on the validation set (TF-IDF + Logistic Regression).",
        ["Imbalance Strategy", "Val Accuracy", "Val Macro-F1", "Val Weighted-F1", "LOW Recall", "LOW F1", "CRITICAL F1"],
        [
            [
                lbl_map,
                f"{imb['strategies'][k]['accuracy']:.4f}",
                f"{imb['strategies'][k]['macro_f1']:.4f}",
                f"{imb['strategies'][k]['weighted_f1']:.4f}",
                f"{imb['strategies'][k]['low_recall']:.4f}",
                f"{imb['strategies'][k]['low_f1']:.4f}",
                f"{imb['strategies'][k]['critical_f1']:.4f}",
            ]
            for k, lbl_map in [
                ("no_handling", "No Handling (Baseline)"),
                ("class_weight_balanced", "Balanced Class Weights"),
                ("random_oversampling", "Random Oversampling"),
                ("smote", "SMOTE (Sparse TF-IDF)"),
            ]
        ],
        [1.80 * inch, 0.85 * inch, 0.88 * inch, 0.97 * inch, 0.82 * inch, 0.74 * inch, 0.84 * inch],
        center_cols={1, 2, 3, 4, 5, 6},
    )
    rb.add_figure(
        FIGURES_DIR / "pre_01_imbalance_comparison.png",
        "Training class counts before and after SMOTE resampling (left) and validation Macro-F1 versus minority LOW-class recall across imbalance remedies (right).",
    )

    # =======================================================================
    # 7. FEATURE ENGINEERING
    # =======================================================================
    rb.section_heading(7, "Feature Engineering")
    rb.body(
        "Vulnerability advisories combine high-precision lexical indicators (e.g., <i>'SQL "
        "injection'</i>, <i>'Reflected XSS'</i>) with structured CVSS exploitability semantics "
        "(attack vector, authentication prerequisites, user interaction). We engineered and "
        "systematically ablated <b>five complementary feature representations</b>, all fitted "
        "exclusively on the 8,204-sample training split:"
    )
    for b in [
        f"<b>1. Bag-of-Words (BoW):</b> Unigram term counts ({code_inline('min_df=3, max_df=0.90')}; 4,500 active features) serving as a pure lexical frequency baseline.",
        "<b>2. Sublinear TF-IDF (Unigrams + Bigrams / Trigrams):</b> Logarithmic term-frequency scaling (1 + log <i>tf</i>) with IDF weighting (13,792 baseline 1–2g features; expanded to 35,000 1–3g features during tuning) to down-weight NVD boilerplate (<i>'vulnerability'</i>, <i>'version'</i>, <i>'affects'</i>) and amplify attack phrases.",
        "<b>3. 20 Domain-Specific Cybersecurity Features (Table 6):</b> Handcrafted CVSS v3.1-aligned binary indicators for attack vector, authentication, and technical impact paired with advisory structural complexity cues.",
        "<b>4. In-Domain 100-d Skip-Gram Word2Vec (Table 7):</b> Trained from scratch on our 8,204 training CVEs (900,754 skip-gram pairs, 5 negative samples, 5 PyTorch epochs, vocab = 5,786) to learn domain synonymy and initialize neural embedding matrices.",
        f"<b>5. Contextual BERT Embeddings (384-d):</b> Attention-masked mean-pooled representations from pretrained {code_inline('sentence-transformers/all-MiniLM-L6-v2')} (6-layer BertModel) benchmarking frozen contextual transfer against lexical features and end-to-end fine-tuning.",
    ]:
        rb.bullet(b)

    rb.add_table(
        "20 engineered cybersecurity domain features grouped by FIRST CVSS v3.1 semantics.",
        ["Feature Group", "Engineered Features", "Cybersecurity Justification"],
        [
            [
                "Attack Vector &amp; Auth (5)",
                code_inline("is_remote, is_local, is_unauthenticated, requires_auth_or_priv, requires_user_interaction"),
                "Directly mirrors CVSS v3 Exploitability metrics (AV, PR, UI) separating CRITICAL remote pre-auth flaws from LOW/MEDIUM local flaws.",
            ],
            [
                "Impact &amp; Exploit Class (10)",
                code_inline("has_rce_code_exec, has_sqli, has_xss, has_csrf_ssrf, has_buffer_memory, has_dos_crash, has_priv_escalation, has_info_disclosure, has_auth_bypass, has_path_file_upload"),
                "Encodes high-signal CWE/impact semantics (RCE/SQLi/Memory Corruption → HIGH/CRITICAL; XSS/DoS/Info Disclosure → MEDIUM).",
            ],
            [
                "Structural &amp; Lexical (5)",
                code_inline("char_len_log, word_count_log, avg_word_len, acronym_count, has_version_or_func_ref"),
                "Captures advisory verbosity, technical density (SQL/PHP/XSS/RCE acronyms), and code-level specificity.",
            ],
        ],
        [1.45 * inch, 2.60 * inch, 2.85 * inch],
        bold_first_col=True,
        valign="TOP",
    )

    w2v_rows = [[code_inline(w), ", ".join(neigh[:5])] for w, neigh in fe["word2vec_semantic_neighbors"].items()]
    rb.add_table(
        "Qualitative verification of in-domain 100-d Skip-Gram Word2Vec nearest neighbors (cosine similarity).",
        ["Query Security Term", "Top-5 Learned Nearest Neighbors (Cosine Similarity)"],
        w2v_rows,
        [1.55 * inch, 5.35 * inch],
    )

    rb.add_table(
        "7-way controlled feature engineering ablation study on the validation set (Balanced Logistic Regression).",
        ["Feature Representation", "Dim", "Val Acc", "Val Macro-F1", "Val Wt-F1", "Val ROC-AUC"],
        [
            [
                r["feature_set"],
                f"{r['n_features']:,}",
                f"{r['accuracy']:.4f}",
                f"{r['macro_f1']:.4f}",
                f"{r['weighted_f1']:.4f}",
                f"{r['roc_auc_macro']:.4f}",
            ]
            for r in fe["feature_ablation"]
        ],
        [2.65 * inch, 0.72 * inch, 0.82 * inch, 0.92 * inch, 0.89 * inch, 0.90 * inch],
        center_cols={1, 2, 3, 4, 5},
        footnote=(
            "* Combining sublinear TF-IDF (1–2g) with 20 scaled CVSS domain features achieves peak "
            "validation Accuracy (0.6854), Weighted-F1 (0.6945), and Macro ROC-AUC (0.8784), while "
            "frozen general-domain BERT embeddings alone reach 0.4677 Macro-F1 prior to fine-tuning."
        ),
    )
    rb.add_figure(
        FIGURES_DIR / "fe_01_ablation_study.png",
        "Validation performance across all 7 feature representations, confirming TF-IDF + 20 Domain Features achieves peak Weighted-F1 (0.695) and Macro ROC-AUC (0.878).",
    )

    # =======================================================================
    # 8. MODEL DEVELOPMENT
    # =======================================================================
    rb.section_heading(8, "Model Development")
    rb.body(
        "Exceeding the CSE432 requirement of at least 8 models across 5 algorithm families, we "
        "engineered and systematically evaluated <b>10 distinct NLP classifiers spanning 7 algorithm "
        "families</b>—plus a 5-family Soft-Voting Meta-Ensemble (Table 9)—all trained reproducibly "
        "on local Intel Core i5-1135G7 (4 physical cores, 8 GB RAM) CPU hardware."
    )
    rb.add_table(
        "Portfolio of 10 NLP models across 7 algorithm families plus the 5-family Hybrid Meta-Ensemble.",
        ["#", "Algorithm Family", "Model", "Feature Representation & Architectural Design"],
        [
            ["1", "Linear Models", "Logistic Regression", "Multinomial L2-regularized softmax classifier on TF-IDF + scaled 20 Domain Features."],
            ["2", "Linear Models", "Calibrated Linear SVM", "Max-margin LinearSVC wrapped in 3-fold Platt sigmoid calibration (CalibratedClassifierCV) for calibrated class probabilities."],
            ["3", "Probabilistic / Bayesian", "Multinomial Naive Bayes", "Generative multinomial likelihood over BoW unigrams with Laplace smoothing (α = 1.0)."],
            ["4", "Probabilistic / Bayesian", "Complement Naive Bayes", "Skew-corrected Naive Bayes estimating decision weights from complement-class TF-IDF statistics [21]."],
            ["5", "Tree-Based Models", "Decision Tree", "CART classifier (max_depth = 25, min_samples_leaf = 4) providing an interpretable non-linear single-tree baseline."],
            ["6", "Ensemble / Boosting", "Random Forest", "Bagged ensemble of 200–300 randomized CART trees [22] reducing high-dimensional sparse text variance."],
            ["7", "Ensemble / Boosting", "LightGBM", "Leaf-wise histogram Gradient Boosted Decision Trees [11] over Top-2.5k/3k named TF-IDF terms + 20 raw Domain Features."],
            ["8", "CNN for Text (DL)", "TextCNN (1D-CNN)", "PyTorch [24] Kim-2014 [8] network: Word2Vec-initialized 100-d embeddings → parallel Conv1D (k = 3,4,5; tuned k = 1,2,3,4) → Global Max Pool → LayerNorm → Dropout → Linear (696k params)."],
            ["9", "RNN / LSTM (DL)", "BiLSTM-Attention", "PyTorch 2-layer Bidirectional LSTM (hidden = 96×2) initialized with CVE Word2Vec + masked Additive Self-Attention [9] exposing token weights (973k params)."],
            ["10", "Transformer (BERT)", "Fine-Tuned BERT (MiniLM-L6)", "6-layer, 12-head BertForSequenceClassification (all-MiniLM-L6-v2, 22.7M params; top 4 layers + pooler + head fine-tuned with differential AdamW LR &amp; length-bucketed batching)."],
            ["+", "Meta-Ensemble", "Hybrid Soft-Voting Ensemble", "Validation-weighted probability fusion across 5 diverse families: 0.35 Tuned LightGBM + 0.25 Tuned LR + 0.15 Calibrated SVM + 0.15 Tuned TextCNN + 0.10 Fine-Tuned BERT."],
        ],
        [0.35 * inch, 1.38 * inch, 1.47 * inch, 3.70 * inch],
        center_cols={0},
        valign="TOP",
    )

    rb.subsection_heading("8.1", "Deep Learning & Transformer Training Convergence")
    rb.body(
        "Both PyTorch sequence models trained under power-smoothed weighted Cross-Entropy "
        "(power = 0.60), gradient clipping (1.0), CosineAnnealingLR, and early stopping on "
        "validation Macro-F1 (Figure 10). TextCNN converged cleanly in 124.1 s (best Epoch 4; "
        "Test Macro-F1 = 0.6368, ROC-AUC = 0.8908), whereas BiLSTM-Attention peaked at Epoch 8 "
        "(594.7 s; Test Macro-F1 = 0.6235, ROC-AUC = 0.8787). End-to-end fine-tuning of MiniLM-L6 "
        "BERT (3 epochs, max_len = 96, differential LR 6e-5 backbone / 4e-4 head; Figure 11) lifted "
        "Macro-F1 by <b>+14.06 points</b> (0.4677 → 0.6083) and ROC-AUC by <b>+10.06 points</b> "
        "(0.7674 → 0.8680) relative to frozen embeddings in Section 7."
    )
    rb.add_figure(
        FIGURES_DIR / "dl_01_learning_curves.png",
        "PyTorch TextCNN and BiLSTM-Attention training/validation loss (left) and validation Macro-F1 / accuracy convergence (right).",
    )
    rb.add_figure(
        FIGURES_DIR / "dl_02_bert_training_curve.png",
        "Fine-Tuned BERT (MiniLM-L6-v2) loss convergence (left) and epoch-wise validation Macro-F1, Weighted-F1, and Macro ROC-AUC (right).",
    )

    # =======================================================================
    # 9. HYPERPARAMETER TUNING
    # =======================================================================
    rb.section_heading(9, "Hyperparameter Tuning")
    rb.body(
        "Exceeding the minimum requirement of tuning three models, we systematically optimized "
        "<b>four distinct architectures spanning Linear, Bagging Ensemble, Gradient Boosting, and "
        "Deep Learning families</b> using four distinct optimization strategies: <b>GridSearchCV "
        "(5-Fold CV)</b>, <b>RandomizedSearchCV (3-Fold CV)</b>, <b>Optuna Bayesian TPE "
        "Optimization (25 trials)</b> [23], and <b>Structured Neural Architecture Search (6 configs)</b>. "
        "All searches maximized Macro-F1 strictly on training/validation folds prior to single-pass "
        "held-out test evaluation (Table 10, Figures 12–13)."
    )

    tune_rows = []
    for t in tune["tuned_models"]:
        b, a = t["before_test"], t["after_test"]
        d_f1 = a["macro_f1"] - b["macro_f1"]
        d_auc = a["roc_auc_macro"] - b["roc_auc_macro"]
        tune_rows.append([
            t["model_name"],
            t["method"],
            f"{b['macro_f1']:.4f} → <b>{a['macro_f1']:.4f}</b> ({d_f1:+.4f})",
            f"{b['accuracy']:.4f} → <b>{a['accuracy']:.4f}</b>",
            f"{b['roc_auc_macro']:.4f} → <b>{a['roc_auc_macro']:.4f}</b> ({d_auc:+.4f})",
        ])
    rb.add_table(
        "Before versus after hyperparameter tuning comparison on the held-out test set (n = 1,758).",
        ["Model", "Optimization Method", "Test Macro-F1 (Before → After)", "Test Accuracy", "Test Macro ROC-AUC"],
        tune_rows,
        [1.15 * inch, 1.55 * inch, 1.62 * inch, 1.18 * inch, 1.40 * inch],
        center_cols={2, 3, 4},
        bold_first_col=True,
    )
    rb.body(
        "<b>Key Tuning Findings:</b> Expanding Logistic Regression to trigrams (1–3g, 35k features, "
        "C = 5.0, soft power = 0.60 weights) delivered the largest Macro-F1 gain (<b>+4.48 pts</b>, "
        "0.6182 → 0.6630; Accuracy +4.60%). RandomizedSearchCV on Random Forest (300 trees, "
        "max_features = 0.03, unrestricted depth, soft class weights) increased Macro-F1 by "
        "<b>+3.49 pts</b> to <b>0.6691</b> and surpassed <b>0.9001 Macro ROC-AUC</b>. Adding "
        "unigram kernel size <i>k</i> = 1 to TextCNN (kernels 1, 2, 3, 4) enabled direct detection "
        "of atomic severity tokens (<i>'sql'</i>, <i>'rce'</i>, <i>'xss'</i>), raising Macro-F1 "
        "(+0.78 pts) and Accuracy (+0.91%). Optuna TPE Optimization on LightGBM (25 trials; fANOVA "
        "ranked learning_rate = 0.293 and num_leaves = 0.242 highest) improved Validation Macro-F1 "
        "(0.6184 → 0.6266) and Test ROC-AUC (0.8902 → <b>0.8959</b>), while exhibiting expected "
        "single-validation-fold early-stopping variance on Test Macro-F1 (0.6608 → 0.6452)."
    )
    rb.add_figure(
        FIGURES_DIR / "tune_01_before_after_comparison.png",
        "Before versus after hyperparameter tuning impact on held-out Test Macro-F1 (left), Accuracy, and Macro ROC-AUC (right).",
    )
    rb.add_figure(
        FIGURES_DIR / "tune_02_optuna_history.png",
        "Optuna Bayesian TPE convergence trajectory (left) and fANOVA hyperparameter importance ranking (right) for LightGBM.",
    )

    # =======================================================================
    # 10. EXPERIMENTAL RESULTS AND EVALUATION
    # =======================================================================
    rb.section_heading(10, "Experimental Results and Evaluation")
    rb.body(
        "Table 11 consolidates the unified held-out test set benchmark (<i>n</i> = 1,758) across "
        "all <b>10 distinct NLP models spanning 7 algorithm families</b> plus our 5-family Hybrid "
        "Soft-Voting Meta-Ensemble, ranked by our primary imbalance-aware metric (Macro-F1)."
    )

    lb_rows = []
    for _, r in lb.iterrows():
        lat = f"{r['inference_ms_per_sample']:.3f}" if r["inference_ms_per_sample"] < 1 else f"{r['inference_ms_per_sample']:.2f}"
        lb_rows.append([
            r["model_name"],
            r["family"],
            f"{r['accuracy']:.4f}",
            f"<b>{r['macro_f1']:.4f}</b>",
            f"{r['weighted_f1']:.4f}",
            f"{r['roc_auc_macro']:.4f}",
            f"{r['f1_LOW']:.3f}",
            f"{r['f1_CRITICAL']:.3f}",
            lat,
        ])
    rb.add_table(
        "Master held-out test set leaderboard across all 7 algorithm families (n = 1,758, ranked by Macro-F1).",
        ["Model", "Family", "Acc", "Mac-F1", "Wt-F1", "AUC", "LOW F1", "CRIT F1", "ms/CVE"],
        lb_rows,
        [1.52 * inch, 1.28 * inch, 0.56 * inch, 0.62 * inch, 0.58 * inch, 0.58 * inch, 0.58 * inch, 0.58 * inch, 0.60 * inch],
        center_cols={2, 3, 4, 5, 6, 7, 8},
        compact=True,
        footnote=(
            "* Single-model leader: Tuned Random Forest (0.6691 Macro-F1, 73.21% Accuracy, 0.9001 Macro ROC-AUC). "
            "Overall probability-ranking &amp; minority-recovery leader: Hybrid Multi-Family Ensemble "
            "(0.9029 Macro ROC-AUC, 0.5397 LOW F1, 73.21% Accuracy). Latency measured serially on Intel i5-1135G7 CPU."
        ),
    )

    rb.add_figure(
        FIGURES_DIR / "eval_01_model_comparison_bar.png",
        "Unified held-out test benchmark comparing Macro-F1, Weighted-F1, and Macro ROC-AUC across all 10 models and the Hybrid Meta-Ensemble.",
    )
    rb.add_figure(
        FIGURES_DIR / "eval_02_confusion_matrices.png",
        "Row-normalized (%) and raw-count Confusion Matrices across four representative algorithm families (LightGBM, Linear, TextCNN, and Fine-Tuned BERT).",
        max_h=4.15 * inch,
    )
    rb.add_figure(
        FIGURES_DIR / "eval_03_roc_curves_multiclass.png",
        "One-vs-Rest multi-class ROC curves for Tuned Random Forest (left: LOW AUC 0.9277, CRITICAL AUC 0.9202) and cross-family Macro ROC overlay (right).",
    )
    rb.add_figure(
        FIGURES_DIR / "eval_04_per_class_f1_heatmap.png",
        "Per-severity-class F1-score heatmap illustrating minority LOW and CRITICAL recovery across all 10 models and the Meta-Ensemble.",
        max_h=3.95 * inch,
    )
    rb.add_figure(
        FIGURES_DIR / "eval_05_accuracy_vs_latency.png",
        "Operational SOC deployment Pareto trade-off: held-out Macro-F1 versus single-CVE CPU inference latency (log scale).",
    )

    rb.subsection_heading("10.1", "Quantitative & Qualitative Error Analysis")
    rb.body(
        f"Auditing all {err['total_errors']} test misclassifications produced by our top single "
        f"model ({err['analyzed_model']}, error rate {err['error_rate_pct']}%) reveals a critical "
        f"operational safety property: <b>{err['adjacent_tier_error_share_pct']}%</b> "
        f"({err['adjacent_tier_errors']}/{err['total_errors']}) of all errors fall strictly "
        "between <b>adjacent CVSS tiers</b> (predominantly HIGH ↔ MEDIUM and HIGH ↔ CRITICAL). "
        "Two-tier misses occur on fewer than 4.1% of test CVEs, and <b>0.0%</b> of CRITICAL flaws "
        "are downgraded to LOW by Tuned LightGBM and TextCNN (only 1 of 251, or 0.4%, by Tuned LR). "
        "Table 12 illustrates representative boundary misclassifications driven by CVSS scores near "
        "the 7.0/9.0 thresholds or missing privilege/scope context in terse advisories."
    )
    err_rows = [
        [
            f'<font name="Courier" size="8.0">{e["cve_id"]}</font>',
            f"{e['cvss_v3']:.1f}",
            e["true_severity"],
            e["predicted_severity"],
            f"{e['confidence']:.1%}",
            e["description_snippet"][:110] + "...",
        ]
        for e in err["representative_misclassified_cves"][:6]
    ]
    rb.add_table(
        "Representative high-confidence boundary misclassifications on the held-out test set (Tuned Random Forest).",
        ["CVE ID", "CVSS", "True", "Pred", "Conf", "Advisory Snippet"],
        err_rows,
        [1.12 * inch, 0.50 * inch, 0.68 * inch, 0.78 * inch, 0.52 * inch, 3.30 * inch],
        center_cols={1, 2, 3, 4},
        compact=True,
        valign="TOP",
    )

    # =======================================================================
    # 11. EXPLAINABILITY AND INTERPRETATION
    # =======================================================================
    rb.section_heading(11, "Explainability and Interpretation")
    rb.body(
        "In operational cybersecurity triage, black-box severity predictions are insufficient: "
        "SOC analysts require verifiable evidence showing <i>which exact tokens and attack cues</i> "
        "triggered an escalation. We therefore audited our models using <b>four complementary "
        "Explainable AI (XAI) frameworks</b> spanning linear, tree-ensemble, recurrent, and "
        "transformer architectures."
    )

    rb.subsection_heading("11.1", "Local Perturbation Attribution via LIME")
    rb.body(
        "LIME perturbation analyses across four representative test CVEs (Figure 19) confirm "
        "domain-faithful local reasoning. On CRITICAL <i>CVE-2025-4465</i> (CVSS 9.8, CWE-74, "
        "Conf 96.1%), the top drivers are <b>'sql' (+0.236)</b>, <b>'injection' (+0.188)</b>, and "
        "<b>'remotely' (+0.072)</b>. Crucially, LIME cleanly separates two CWE-79 XSS flaws across "
        "tiers: <b>'Reflected' (+0.422)</b> + <b>'XSS' (+0.180)</b> elevate <i>CVE-2025-26588</i> "
        "(CVSS 7.1) to HIGH, whereas <b>'DOM' (+0.118)</b> + <b>'Based' (+0.111)</b> assign "
        "<i>CVE-2025-30893</i> (CVSS 6.5) to MEDIUM. On LOW <i>CVE-2025-3688</i> (CVSS 2.4), "
        "<b>'remotely' (-0.102)</b> actively pushes against LOW."
    )
    rb.add_figure(
        FIGURES_DIR / "xai_01_lime_case_studies.png",
        "LIME local word-level attribution across representative LOW, MEDIUM, HIGH, and CRITICAL held-out test CVEs.",
        max_h=4.10 * inch,
    )

    rb.subsection_heading("11.2", "Global LinearSHAP & Directional TreeSHAP")
    rb.body(
        f"Global LinearSHAP on Tuned Logistic Regression (Figure 20) confirms that our engineered "
        f"cybersecurity cues ({code_inline('has_xss')}, {code_inline('has_sqli')}, "
        f"{code_inline('is_local')}, {code_inline('has_rce_code_exec')}, "
        f"{code_inline('has_buffer_memory')}, {code_inline('is_remote')}, "
        f"{code_inline('has_dos_crash')}, {code_inline('is_unauthenticated')}) dominate global "
        "multi-class attribution. Directional TreeSHAP on Tuned LightGBM (Figure 21) further "
        "verifies that our boosting model internalized the exact mathematical polarity of FIRST "
        "CVSS v3.1 directly from text: when present, <b>has_rce_code_exec (+0.227)</b>, "
        "<b>is_unauthenticated (+0.024)</b>, and <b>is_remote (+0.022)</b> elevate CRITICAL "
        "log-odds, whereas <b>has_dos_crash (-0.912)</b>, <b>has_xss (-0.835)</b>, "
        "<b>is_local (-0.744)</b>, and <b>has_info_disclosure (-0.335)</b> strongly suppress "
        "CRITICAL classification."
    )
    rb.add_figure(
        FIGURES_DIR / "xai_02_shap_global_tfidf.png",
        "Global LinearSHAP stacked multi-class importance across the top 18 TF-IDF n-grams and domain features (Tuned Logistic Regression).",
    )
    rb.add_figure(
        FIGURES_DIR / "xai_03_shap_domain_features.png",
        "TreeSHAP importance of engineered cybersecurity domain features (left) and directional impact on CRITICAL log-odds when present (right).",
    )

    rb.subsection_heading("11.3", "Neural Attention Saliency, CNA Shortcut Discovery & Log-Odds")
    rb.body(
        "Comparing BiLSTM additive self-attention with Fine-Tuned BERT 12-head [CLS] attention "
        "(Figure 22) reveals both crisp semantic focus and a consequential real-world shortcut bias. "
        "BERT places peak saliency on <i>'reflected'</i> for HIGH XSS (CVSS 7.1) and "
        "<i>'site'/'scripting'/'xss'</i> for MEDIUM XSS (CVSS 6.5). However, on VulDB-authored "
        "CNA advisories (<i>CVE-2025-4465</i>), BERT assigns its highest attention weight to the "
        "template adjective <i>'critical'</i> (from <i>'classified as critical'</i>), whereas "
        "LIME on Logistic Regression anchors primarily on technical root causes (<i>'sql'</i>, "
        "<i>'injection'</i>). Global log-odds weights (Figure 23) confirm authentic security "
        "signatures—<i>'authentication' (+2.62)</i>, <i>'takeover' (+2.20)</i>, "
        "<i>'command' (+1.63)</i>, and <i>'[Domain] has_sqli' (+1.59)</i> for CRITICAL; "
        "<i>'privilege' (+3.07)</i>, <i>'execute code' (+1.73)</i>, and <i>'uaf' (+1.58)</i> for HIGH."
    )
    rb.add_figure(
        FIGURES_DIR / "xai_04_attention_saliency.png",
        "Token-level neural saliency heatmaps comparing BiLSTM Additive Self-Attention (left) and Fine-Tuned BERT 12-Head [CLS] Attention (right).",
        max_h=4.15 * inch,
    )
    rb.add_figure(
        FIGURES_DIR / "xai_05_top_discriminative_terms.png",
        "Top 12 positive discriminative log-odds weights per severity class learned by Tuned Logistic Regression.",
        max_h=4.05 * inch,
    )

    # =======================================================================
    # 12. END-TO-END APPLICATION DESCRIPTION
    # =======================================================================
    rb.section_heading(12, "End-to-End Application Description")

    # Dynamically detect which live Fluent Streamlit screenshots exist so in-text refs stay exact
    app_shots: list[tuple[Path, str, float]] = []
    overview_path = SCREENSHOTS_DIR / "app_01_overview.png"
    if overview_path.exists():
        app_shots.append((
            overview_path,
            "VulnGuard NLP Fluent Streamlit Overview workspace showcasing headline Hybrid Ensemble metrics (0.903 Macro ROC-AUC, 0.669 Macro-F1, 73.2% Accuracy, 84.9% adjacent-tier containment) and the 4-stage explainable NLP pipeline.",
            4.05 * inch,
        ))
    tab1_path = SCREENSHOTS_DIR / "app_tab1_analyzer.png"
    if tab1_path.exists():
        app_shots.append((
            tab1_path,
            "Live VulnGuard NLP Fluent Streamlit interface (Result & XAI view predicting CRITICAL at 82.3% confidence, CVSS 9.0–10.0, with 4 detected cybersecurity risk signals and inline word-level attribution).",
            4.05 * inch,
        ))
    tab2_path = SCREENSHOTS_DIR / "app_tab2_batch.png"
    if tab2_path.exists():
        app_shots.append((
            tab2_path,
            "Live VulnGuard NLP Fluent Streamlit interface (Analyze & Triage — Batch CSV Triage processing 25 held-out 2025 CVEs in under 2 seconds with interactive severity donut and prioritized CSV export).",
            4.00 * inch,
        ))

    next_fig = rb.fig_num + 1
    end_fig = rb.fig_num + len(app_shots)
    fig_ref = f"Figures {next_fig}–{end_fig}" if len(app_shots) > 1 else f"Figure {next_fig}"

    rb.body(
        f"To operationalize our trained NLP models for security analysts, we engineered, locally "
        f"verified, and publicly deployed <b>VulnGuard NLP</b> ({code_inline('app.py')}) on "
        f'<b>Streamlit Community Cloud</b> at <a href="{LIVE_APP_URL}" color="#0D4774"><b>{LIVE_APP_URL}</b></a>, '
        "an interactive five-view <b>Fluent Streamlit</b> web application serving cached inference "
        "pipelines across selectable architectures (Hybrid Multi-Family Ensemble, Tuned Logistic "
        "Regression, Tuned LightGBM, Calibrated Linear SVM, plus local PyTorch TextCNN, "
        "BiLSTM-Attention, and Fine-Tuned BERT). "
        f"The platform organizes operational SOC workflows across five cohesive views ({fig_ref}; "
        "additional views in Appendix C):"
    )
    for b in [
        "<b>View 1 — Overview:</b> Summarizes headline held-out benchmark performance (0.903 Macro ROC-AUC, 0.669 Macro-F1, 73.2% Accuracy, 84.9% adjacent-tier containment) alongside the 4-stage explainable NLP pipeline and quick-launch controls.",
        "<b>View 2 — Analyze &amp; Triage:</b> Provides both a Single CVE Analyzer (accepting pasted advisories or one-click 2025 presets) and a Batch CSV Triage queue enabling SOC teams to score arbitrary CSV exports or 25 built-in held-out CVEs in under 2 seconds with CRITICAL-first sorting and CSV download.",
        "<b>View 3 — Result &amp; XAI:</b> Displays the color-coded CVSS severity banner, calibrated 4-class probabilities, active cybersecurity domain risk signals (Remote Vector, Unauthenticated, RCE, SQLi), inline word-level attribution or neural attention highlights, and on-demand live LIME perturbation charts.",
        "<b>View 4 — Benchmarks:</b> Presents KPI summary cards, interactive Plotly comparisons across all 10 models plus the Hybrid Meta-Ensemble, tuning diagnostics, confusion matrices, ROC curves, and the full held-out Master Leaderboard.",
        "<b>View 5 — Dataset &amp; Team:</b> Documents DIU CSE432 academic supervision, NIST NVD 2025 corpus provenance, the 5-member research team, class-imbalance breakdown, and interactive EDA, feature-ablation, and error-audit galleries.",
    ]:
        rb.bullet(b)

    for shot_path, shot_cap, shot_h in app_shots:
        rb.add_figure(shot_path, shot_cap, max_h=shot_h)

    # =======================================================================
    # 13. DISCUSSION
    # =======================================================================
    rb.section_heading(13, "Discussion")
    rb.subsection_heading("13.1", "Inductive Bias Under CPU Constraints: Classical & CNN Models vs. BERT")
    rb.body(
        "A central empirical finding of this study is that on 8,204 domain-specific vulnerability "
        "descriptions, <b>Tuned Random Forest (0.6691 Macro-F1, 0.9001 AUC, 0.10 ms/CVE)</b>, "
        "<b>Tuned Logistic Regression (0.6630 Macro-F1, 0.8965 AUC, 0.005 ms/CVE)</b>, and "
        "<b>Tuned TextCNN (0.6446 Macro-F1, 0.8897 AUC, 0.41 ms/CVE)</b> outperformed a "
        "general-domain MiniLM-L6 BERT model (0.6083 Macro-F1, 0.8680 AUC, 15.29 ms/CVE). Two "
        "structural factors govern this inductive bias: (i) CVSS v3 severity hinges sharply on "
        "exact technical n-grams and attack-vector indicators that sublinear 1–3g TF-IDF and our "
        "20 CVSS domain features encode directly without subword fragmentation; and (ii) MiniLM-L6 "
        "was pretrained on general web text rather than cybersecurity corpora, limiting contextual "
        "transfer within a 3-epoch CPU fine-tuning budget. Notably, Fine-Tuned BERT still achieved "
        "the highest minority <b>LOW recall (60.0%)</b>, and blending BERT with classical and CNN "
        "models yielded our highest overall <b>Macro ROC-AUC (0.9029)</b>."
    )

    rb.subsection_heading("13.2", "CNA Template Shortcut Bias & Ethical XAI Auditing")
    rb.body(
        "Multi-method XAI auditing revealed that certain CVE Numbering Authorities (e.g., VulDB) "
        "embed qualitative severity adjectives such as <i>'classified as problematic'</i> or "
        "<i>'classified as critical'</i> inside raw NVD text. While legitimate elements of "
        "real-world NVD feeds, over-reliance on CNA boilerplate risks degrading zero-day "
        "generalization on non-templated vendor advisories. Cross-checking BERT attention against "
        "LIME and directional TreeSHAP proved vital for surfacing this subtle dataset artifact."
    )

    rb.subsection_heading("13.3", "Operational SOC Trade-Offs & Practical Limitations")
    rb.body(
        "From an operational standpoint, Tuned Logistic Regression delivers sub-millisecond triage "
        "(0.005 ms/CVE, >200,000 CVEs/sec) with 0.6630 Macro-F1, making it ideal for high-volume "
        "CI/CD feeds, whereas the Hybrid Multi-Family Ensemble maximizes probability calibration "
        "(0.9029 Macro ROC-AUC) and minority LOW F1 (0.5397) at 18 ms/CVE for analyst workstations. "
        "Two practical limitations bound current performance: first, text-only advisories "
        "occasionally omit deployment context (e.g., network reachability or default credentials), "
        "creating irreducible boundary ambiguity near CVSS 4.0, 7.0, and 9.0; second, local CPU "
        "constraints (8 GB RAM) bounded training to the complete 2025 cohort (11,720 unique CVEs) "
        "and a compact 6-layer Transformer rather than multi-year GPU pretraining."
    )

    # =======================================================================
    # 14. CONCLUSION AND FUTURE WORK
    # =======================================================================
    rb.section_heading(14, "Conclusion and Future Work")
    rb.body(
        "This project delivered <b>VulnGuard NLP</b>, a complete, reproducible, and explainable "
        "end-to-end NLP system for automated CVE vulnerability severity triage. By auditing the "
        "2025 NIST NVD corpus, mitigating 12.25× class imbalance, ablating five complementary text "
        "and domain representations, training and tuning 10 models across 7 algorithm families, "
        "validating reasoning with four XAI frameworks, and deploying a verified Streamlit "
        "application, we demonstrated that transparent NLP models achieve <b>&gt;0.90 Macro "
        "ROC-AUC</b>, <b>73.21% exact 4-class accuracy</b>, and <b>84.93% adjacent-tier error "
        "containment</b> at millisecond CPU latencies."
    )
    rb.subsection_heading("14.1", "Future Research & Engineering Directions")
    for b in [
        "<b>Domain-Pretrained Security Transformers:</b> Fine-tune cybersecurity-pretrained encoders (<i>SecBERT</i>, <i>CySecBERT</i>, or <i>SecureBERT</i> [25]) with GPU acceleration across all 204,651 multi-year CVSS v3 records.",
        "<b>Multi-Output CVSS v4.0 Vector Prediction:</b> Extend 4-class qualitative classification to joint multi-task prediction of individual CVSS v4.0 base metrics (Attack Vector, Attack Complexity, Privileges Required, Confidentiality/Integrity/Availability Impact) for deterministic numeric score synthesis.",
        "<b>CNA-Debiased Adversarial Training:</b> Mask or regularize explicit CNA qualitative adjectives during training to guarantee strict generalization on unformatted zero-day vendor reports and GitHub Security Advisories (GHSAs).",
        "<b>Live NVD REST API v2.0 &amp; CISA KEV Integration:</b> Connect the Streamlit SOC workbench directly to NIST's live NVD API v2.0 feed and CISA's Known Exploited Vulnerabilities catalog for automated real-time vulnerability alerting.",
    ]:
        rb.bullet(b)

    # =======================================================================
    # REFERENCES (Exact LaTeX IEEEtran Bibliography Style — Dedicated Page,
    # right-aligned [1]–[25] labels, justified 10pt Times-Roman, curly quotes)
    # =======================================================================
    rb.story.append(PageBreak())
    rb.unnumbered_heading("References", register_toc=True, top_of_page=True)

    ref_num_style = ParagraphStyle(
        "RefNumIEEE",
        fontName="Times-Roman",
        fontSize=9.8,
        leading=13.8,
        textColor=BODY_BLACK,
        alignment=TA_RIGHT,
    )
    ref_txt_style = ParagraphStyle(
        "RefTxtIEEE",
        fontName="Times-Roman",
        fontSize=9.8,
        leading=13.8,
        textColor=BODY_BLACK,
        alignment=TA_JUSTIFY,
    )

    ieee_refs = [
        "National Institute of Standards and Technology (NIST), \u201cNational Vulnerability Database (NVD),\u201d U.S. Department of Commerce, Gaithersburg, MD, USA, 2025. [Online]. Available: https://nvd.nist.gov/",
        "FIRST.org, \u201cCommon Vulnerability Scoring System v3.1: Specification Document,\u201d Forum of Incident Response and Security Teams, Cary, NC, USA, Jun. 2019. [Online]. Available:<br/>https://www.first.org/cvss/v3.1/specification-document",
        "M. Bozorgi, L. K. Saul, S. Savage, and G. M. Voelker, \u201cBeyond heuristics: Learning to classify vulnerabilities and predict exploits,\u201d in <i>Proc. 16th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)</i>, Washington, DC, USA, Jul. 2010, pp. 105\u2013114.",
        "G. Spanos, L. Angelis, and D. Toloudis, \u201cAssessment of vulnerability severity using text mining,\u201d in <i>Proc. 21st Pan-Hellenic Conf. Informatics (PCI)</i>, Larissa, Greece, Sep. 2017, pp. 1\u20136.",
        "S. E. Sahin and A. Tosun, \u201cA conceptual replication on predicting the severity of software vulnerabilities,\u201d in <i>Proc. Evaluation and Assessment on Software Engineering (EASE)</i>, Copenhagen, Denmark, Apr. 2019, pp. 244\u2013250.",
        "Z. Han, X. Li, Z. Xing, H. Liu, and Z. Feng, \u201cLearning to predict severity of software vulnerability using only vulnerability description,\u201d in <i>Proc. IEEE Int. Conf. Software Maintenance and Evolution (ICSME)</i>, Shanghai, China, Sep. 2017, pp. 125\u2013136.",
        "T. Mikolov, I. Sutskever, K. Chen, G. S. Corrado, and J. Dean, \u201cDistributed representations of words and phrases and their compositionality,\u201d in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 26, Lake Tahoe, NV, USA, Dec. 2013, pp. 3111\u20133119.",
        "Y. Kim, \u201cConvolutional neural networks for sentence classification,\u201d in <i>Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)</i>, Doha, Qatar, Oct. 2014, pp. 1746\u20131751.",
        "D. Bahdanau, K. Cho, and Y. Bengio, \u201cNeural machine translation by jointly learning to align and translate,\u201d in <i>Proc. 3rd Int. Conf. Learning Representations (ICLR)</i>, San Diego, CA, USA, May 2015, pp. 1\u201315.",
        "Z. Yang, D. Yang, C. Dyer, X. He, A. Smola, and E. Hovy, \u201cHierarchical attention networks for document classification,\u201d in <i>Proc. Conf. North American Chapter of the Association for Computational Linguistics (NAACL-HLT)</i>, San Diego, CA, USA, Jun. 2016, pp. 1480\u20131489.",
        "G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, \u201cLightGBM: A highly efficient gradient boosting decision tree,\u201d in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 30, Long Beach, CA, USA, Dec. 2017, pp. 3146\u20133154.",
        "J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, \u201cBERT: Pre-training of deep bidirectional transformers for language understanding,\u201d in <i>Proc. Conf. North American Chapter of the Association for Computational Linguistics (NAACL-HLT)</i>, Minneapolis, MN, USA, Jun. 2019, pp. 4171\u20134186.",
        "W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, \u201cMiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers,\u201d in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 33, Virtual, Dec. 2020, pp. 5776\u20135788.",
        "P. Kuehn, M. Bayer, M. Wendelborn, and C. Reuter, \u201cOVANA: An approach to analyze and improve the information quality of vulnerability databases,\u201d in <i>Proc. 16th Int. Conf. Availability, Reliability and Security (ARES)</i>, Vienna, Austria, Aug. 2021, pp. 1\u201311.",
        "M. R. Shahid and H. Debar, \u201cCVSS-BERT: Explainable natural language processing to determine the severity of a computer security vulnerability from its description,\u201d in <i>Proc. 20th IEEE Int. Conf. Machine Learning and Applications (ICMLA)</i>, Pasadena, CA, USA, Dec. 2021, pp. 1600\u20131607.",
        "N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, \u201cSMOTE: Synthetic minority over-sampling technique,\u201d <i>Journal of Artificial Intelligence Research</i>, vol. 16, pp. 321\u2013357, Jun. 2002.",
        "M. T. Ribeiro, S. Singh, and C. Guestrin, \u201c\u2018Why should I trust you?\u2019: Explaining the predictions of any classifier,\u201d in <i>Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)</i>, San Francisco, CA, USA, Aug. 2016, pp. 1135\u20131144.",
        "S. M. Lundberg and S.-I. Lee, \u201cA unified approach to interpreting model predictions,\u201d in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 30, Long Beach, CA, USA, Dec. 2017, pp. 4765\u20134774.",
        "S. M. Lundberg, G. Erion, H. Chen, A. DeGrave, J. M. Prutkin, B. Nair, R. Katz, J. Himmelfarb, N. Bansal, and S.-I. Lee, \u201cFrom local explanations to global understanding with explainable AI for trees,\u201d <i>Nature Machine Intelligence</i>, vol. 2, no. 1, pp. 56\u201367, Jan. 2020.",
        "S. Vinokur, \u201cCVE and CWE Dataset (1999\u20132025),\u201d Hugging Face Datasets, 2025. [Online]. Available:<br/>https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025",
        "J. D. M. Rennie, L. Shih, J. Teevan, and D. R. Karger, \u201cTackling the poor assumptions of naive Bayes text classifiers,\u201d in <i>Proc. 20th Int. Conf. Machine Learning (ICML)</i>, Washington, DC, USA, Aug. 2003, pp. 616\u2013623.",
        "L. Breiman, \u201cRandom forests,\u201d <i>Machine Learning</i>, vol. 45, no. 1, pp. 5\u201332, Oct. 2001.",
        "T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, \u201cOptuna: A next-generation hyperparameter optimization framework,\u201d in <i>Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)</i>, Anchorage, AK, USA, Aug. 2019, pp. 2623\u20132631.",
        "A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, A. Desmaison, A. K\u00f6pf, E. Yang, Z. DeVito, M. Raison, A. Tejani, S. Chilamkurthy, B. Steiner, L. Fang, J. Bai, and S. Chintala, \u201cPyTorch: An imperative style, high-performance deep learning library,\u201d in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 32, Vancouver, BC, Canada, Dec. 2019, pp. 8024\u20138035.",
        "E. Aghaei, X. Niu, W. Shadid, and E. Al-Shaer, \u201cSecureBERT: A domain-specific language model for cybersecurity,\u201d in <i>Proc. 18th EAI Int. Conf. Security and Privacy in Communication Networks (SecureComm)</i>, Virtual, Oct. 2022, pp. 39\u201356.",
    ]

    ref_label_w = 0.36 * inch
    ref_body_w = CONTENT_W - ref_label_w
    for idx_r, ref_body in enumerate(ieee_refs, start=1):
        row_tbl = Table(
            [[Paragraph(f"[{idx_r}]", ref_num_style), Paragraph(ref_body, ref_txt_style)]],
            colWidths=[ref_label_w, ref_body_w],
        )
        row_tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (0, 0), 0),
            ("RIGHTPADDING", (0, 0), (0, 0), 7),
            ("LEFTPADDING", (1, 0), (1, 0), 2),
            ("RIGHTPADDING", (1, 0), (1, 0), 0),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7.5),
        ]))
        rb.story.append(row_tbl)

    # =======================================================================
    # APPENDIX (Unnumbered top-level section with DIU rule, matching ref_p29)
    # =======================================================================
    rb.story.append(PageBreak())
    rb.unnumbered_heading("Appendix", register_toc=True, top_of_page=True)

    rb.subsection_heading("Appendix A: Reproducibility Commands & Execution Environment")
    rb.body(
        "All source modules, notebooks, experiment logs, high-resolution figures, presentation "
        "slides, and this academic PDF report are version-controlled at "
        f'<a href="{REPO_URL}" color="#0D4774"><b>{REPO_URL}</b></a>, and the live interactive '
        f'application is publicly hosted at <a href="{LIVE_APP_URL}" color="#0D4774"><b>{LIVE_APP_URL}</b></a>. '
        "Verified local environment: Windows 11, "
        "Intel Core i5-1135G7 (4C/8T), 8 GB RAM, Python 3.14.6, PyTorch 2.15.0+cpu, Transformers "
        "5.27.0, Scikit-Learn 1.9.1, LightGBM 4.7.0, Optuna 5.1.0, SHAP 0.54.1, LIME 0.2.0.1, "
        "Streamlit 1.68.0, NLTK 3.10.4, ReportLab 5.1.3."
    )
    code_para = Paragraph(
        "python -m venv .venv ; .venv\\Scripts\\pip install -r requirements.txt<br/>"
        "python -m src.01_download_data --min-year 2025 --max-year 2025<br/>"
        "python -m src.02_eda<br/>"
        "python -m src.03_preprocess_features<br/>"
        "python -m src.04_train_classical_ml<br/>"
        "python -m src.05_train_deep_learning ; python -m src.06_train_transformer<br/>"
        "python -m src.07_hyperparameter_tuning ; python -m src.08_evaluate_all<br/>"
        "python -m src.09_xai_analysis<br/>"
        "streamlit run app.py",
        styles["code"],
    )
    code_box = Table([[code_para]], colWidths=[CONTENT_W])
    code_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
        ("BOX", (0, 0), (-1, -1), 0.6, FIG_BORDER),
        ("ROUNDEDCORNERS", [3, 3, 3, 3]),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    rb.story.append(Spacer(1, 3))
    rb.story.append(code_box)
    rb.story.append(Spacer(1, 8))

    rb.subsection_heading("Appendix B: Optimal Tuned Hyperparameters Summary")
    hp_rows = [
        [
            t["model_name"],
            t["method"],
            code_inline(", ".join(f"{k}={v}" for k, v in list(t["best_params"].items())[:8])),
        ]
        for t in tune["tuned_models"]
    ]
    rb.add_table(
        "Selected optimal hyperparameters across the four tuned architectures (maximized validation Macro-F1).",
        ["Model", "Tuning Method", "Selected Optimal Hyperparameters"],
        hp_rows,
        [1.25 * inch, 1.55 * inch, 4.10 * inch],
        bold_first_col=True,
        valign="TOP",
    )

    rb.story.append(PageBreak())
    rb.subsection_heading("Appendix C: Additional Live Streamlit UI Views")
    rb.body(
        "To document the remaining operational capabilities of VulnGuard NLP beyond the Overview, "
        "Result &amp; XAI, and Batch CSV Triage modules in Section 12, the figures below present "
        "the Benchmarks &amp; Tuning Lab and the Dataset, EDA &amp; Project Team views."
    )
    rb.add_figure(
        SCREENSHOTS_DIR / "app_tab3_benchmarks.png",
        "VulnGuard NLP Fluent Streamlit Benchmarks view: KPI summary cards, interactive 10-model Plotly comparison chart, and held-out Master Benchmark Leaderboard (n = 1,758).",
        max_h=3.55 * inch,
    )
    rb.add_figure(
        SCREENSHOTS_DIR / "app_tab4_xai.png",
        "VulnGuard NLP Fluent Streamlit Dataset & Team view: DIU CSE432 academic supervision, NIST NVD 2025 corpus card, 5-member research team, and EDA/Error Audit explorer.",
        max_h=3.55 * inch,
    )

    # 2-Pass Build (resolves Contents, List of Figures, and List of Tables exact page numbers)
    out_pdf = REPORT_DIR / "CSE432_NLP_Project_Report.pdf"
    doc = DIUDocTemplate(
        str(out_pdf),
        pagesize=letter,
        leftMargin=MARGIN_L,
        rightMargin=MARGIN_R,
        topMargin=MARGIN_T,
        bottomMargin=MARGIN_B,
        title="VulnGuard NLP — CSE432 Natural Language Processing Project Report",
        author=", ".join(m["name"] for m in TEAM_MEMBERS),
    )
    passes = doc.multiBuild(rb.story)
    print(
        f"[Phase 9B] Generated DIU Overleaf-Grade Academic PDF Report -> {out_pdf} "
        f"({out_pdf.stat().st_size / 1024:.1f} KB, {doc.page} pages, {passes} build passes, "
        f"{rb.fig_num} figures, {rb.tbl_num} tables)"
    )


if __name__ == "__main__":
    build_report()
