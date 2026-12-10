"""Phase 9A: Generate a polished 17-slide widescreen PowerPoint presentation (.pptx) for CSE432.

Outputs:
    presentation/CSE432_NLP_Presentation.pptx
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import (
    COURSE_CODE,
    DEPARTMENT_NAME,
    DIU_LOGO_PATH,
    FIGURES_DIR,
    INSTRUCTOR_DESIGNATION,
    INSTRUCTOR_NAME,
    LIVE_APP_URL,
    PRESENTATION_DIR,
    REPO_URL,
    RESULTS_DIR,
    SCREENSHOTS_DIR,
    SEMESTER_LABEL,
    TEAM_MEMBERS,
    UNIVERSITY_NAME,
    ensure_directories,
)

import pandas as pd
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

# Cohesive Cybersecurity Presentation Palette
NAVY_DARK = RGBColor(15, 23, 42)      # #0F172A
NAVY_MID = RGBColor(30, 41, 59)       # #1E293B
CYAN_ACCENT = RGBColor(14, 165, 233)  # #0EA5E9
ORANGE_ACC = RGBColor(230, 126, 34)   # #E67E22
RED_CRIT = RGBColor(231, 76, 60)      # #E74C3C
GREEN_OK = RGBColor(46, 204, 113)     # #2ECC71
BG_LIGHT = RGBColor(248, 250, 252)    # #F8FAFC
CARD_BG = RGBColor(255, 255, 255)     # #FFFFFF
BORDER_GRAY = RGBColor(203, 213, 225) # #CBD5E1
TEXT_DARK = RGBColor(15, 23, 42)      # #0F172A
TEXT_MUTED = RGBColor(71, 85, 105)    # #475569
WHITE = RGBColor(255, 255, 255)


def set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, page_num: int, total_pages: int = 17) -> None:
    set_slide_bg(slide, BG_LIGHT)
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY_DARK
    bar.line.fill.background()

    # Thin cyan accent stripe under bar
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.08), Inches(13.333), Inches(0.055))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = CYAN_ACCENT
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(11.3), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Segoe UI"
    p.font.size = Pt(23)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = RGBColor(186, 230, 253)

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.14), Inches(12.23), Inches(0.28))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.text = f"CSE432: Natural Language Processing  |  Daffodil International University (Dept. of CSE)  |  VulnGuard NLP          Slide {page_num} / {total_pages}"
    fp.font.name = "Segoe UI"
    fp.font.size = Pt(9)
    fp.font.color.rgb = TEXT_MUTED
    fp.alignment = PP_ALIGN.RIGHT


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    """Insert image maintaining exact aspect ratio, centered inside bounding box."""
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_card(slide, left: float, top: float, w: float, h: float, title: str, bullets: list[str], accent: RGBColor = CYAN_ACCENT, font_sz: float = 12.2) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
    box.fill.solid()
    box.fill.fore_color.rgb = CARD_BG
    box.line.color.rgb = BORDER_GRAY
    box.line.width = Pt(1.0)

    top_accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(0.08))
    top_accent.fill.solid()
    top_accent.fill.fore_color.rgb = accent
    top_accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.16), Inches(w - 0.36), Inches(h - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.name = "Segoe UI"
    p0.font.size = Pt(14.5)
    p0.font.bold = True
    p0.font.color.rgb = NAVY_DARK
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.name = "Segoe UI"
        p.font.size = Pt(font_sz)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(4)


def add_kpi_box(slide, left: float, top: float, w: float, h: float, value: str, label: str, accent: RGBColor) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = accent
    card.line.width = Pt(1.8)

    tb = slide.shapes.add_textbox(Inches(left + 0.1), Inches(top + 0.10), Inches(w - 0.2), Inches(h - 0.16))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = value
    p1.font.name = "Segoe UI"
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = accent
    p1.alignment = PP_ALIGN.CENTER

    p2 = tf.add_paragraph()
    p2.text = label
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = TEXT_MUTED
    p2.alignment = PP_ALIGN.CENTER


def add_styled_table(slide, left: float, top: float, w: float, h: float, headers: list[str], rows: list[list[str]], font_sz: float = 9.5) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(w), Inches(h))
    tbl = shape.table
    for c_i, head in enumerate(headers):
        cell = tbl.cell(0, c_i)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY_DARK
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = head
        p.font.name = "Segoe UI"
        p.font.size = Pt(font_sz)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER if c_i > 1 else PP_ALIGN.LEFT

    for r_i, r_vals in enumerate(rows, start=1):
        bg = CARD_BG if r_i % 2 == 1 else RGBColor(241, 245, 249)
        for c_i, val in enumerate(r_vals):
            cell = tbl.cell(r_i, c_i)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Segoe UI"
            p.font.size = Pt(font_sz - 0.3)
            p.font.bold = (r_i <= 2 and c_i == 0)
            p.font.color.rgb = TEXT_DARK
            p.alignment = PP_ALIGN.CENTER if c_i > 1 else PP_ALIGN.LEFT


def main() -> None:
    ensure_directories()
    lb = pd.read_csv(RESULTS_DIR / "master_leaderboard.csv")
    tune = json.loads((RESULTS_DIR / "tuning_comparison.json").read_text(encoding="utf-8"))
    ds = json.loads((RESULTS_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    eda = json.loads((RESULTS_DIR / "eda_stats.json").read_text(encoding="utf-8"))
    fe = json.loads((RESULTS_DIR / "feature_ablation.json").read_text(encoding="utf-8"))
    err = json.loads((RESULTS_DIR / "error_analysis.json").read_text(encoding="utf-8"))

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # -----------------------------------------------------------------------
    # SLIDE 1: TITLE SLIDE
    # -----------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY_DARK)
    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = CYAN_ACCENT
    accent_bar.line.fill.background()

    # University & Department Header (top-left)
    uni_tb = s1.shapes.add_textbox(Inches(0.80), Inches(0.42), Inches(9.90), Inches(0.68))
    uni_tf = uni_tb.text_frame
    uni_tf.word_wrap = True
    uni_tf.margin_left = uni_tf.margin_top = uni_tf.margin_right = uni_tf.margin_bottom = 0
    up1 = uni_tf.paragraphs[0]
    up1.text = f"{UNIVERSITY_NAME.upper()}  —  {DEPARTMENT_NAME}"
    up1.font.name = "Segoe UI"
    up1.font.size = Pt(12.5)
    up1.font.bold = True
    up1.font.color.rgb = RGBColor(125, 211, 252)

    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.80), Inches(0.95), Inches(6.05), Inches(0.44))
    badge.fill.solid()
    badge.fill.fore_color.rgb = NAVY_MID
    badge.line.color.rgb = CYAN_ACCENT
    badge.line.width = Pt(1.2)
    bp = badge.text_frame.paragraphs[0]
    bp.text = f"{COURSE_CODE.upper()}  |  TERM PROJECT ({SEMESTER_LABEL.upper()})"
    bp.font.name = "Segoe UI"
    bp.font.size = Pt(10.8)
    bp.font.bold = True
    bp.font.color.rgb = CYAN_ACCENT
    bp.alignment = PP_ALIGN.CENTER

    # Official DIU Crest Logo (top-right inside crisp white emblem badge)
    if DIU_LOGO_PATH.exists():
        logo_card = s1.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(11.12), Inches(0.42), Inches(1.58), Inches(1.58)
        )
        logo_card.fill.solid()
        logo_card.fill.fore_color.rgb = WHITE
        logo_card.line.color.rgb = CYAN_ACCENT
        logo_card.line.width = Pt(1.8)
        add_picture_fit(s1, DIU_LOGO_PATH, 11.24, 0.54, 1.34, 1.34)

    # Project Title & Subtitle
    tb1 = s1.shapes.add_textbox(Inches(0.80), Inches(1.62), Inches(10.05), Inches(2.15))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    tf1.margin_left = tf1.margin_top = tf1.margin_right = tf1.margin_bottom = 0
    p = tf1.paragraphs[0]
    p.text = "VulnGuard NLP"
    p.font.name = "Segoe UI"
    p.font.size = Pt(44)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf1.add_paragraph()
    p2.text = "Automated Multi-Class CVE Vulnerability Severity Classification\nwith Explainable AI (LIME, SHAP & Neural Attention)"
    p2.font.name = "Segoe UI"
    p2.font.size = Pt(20)
    p2.font.color.rgb = RGBColor(186, 230, 253)
    p2.space_before = Pt(6)

    # Subtle divider line above 2-column metadata panel
    div = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.80), Inches(3.92), Inches(11.90), Inches(0.03))
    div.fill.solid()
    div.fill.fore_color.rgb = RGBColor(51, 65, 85)
    div.line.fill.background()

    # Left Bottom Panel: Group Members (5)
    left_panel = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.80), Inches(4.15), Inches(5.85), Inches(2.88))
    left_panel.fill.solid()
    left_panel.fill.fore_color.rgb = NAVY_MID
    left_panel.line.color.rgb = RGBColor(51, 65, 85)
    left_panel.line.width = Pt(1.0)

    left_stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.80), Inches(4.15), Inches(5.85), Inches(0.07))
    left_stripe.fill.solid()
    left_stripe.fill.fore_color.rgb = CYAN_ACCENT
    left_stripe.line.fill.background()

    lh_tb = s1.shapes.add_textbox(Inches(1.02), Inches(4.32), Inches(5.40), Inches(0.32))
    lh_tf = lh_tb.text_frame
    lh_tf.margin_left = lh_tf.margin_top = lh_tf.margin_right = lh_tf.margin_bottom = 0
    lhp = lh_tf.paragraphs[0]
    lhp.text = f"GROUP MEMBERS ({len(TEAM_MEMBERS)})"
    lhp.font.name = "Segoe UI"
    lhp.font.size = Pt(10.5)
    lhp.font.bold = True
    lhp.font.color.rgb = CYAN_ACCENT

    names_tb = s1.shapes.add_textbox(Inches(1.02), Inches(4.70), Inches(3.55), Inches(2.22))
    names_tf = names_tb.text_frame
    names_tf.word_wrap = False
    names_tf.margin_left = names_tf.margin_top = names_tf.margin_right = names_tf.margin_bottom = 0

    ids_tb = s1.shapes.add_textbox(Inches(4.62), Inches(4.70), Inches(1.80), Inches(2.22))
    ids_tf = ids_tb.text_frame
    ids_tf.word_wrap = False
    ids_tf.margin_left = ids_tf.margin_top = ids_tf.margin_right = ids_tf.margin_bottom = 0

    for idx_m, member in enumerate(TEAM_MEMBERS):
        np_p = names_tf.paragraphs[0] if idx_m == 0 else names_tf.add_paragraph()
        np_p.text = f"{idx_m + 1}.  {member['name']}"
        np_p.font.name = "Segoe UI"
        np_p.font.size = Pt(12.2)
        np_p.font.bold = True
        np_p.font.color.rgb = WHITE
        np_p.space_after = Pt(7)

        ip_p = ids_tf.paragraphs[0] if idx_m == 0 else ids_tf.add_paragraph()
        ip_p.text = f"({member['student_id']})"
        ip_p.font.name = "Segoe UI"
        ip_p.font.size = Pt(12.2)
        ip_p.font.color.rgb = RGBColor(125, 211, 252)
        ip_p.alignment = PP_ALIGN.RIGHT
        ip_p.space_after = Pt(7)

    # Right Bottom Panel: Supervision & Project Metadata
    right_panel = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.85), Inches(4.15), Inches(5.85), Inches(2.88))
    right_panel.fill.solid()
    right_panel.fill.fore_color.rgb = NAVY_MID
    right_panel.line.color.rgb = RGBColor(51, 65, 85)
    right_panel.line.width = Pt(1.0)

    right_stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.85), Inches(4.15), Inches(5.85), Inches(0.07))
    right_stripe.fill.solid()
    right_stripe.fill.fore_color.rgb = CYAN_ACCENT
    right_stripe.line.fill.background()

    rtb = s1.shapes.add_textbox(Inches(7.07), Inches(4.32), Inches(5.42), Inches(2.58))
    rtf = rtb.text_frame
    rtf.word_wrap = True
    rtf.margin_left = rtf.margin_top = rtf.margin_right = rtf.margin_bottom = 0

    rp_lbl = rtf.paragraphs[0]
    rp_lbl.text = "SUPERVISED BY"
    rp_lbl.font.name = "Segoe UI"
    rp_lbl.font.size = Pt(10.5)
    rp_lbl.font.bold = True
    rp_lbl.font.color.rgb = CYAN_ACCENT
    rp_lbl.space_after = Pt(3)

    rp_name = rtf.add_paragraph()
    rp_name.text = INSTRUCTOR_NAME
    rp_name.font.name = "Segoe UI"
    rp_name.font.size = Pt(15)
    rp_name.font.bold = True
    rp_name.font.color.rgb = WHITE
    rp_name.space_after = Pt(2)

    rp_desig = rtf.add_paragraph()
    rp_desig.text = INSTRUCTOR_DESIGNATION
    rp_desig.font.name = "Segoe UI"
    rp_desig.font.size = Pt(11.5)
    rp_desig.font.color.rgb = RGBColor(203, 213, 225)
    rp_desig.space_after = Pt(12)

    meta_items = [
        ("Semester:  ", SEMESTER_LABEL),
        ("Dataset:  ", f"NIST NVD 2025 ({fe['final_unique_rows']:,} Unique CVEs)"),
        ("GitHub:  ", "akhtaruzzamananik/NLP-Project"),
    ]
    for k_txt, v_txt in meta_items:
        mp = rtf.add_paragraph()
        mp.space_after = Pt(6)
        r_k = mp.add_run()
        r_k.text = k_txt
        r_k.font.name = "Segoe UI"
        r_k.font.size = Pt(11.8)
        r_k.font.bold = True
        r_k.font.color.rgb = RGBColor(125, 211, 252)

        r_v = mp.add_run()
        r_v.text = v_txt
        r_v.font.name = "Segoe UI"
        r_v.font.size = Pt(11.8)
        r_v.font.color.rgb = WHITE

    # -----------------------------------------------------------------------
    # SLIDE 2: PROBLEM STATEMENT & MOTIVATION
    # -----------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Problem Definition & Real-World Motivation", "Why Automated NLP-Based CVE Vulnerability Severity Triage Matters", 2)
    add_kpi_box(s2, 0.55, 1.35, 2.85, 1.15, "30,000+ / yr", "Annual CVE Disclosures", RED_CRIT)
    add_kpi_box(s2, 3.65, 1.35, 2.85, 1.15, "4 Severity Tiers", "LOW · MEDIUM · HIGH · CRITICAL", ORANGE_ACC)
    add_kpi_box(s2, 6.75, 1.35, 2.85, 1.15, "10 Models / 7 Fam.", "Classical + DL + Transformer", CYAN_ACCENT)
    add_kpi_box(s2, 9.85, 1.35, 2.93, 1.15, "4 XAI Methods", "LIME · SHAP · Attention · Weights", GREEN_OK)

    add_card(
        s2, 0.55, 2.75, 6.0, 4.1, "The Cybersecurity Triage Bottleneck",
        [
            "Thousands of newly disclosed vulnerabilities await manual CVSS v3 scoring in NIST NVD every month.",
            "Delayed triage leaves Security Operations Centers (SOCs) unable to prioritize zero-day/n-day patches.",
            "Raw vulnerability advisories already encode attack vector, privilege needs, and impact in plain English.",
            "Manual reading does not scale — transparent, auditable NLP triage is critical for operational trust.",
        ],
        accent=RED_CRIT,
    )
    add_card(
        s2, 6.78, 2.75, 6.0, 4.1, "NLP Task Formulation & Expected Outputs",
        [
            "Task Type: Supervised 4-Class Text Classification mapped to official FIRST CVSS v3.1 qualitative severity tiers.",
            "Input: Raw English CVE advisory text (median 34 words, 97.5% <= 128 tokens).",
            "Outputs: Predicted severity class, calibrated 4-class probability distribution, and word-level XAI risk attribution.",
            "Deployment Goal: Real-time interactive Streamlit SOC workbench (< 55 ms/CVE on CPU).",
        ],
        accent=CYAN_ACCENT,
    )

    # -----------------------------------------------------------------------
    # SLIDE 3: DATASET COLLECTION & FILTERING
    # -----------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Dataset Collection & Principled CVSS v3.x Filtering", "Real-World NIST National Vulnerability Database (NVD) Corpus via Hugging Face", 3)
    add_card(
        s3, 0.55, 1.35, 6.2, 5.5, "Provenance & Zero-Arbitrary-Sampling Pipeline",
        [
            f"Public Source: stasvinokur/cve-and-cwe-dataset-1999-2025 ({ds['raw_total_rows']:,} total NVD records).",
            "Audit Finding: 98.54% raw SEVERITY match against CVSS-V3; enforced official FIRST CVSS v3.1 thresholds (0.1–3.9 LOW, 4.0–6.9 MEDIUM, 7.0–8.9 HIGH, 9.0–10.0 CRITICAL).",
            "Excluded legacy CVSS v2-only entries (which lacked the CRITICAL tier) and rejected/reserved placeholders.",
            f"Complete 2025 Temporal Window: {ds['filtered_rows']:,} valid CVEs spanning {ds['unique_cwe_count']} distinct CWE weakness types.",
            f"Leakage-Free Deduplication: Removed {fe['duplicates_removed']} exact/normalized duplicate descriptions BEFORE splitting -> {fe['final_unique_rows']:,} unique CVEs.",
            "Stratified 70% / 15% / 15% Split: Train = 8,204 | Val = 1,758 | Held-Out Test = 1,758.",
        ],
        accent=CYAN_ACCENT,
        font_sz=11.6,
    )
    add_styled_table(
        s3, 7.0, 1.45, 5.8, 2.75,
        ["Severity Tier", "CVSS v3 Range", "Raw 2025", "Share (%)", "Test Split"],
        [
            ["LOW (Minority)", "0.1 – 3.9", "446", "3.67%", "65"],
            ["MEDIUM (Majority)", "4.0 – 6.9", "5,464", "45.02%", "796"],
            ["HIGH", "7.0 – 8.9", "4,540", "37.41%", "646"],
            ["CRITICAL", "9.0 – 10.0", "1,687", "13.90%", "251"],
            ["TOTAL", "0.1 – 10.0", "12,137 (11,720 uniq)", "100.0%", "1,758"],
        ],
        font_sz=10.5,
    )
    add_card(
        s3, 7.0, 4.45, 5.8, 2.4, "Natural Imbalance & Unique Dataset Advantage",
        [
            f"Imbalance Ratio: {ds['imbalance_ratio']}x (MEDIUM vs. LOW) — authentic operational skew requiring imbalance-aware modeling.",
            "High Uniqueness: Specialized real-world NVD vulnerability triage corpus, distinct from overused spam/review datasets.",
        ],
        accent=ORANGE_ACC,
        font_sz=11.4,
    )

    # -----------------------------------------------------------------------
    # SLIDE 4: EDA — CLASS DISTRIBUTION & TEXT LENGTHS
    # -----------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Exploratory Data Analysis — Distributions & Length Profile", "Class Imbalance, Official CVSS v3 Cutoffs & Sequence Length Justification", 4)
    add_picture_fit(s4, FIGURES_DIR / "eda_01_class_distribution.png", 0.45, 1.3, 6.15, 4.55)
    add_picture_fit(s4, FIGURES_DIR / "eda_02_text_length_distribution.png", 6.72, 1.3, 6.15, 4.55)
    add_card(
        s4, 0.55, 5.95, 12.23, 1.08, "Key EDA Takeaways",
        [
            f"CVSS scores cluster around discrete CVSS v3 vector combinations (6.5, 7.5, 8.8, 9.8); mean description = {eda['overall_text_length']['word_mean']} words (median {eda['overall_text_length']['word_median']}), 97.49% <= 128 words — validating MAX_SEQ_LEN=128.",
        ],
        accent=CYAN_ACCENT,
        font_sz=11.0,
    )

    # -----------------------------------------------------------------------
    # SLIDE 5: EDA — WORD CLOUDS & CO-OCCURRENCE NETWORK
    # -----------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "3. Exploratory Data Analysis — Lexical & Co-occurrence Patterns", "Severity-Specific Word Clouds and Window-5 Security Term Co-occurrence Graph", 5)
    add_picture_fit(s5, FIGURES_DIR / "eda_03_wordclouds_by_severity.png", 0.42, 1.28, 6.2, 5.0)
    add_picture_fit(s5, FIGURES_DIR / "eda_06_cooccurrence_network.png", 6.70, 1.28, 6.2, 5.0)
    tb5 = s5.shapes.add_textbox(Inches(0.55), Inches(6.35), Inches(12.23), Inches(0.7))
    p5 = tb5.text_frame.paragraphs[0]
    p5.text = "Distinct lexical regimes emerge: CRITICAL highlights 'sql injection', 'launched remotely', 'unauthenticated'; MEDIUM centers on 'Cross-Site Scripting' & 'Stored XSS'; the co-occurrence graph splits cleanly into Web-XSS vs. Remote-Exploit-Injection clusters."
    p5.font.name = "Segoe UI"
    p5.font.size = Pt(11.0)
    p5.font.color.rgb = TEXT_DARK
    tb5.text_frame.word_wrap = True

    # -----------------------------------------------------------------------
    # SLIDE 6: EDA — CWE HEATMAP & N-GRAMS
    # -----------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "3. Exploratory Data Analysis — CWE Risk Profiles & N-Grams", "Mapping Top 15 Weakness Categories (CWE) and Multi-Word Security Phrases", 6)
    add_picture_fit(s6, FIGURES_DIR / "eda_07_cwe_severity_heatmap.png", 0.42, 1.28, 6.3, 5.55)
    add_picture_fit(s6, FIGURES_DIR / "eda_04_top_ngrams.png", 6.82, 1.32, 6.08, 3.65)
    add_card(
        s6, 6.85, 5.08, 6.0, 1.78, "Actionable Domain Findings",
        [
            "CWE-74 (Injection) is 56.4% CRITICAL; CWE-89 (SQLi) is 85.8% HIGH/CRITICAL; CWE-98 (PHP File Inclusion) is 91.8% HIGH.",
            "CWE-476 (NULL Deref) is 85.1% MEDIUM & 0.0% CRITICAL; stopwords account for 33.42% of raw tokens (vocab = 25,915).",
        ],
        accent=ORANGE_ACC,
        font_sz=10.8,
    )

    # -----------------------------------------------------------------------
    # SLIDE 7: PREPROCESSING & IMBALANCE HANDLING
    # -----------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "4. Data Preprocessing & Class Imbalance Handling", "Security-Aware Cleaning, Lemmatization vs. Stemming, and Minority-Class Recovery", 7)
    add_picture_fit(s7, FIGURES_DIR / "pre_01_imbalance_comparison.png", 0.45, 1.32, 7.6, 5.35)
    add_card(
        s7, 8.2, 1.38, 4.6, 2.55, "Security-Aware NLP Pipeline",
        [
            "Normalized URLs, hex hashes, & version ranges while preserving compounds (cross_site, use_after_free, out_of_bounds).",
            "Custom stopword filter retained critical qualifiers ('not', 'no', 'without', 'before', 'through').",
            "WordNet Lemmatization (Val Macro-F1 0.6014) beat Snowball Stemming (0.5972) & kept words readable for XAI.",
        ],
        accent=CYAN_ACCENT,
        font_sz=10.7,
    )
    add_card(
        s7, 8.2, 4.10, 4.6, 2.55, "Imbalance Handling Breakthrough",
        [
            "Baseline (No Handling): LOW-class Recall collapsed to just 15.4% (Macro-F1 = 0.5852).",
            "Balanced Class Weights boosted LOW Recall 3.4x -> 52.3% (Macro-F1 = 0.6014).",
            "Sparse SMOTE achieved top validation Macro-F1 = 0.6140 (+2.88 pts) & 50.8% LOW Recall.",
        ],
        accent=GREEN_OK,
        font_sz=10.7,
    )

    # -----------------------------------------------------------------------
    # SLIDE 8: FEATURE ENGINEERING & ABLATION
    # -----------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "5. Feature Engineering — 5 Representations & Ablation Study", "Comparing BoW, TF-IDF, 20 Cybersecurity Domain Cues, Word2Vec & BERT Embeddings", 8)
    add_picture_fit(s8, FIGURES_DIR / "fe_01_ablation_study.png", 0.45, 1.30, 7.55, 5.45)
    add_card(
        s8, 8.15, 1.35, 4.65, 2.8, "5 Justified Feature Families",
        [
            "Bag-of-Words (20k): Lexical unigram frequency baseline (AUC 0.842).",
            "TF-IDF (1–2g, sublinear TF): Down-weights NVD boilerplate, boosts attack bigrams (AUC 0.878).",
            "20 Domain Cybersecurity Features: CVSS-aligned vector/impact regex flags + structural cues.",
            "100-d SGNS Word2Vec (Train-only): Learned buffer->overflow (0.75), privilege->escalation (0.69), sql->injection (0.66).",
            "384-d Frozen MiniLM-BERT: Outperformed Word2Vec (+3.6 pts F1) -> motivates end-to-end fine-tuning.",
        ],
        accent=CYAN_ACCENT,
        font_sz=10.2,
    )
    add_card(
        s8, 8.15, 4.30, 4.65, 2.45, "Key Ablation Insight",
        [
            "Best Hybrid Feature Set: TF-IDF (1–2g) + 20 Domain Features (Weighted-F1 0.695, ROC-AUC 0.878).",
            "Naive concatenation of 384 dense general-domain BERT dims with sparse TF-IDF diluted L2 linear weights (AUC 0.855).",
        ],
        accent=ORANGE_ACC,
        font_sz=10.6,
    )

    # -----------------------------------------------------------------------
    # SLIDE 9: MODEL PORTFOLIO (10 MODELS, 7 FAMILIES)
    # -----------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "6. Model Development — 10 Models Across 7 Algorithm Families", "Comprehensive Coverage Exceeding CSE432 Requirements (>=8 Models, >=5 Families)", 9)
    add_styled_table(
        s9, 0.55, 1.35, 12.23, 5.45,
        ["#", "Algorithm Family", "Model", "Input Representation", "Imbalance Strategy"],
        [
            ["1", "Linear Models", "Logistic Regression", "TF-IDF (1–3g) + 20 Domain", "Tuned Soft Class Weights"],
            ["2", "Linear Models", "Calibrated Linear SVM", "TF-IDF (1–2g) + 20 Domain", "Balanced Class Weights"],
            ["3", "Probabilistic / Bayesian", "Multinomial Naive Bayes", "Bag-of-Words Unigrams", "Laplace Smoothing (α=1.0)"],
            ["4", "Probabilistic / Bayesian", "Complement Naive Bayes", "TF-IDF (1–2g)", "Skew-Corrected Complement"],
            ["5", "Tree-Based Models", "Decision Tree Classifier", "TF-IDF (1–2g) + 20 Domain", "Balanced Class Weights"],
            ["6", "Ensemble / Boosting", "Random Forest Classifier", "TF-IDF (1–2g) + 20 Domain", "Tuned Soft Class Weights"],
            ["7", "Ensemble / Boosting", "LightGBM Classifier", "Top-3k TF-IDF + 20 Domain", "Optuna Weight Power"],
            ["8", "CNN for Text (DL)", "TextCNN (Multi-Kernel 1D-CNN)", "100-d CVE Word2Vec Seq", "Smoothed Weighted CE"],
            ["9", "RNN / LSTM (DL)", "2-Layer BiLSTM + Self-Attention", "100-d CVE Word2Vec Seq", "Smoothed Weighted CE"],
            ["10", "Transformer (BERT)", "Fine-Tuned BERT (MiniLM-L6, 22.7M)", "Subword Tokens (Top 4L)", "Smoothed Weighted CE"],
            ["+", "Meta-Ensemble (5 Fam.)", "Hybrid Soft-Voting Ensemble", "Weighted Prob. Fusion", "Diverse Cross-Family Blend"],
        ],
        font_sz=10.0,
    )

    # -----------------------------------------------------------------------
    # SLIDE 10: DEEP LEARNING & TRANSFORMER LEARNING CURVES
    # -----------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "6. Deep Learning & Fine-Tuned BERT Convergence", "PyTorch CPU-Optimized Training Curves (Word2Vec Initialization & Layer-Wise BERT)", 10)
    add_picture_fit(s10, FIGURES_DIR / "dl_01_learning_curves.png", 0.45, 1.30, 6.15, 4.45)
    add_picture_fit(s10, FIGURES_DIR / "dl_02_bert_training_curve.png", 6.72, 1.30, 6.15, 4.45)
    add_card(
        s10, 0.55, 5.85, 12.23, 1.18, "Neural Training Highlights",
        [
            "TextCNN (696k params) peaked at Epoch 4 (Test Acc 71.05%, AUC 0.8908 in 124s); BiLSTM-Attention (973k params) peaked at Epoch 8 (AUC 0.8787) and provides token-level attention.",
            "End-to-End Fine-Tuning BERT (all-MiniLM-L6-v2, top 4 layers + head) boosted Macro-F1 by +14.06 pts (0.4677 -> 0.6083) and ROC-AUC by +10.06 pts (0.7674 -> 0.8680) over frozen embeddings.",
        ],
        accent=CYAN_ACCENT,
        font_sz=10.6,
    )

    # -----------------------------------------------------------------------
    # SLIDE 11: HYPERPARAMETER TUNING (BEFORE VS AFTER)
    # -----------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "7. Hyperparameter Tuning — 4 Models, 4 Optimization Methods", "GridSearchCV · RandomizedSearchCV · Optuna Bayesian Opt · DL Architecture Search", 11)
    add_picture_fit(s11, FIGURES_DIR / "tune_01_before_after_comparison.png", 0.42, 1.30, 6.25, 4.45)
    add_picture_fit(s11, FIGURES_DIR / "tune_02_optuna_history.png", 6.75, 1.30, 6.15, 4.45)
    add_card(
        s11, 0.55, 5.85, 12.23, 1.18, "Before vs. After Tuning Gains (Held-Out Test Set)",
        [
            "Logistic Regression (GridSearchCV 5-fold): Macro-F1 0.6182 -> 0.6630 (+4.48 pts), Accuracy 68.49% -> 73.09%, AUC 0.8869 -> 0.8965.",
            "Random Forest (RandomizedSearchCV): Macro-F1 0.6342 -> 0.6691 (+3.49 pts), ROC-AUC crossed 0.9001! TextCNN (kernels 1–4): +0.78 pts Macro-F1; LightGBM (Optuna): ROC-AUC 0.8902 -> 0.8959.",
        ],
        accent=GREEN_OK,
        font_sz=10.6,
    )

    # -----------------------------------------------------------------------
    # SLIDE 12: MASTER BENCHMARK RESULTS
    # -----------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "8. Experimental Results — Master 10-Model Leaderboard", "Held-Out Test Set Performance Across All 7 Algorithm Families (n = 1,758)", 12)
    add_picture_fit(s12, FIGURES_DIR / "eval_01_model_comparison_bar.png", 0.42, 1.30, 6.35, 5.55)
    lb_rows = [
        [
            r["model_name"],
            f"{r['accuracy']:.3f}",
            f"{r['macro_f1']:.4f}",
            f"{r['weighted_f1']:.3f}",
            f"{r['roc_auc_macro']:.4f}",
        ]
        for _, r in lb.iterrows()
    ]
    add_styled_table(
        s12, 6.88, 1.38, 5.95, 5.38,
        ["Model", "Acc", "Mac-F1", "Wt-F1", "AUC"],
        lb_rows,
        font_sz=9.2,
    )

    # -----------------------------------------------------------------------
    # SLIDE 13: CONFUSION MATRICES & ROC CURVES
    # -----------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    add_header(s13, "8. Diagnostic Evaluation — Confusion Matrices & Multi-Class ROC", "Zero/Near-Zero Extreme Misclassifications & Strong Class Separability (AUC > 0.90)", 13)
    add_picture_fit(s13, FIGURES_DIR / "eval_02_confusion_matrices.png", 0.42, 1.28, 6.15, 5.55)
    add_picture_fit(s13, FIGURES_DIR / "eval_03_roc_curves_multiclass.png", 6.68, 1.32, 6.22, 3.85)
    add_card(
        s13, 6.72, 5.28, 6.15, 1.58, "Safety-Critical Calibration Insights",
        [
            "0.0% of CRITICAL CVEs were misclassified as LOW by Tuned LightGBM & TextCNN (0.4% by Tuned LR).",
            "Hybrid Ensemble achieves highest Macro ROC-AUC = 0.9029 (Tuned RF LOW AUC = 0.9277, CRITICAL AUC = 0.9202).",
        ],
        accent=RED_CRIT,
        font_sz=10.6,
    )

    # -----------------------------------------------------------------------
    # SLIDE 14: XAI — LIME & TREESHAP
    # -----------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    add_header(s14, "9. Explainable AI — LIME Case Studies & TreeSHAP Domain Audit", "Verifying Model Reasoning Against Official FIRST CVSS v3.1 Security Rules", 14)
    add_picture_fit(s14, FIGURES_DIR / "xai_01_lime_case_studies.png", 0.42, 1.28, 6.18, 5.05)
    add_picture_fit(s14, FIGURES_DIR / "xai_03_shap_domain_features.png", 6.70, 1.28, 6.20, 5.05)
    tb14 = s14.shapes.add_textbox(Inches(0.55), Inches(6.38), Inches(12.23), Inches(0.68))
    p14 = tb14.text_frame.paragraphs[0]
    p14.text = "TreeSHAP aligns directly with CVSS v3.1 math: RCE (+0.227), Unauthenticated (+0.024) & Remote (+0.022) elevate CRITICAL risk, while DoS (-0.912), XSS (-0.835) & Local (-0.744) reduce CRITICAL risk. LIME isolates 'sql' & 'injection' on CVE-2025-4465 (CVSS 9.8)."
    p14.font.name = "Segoe UI"
    p14.font.size = Pt(10.8)
    p14.font.color.rgb = TEXT_DARK
    tb14.text_frame.word_wrap = True

    # -----------------------------------------------------------------------
    # SLIDE 15: XAI — NEURAL ATTENTION & DISCRIMINATIVE TERMS
    # -----------------------------------------------------------------------
    s15 = prs.slides.add_slide(blank)
    add_header(s15, "9. Explainable AI — Neural Attention Saliency & Global Weights", "Comparing BiLSTM Self-Attention, BERT 12-Head Attention & Learned Log-Odds", 15)
    add_picture_fit(s15, FIGURES_DIR / "xai_04_attention_saliency.png", 0.42, 1.28, 6.25, 5.05)
    add_picture_fit(s15, FIGURES_DIR / "xai_05_top_discriminative_terms.png", 6.75, 1.28, 6.15, 5.05)
    tb15 = s15.shapes.add_textbox(Inches(0.55), Inches(6.38), Inches(12.23), Inches(0.68))
    p15 = tb15.text_frame.paragraphs[0]
    p15.text = "BERT locks onto 'reflected' to separate HIGH Reflected XSS (7.1) from MEDIUM DOM XSS (6.5). XAI audit also uncovers CNA shortcut learning ('classified as critical' from VulDB), proving why XAI auditing is indispensable in security NLP."
    p15.font.name = "Segoe UI"
    p15.font.size = Pt(10.8)
    p15.font.color.rgb = TEXT_DARK
    tb15.text_frame.word_wrap = True

    # -----------------------------------------------------------------------
    # SLIDE 16: END-TO-END STREAMLIT APPLICATION
    # -----------------------------------------------------------------------
    s16 = prs.slides.add_slide(blank)
    add_header(
        s16,
        "10. End-to-End Application — VulnGuard NLP (Streamlit)",
        f"Live on Streamlit Cloud: {LIVE_APP_URL}  ·  5 Interactive Views, Light/Dark Mode & Live XAI",
        16,
    )
    overview_img = SCREENSHOTS_DIR / "app_01_overview.png"
    analyzer_img = SCREENSHOTS_DIR / "app_tab1_analyzer.png"
    batch_img = SCREENSHOTS_DIR / "app_tab2_batch.png"
    if overview_img.exists():
        left_shot = overview_img
        right_shot = analyzer_img if analyzer_img.exists() else batch_img
    else:
        left_shot = analyzer_img
        right_shot = batch_img

    add_picture_fit(s16, left_shot, 0.42, 1.28, 6.22, 4.66)
    add_picture_fit(s16, right_shot, 6.72, 1.28, 6.20, 4.66)
    add_card(
        s16, 0.55, 6.02, 12.23, 1.03, "Application Highlights (app.py — BreastWise-Inspired Fluent UI, 5 Interactive Pages)",
        [
            "Light/Dark theme toggle, custom SVG icons & Bento Hero dashboard · 7 live selectable models (~51 ms/CVE) with real-time token attribution, BiLSTM/BERT attention & on-demand LIME · Bulk CSV triage & prioritized export · Interactive Plotly benchmark & XAI explorer.",
        ],
        accent=CYAN_ACCENT,
        font_sz=10.2,
    )

    # -----------------------------------------------------------------------
    # SLIDE 17: ERROR ANALYSIS, DISCUSSION, CONCLUSION & Q&A
    # -----------------------------------------------------------------------
    s17 = prs.slides.add_slide(blank)
    add_header(s17, "11. Error Analysis, Discussion & Future Work", "Key Scientific Findings, Practical SOC Trade-Offs & Next-Generation Extensions", 17)
    add_card(
        s17, 0.55, 1.35, 6.0, 3.72, "Key Findings & Error Analysis",
        [
            f"84.93% of all errors ({err['adjacent_tier_errors']}/{err['total_errors']}) fall between ADJACENT tiers (e.g., CVSS 6.8 MEDIUM vs. 7.1 HIGH) — only ~4% of CVEs miss by >1 tier.",
            "Domain-engineered RF/LR + 20 Security Cues (0.669 Macro-F1, <0.1 ms/sample) outperformed general-domain BERT on 8.2k samples & CPU constraints — proving domain inductive bias matters.",
            "Hybrid 5-family ensemble delivered peak ROC-AUC (0.9029) and peak minority LOW F1 (0.5397).",
        ],
        accent=ORANGE_ACC,
        font_sz=11.3,
    )
    add_card(
        s17, 6.78, 1.35, 6.0, 3.72, "Future Research Roadmap",
        [
            "Domain-Pretrained Transformers: Fine-tune SecBERT / CySecBERT on GPU across multi-year NVD records (2018–2026).",
            "Multi-Output CVSS v4.0 Vector Prediction: Predict Attack Vector, Complexity, Privileges & CIA Impact jointly.",
            "CNA De-Biasing: Mask template severity adjectives during training so models generalize purely on root-cause semantics.",
            "Live SOC Integration: Connect Streamlit app directly to NIST NVD REST API v2.0 for real-time zero-day feeds.",
        ],
        accent=CYAN_ACCENT,
        font_sz=11.3,
    )
    banner = s17.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.22), Inches(12.23), Inches(1.80))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY_DARK
    banner.line.color.rgb = CYAN_ACCENT
    banner.line.width = Pt(1.5)
    btf = banner.text_frame
    btf.word_wrap = True
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    btf.margin_left = Inches(0.30)
    btf.margin_right = Inches(0.30)
    btf.margin_top = Inches(0.10)
    btf.margin_bottom = Inches(0.10)

    bp1 = btf.paragraphs[0]
    bp1.text = "Thank You!  —  Questions & Live Demo"
    bp1.font.name = "Segoe UI"
    bp1.font.size = Pt(22)
    bp1.font.bold = True
    bp1.font.color.rgb = WHITE
    bp1.alignment = PP_ALIGN.CENTER

    row1_members = "  ·  ".join(f"{m['name']} ({m['student_id']})" for m in TEAM_MEMBERS[:3])
    row2_members = "  ·  ".join(f"{m['name']} ({m['student_id']})" for m in TEAM_MEMBERS[3:])

    bp2 = btf.add_paragraph()
    bp2.text = row1_members
    bp2.font.name = "Segoe UI"
    bp2.font.size = Pt(11.2)
    bp2.font.bold = True
    bp2.font.color.rgb = RGBColor(186, 230, 253)
    bp2.alignment = PP_ALIGN.CENTER
    bp2.space_before = Pt(5)

    bp3 = btf.add_paragraph()
    bp3.text = row2_members
    bp3.font.name = "Segoe UI"
    bp3.font.size = Pt(11.2)
    bp3.font.bold = True
    bp3.font.color.rgb = RGBColor(186, 230, 253)
    bp3.alignment = PP_ALIGN.CENTER
    bp3.space_before = Pt(2)

    bp4 = btf.add_paragraph()
    bp4.text = f"Supervised by {INSTRUCTOR_NAME} ({INSTRUCTOR_DESIGNATION})  |  Live App: {LIVE_APP_URL}  |  {REPO_URL}"
    bp4.font.name = "Segoe UI"
    bp4.font.size = Pt(10.0)
    bp4.font.color.rgb = RGBColor(226, 232, 240)
    bp4.alignment = PP_ALIGN.CENTER
    bp4.space_before = Pt(5)

    out_pptx = PRESENTATION_DIR / "CSE432_NLP_Presentation.pptx"
    prs.save(str(out_pptx))
    print(f"[Phase 9A] Saved 17-slide PowerPoint presentation -> {out_pptx} ({out_pptx.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
