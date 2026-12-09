"""Phase 9B: Generate the complete, publication-grade 17-Section CSE432 Academic PDF Report.

Adheres strictly to all 17 required report sections in CSE432_NLP_Project_Guidelines.pdf:
  1. Cover Page                          10. Hyperparameter Tuning
  2. Abstract                            11. Experimental Results and Evaluation
  3. Introduction                        12. Explainability and Interpretation
  4. Literature Review / Related Work    13. End-to-End Application Description
  5. Dataset Description                 14. Discussion
  6. Exploratory Data Analysis           15. Conclusion and Future Work
  7. Data Preprocessing                  16. References
  8. Feature Engineering                 17. Appendix
  9. Model Development

Outputs:
    report/CSE432_NLP_Project_Report.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import (
    FIGURES_DIR,
    HF_DATASET_URL,
    LABELS,
    REPO_URL,
    REPORT_DIR,
    RESULTS_DIR,
    SCREENSHOTS_DIR,
    ensure_directories,
)

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Color Palette (Academic Navy + Cybersecurity Slate)
NAVY = colors.HexColor("#0F172A")
NAVY_ACCENT = colors.HexColor("#1E3A5F")
CYAN = colors.HexColor("#0284C7")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F1F5F9")
ZEBRA = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
TEXT_MAIN = colors.HexColor("#1E293B")


def make_styles():
    base = getSampleStyleSheet()
    s = {}
    s["h1"] = ParagraphStyle(
        "H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=14.5,
        leading=18, textColor=NAVY, spaceBefore=14, spaceAfter=6, keepWithNext=True,
    )
    s["h2"] = ParagraphStyle(
        "H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11.5,
        leading=15, textColor=NAVY_ACCENT, spaceBefore=10, spaceAfter=4, keepWithNext=True,
    )
    s["body"] = ParagraphStyle(
        "Body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.8,
        leading=14.2, textColor=TEXT_MAIN, alignment=TA_JUSTIFY, spaceAfter=6,
    )
    s["bullet"] = ParagraphStyle(
        "Bullet", parent=s["body"], leftIndent=16, firstLineIndent=-10, spaceAfter=3.5,
    )
    s["caption"] = ParagraphStyle(
        "Caption", parent=base["Italic"], fontName="Helvetica-Oblique", fontSize=8.6,
        leading=11.5, textColor=SLATE, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10,
    )
    s["tbl_caption"] = ParagraphStyle(
        "TblCaption", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=9.0,
        leading=12, textColor=NAVY_ACCENT, alignment=TA_LEFT, spaceBefore=8, spaceAfter=3, keepWithNext=True,
    )
    s["cell"] = ParagraphStyle(
        "Cell", parent=base["Normal"], fontName="Helvetica", fontSize=8.0,
        leading=10.5, textColor=TEXT_MAIN, alignment=TA_LEFT,
    )
    s["cell_c"] = ParagraphStyle("CellC", parent=s["cell"], alignment=TA_CENTER)
    s["cell_b"] = ParagraphStyle("CellB", parent=s["cell"], fontName="Helvetica-Bold")
    s["cell_h"] = ParagraphStyle(
        "CellH", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.2,
        leading=10.5, textColor=colors.white, alignment=TA_CENTER,
    )
    s["code"] = ParagraphStyle(
        "Code", parent=base["Code"], fontName="Courier", fontSize=7.8,
        leading=10.5, textColor=NAVY, backColor=LIGHT_BG, leftIndent=8, rightIndent=8,
        spaceBefore=4, spaceAfter=6,
    )
    s["ref"] = ParagraphStyle(
        "Ref", parent=base["Normal"], fontName="Helvetica", fontSize=8.5,
        leading=12.0, textColor=TEXT_MAIN, leftIndent=20, firstLineIndent=-20, spaceAfter=4,
    )
    s["callout"] = ParagraphStyle(
        "Callout", parent=s["body"], fontSize=9.3, leading=13.5, backColor=LIGHT_BG,
        borderColor=CYAN, borderWidth=0.8, borderPadding=7, spaceBefore=4, spaceAfter=8,
    )
    return s


def add_figure(story: list, img_path: Path, fig_num: int, caption: str, styles: dict, max_w: float = 6.45 * inch, max_h: float = 4.15 * inch) -> None:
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
    story.append(
        KeepTogether([
            Spacer(1, 4),
            rl_img,
            Paragraph(f"<b>Figure {fig_num}:</b> {caption}", styles["caption"]),
        ])
    )


def add_table(story: list, tbl_num: int, title: str, headers: list[str], rows: list[list[str]], col_widths: list[float], styles: dict, center_cols: set[int] | None = None) -> None:
    center_cols = center_cols or set()
    data = [[Paragraph(h, styles["cell_h"]) for h in headers]]
    for r_i, row in enumerate(rows):
        styled_row = []
        for c_i, val in enumerate(row):
            st_key = "cell_c" if c_i in center_cols else ("cell_b" if c_i == 0 and r_i == 0 else "cell")
            styled_row.append(Paragraph(str(val), styles[st_key]))
        data.append(styled_row)

    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ZEBRA]),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(Paragraph(f"Table {tbl_num}: {title}", styles["tbl_caption"]))
    story.append(tbl)
    story.append(Spacer(1, 8))


def section_heading(story: list, num: int, title: str, styles: dict) -> None:
    story.append(Paragraph(f"{num}. {title}", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.9, color=CYAN, spaceBefore=0, spaceAfter=6))


def on_page_decorator(canvas, doc):
    canvas.saveState()
    page_num = canvas.getPageNumber()
    if page_num > 1:
        w, h = A4
        # Running header
        canvas.setFont("Helvetica", 8.0)
        canvas.setFillColor(SLATE)
        canvas.drawString(0.75 * inch, h - 0.50 * inch, "CSE432: Natural Language Processing  |  VulnGuard NLP Project Report")
        canvas.drawRightString(w - 0.75 * inch, h - 0.50 * inch, "Akhtaruzzaman Anik & Al-Javin")
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(0.75 * inch, h - 0.57 * inch, w - 0.75 * inch, h - 0.57 * inch)

        # Running footer
        canvas.line(0.75 * inch, 0.58 * inch, w - 0.75 * inch, 0.58 * inch)
        canvas.drawString(0.75 * inch, 0.43 * inch, "Department of Computer Science and Engineering")
        canvas.drawRightString(w - 0.75 * inch, 0.43 * inch, f"Page {page_num}")
    canvas.restoreState()


def build_report() -> None:
    ensure_directories()
    styles = make_styles()

    # Load all authentic experimental JSON & CSV logs
    ds = json.loads((RESULTS_DIR / "dataset_summary.json").read_text(encoding="utf-8"))
    eda = json.loads((RESULTS_DIR / "eda_stats.json").read_text(encoding="utf-8"))
    sl = json.loads((RESULTS_DIR / "stem_vs_lemma.json").read_text(encoding="utf-8"))
    imb = json.loads((RESULTS_DIR / "imbalance_study.json").read_text(encoding="utf-8"))
    fe = json.loads((RESULTS_DIR / "feature_ablation.json").read_text(encoding="utf-8"))
    cls_res = json.loads((RESULTS_DIR / "classical_models_results.json").read_text(encoding="utf-8"))
    dl_res = json.loads((RESULTS_DIR / "dl_transformer_results.json").read_text(encoding="utf-8"))
    tune = json.loads((RESULTS_DIR / "tuning_comparison.json").read_text(encoding="utf-8"))
    err = json.loads((RESULTS_DIR / "error_analysis.json").read_text(encoding="utf-8"))
    xai = json.loads((RESULTS_DIR / "xai_summary.json").read_text(encoding="utf-8"))
    lb = pd.read_csv(RESULTS_DIR / "master_leaderboard.csv")

    out_pdf = REPORT_DIR / "CSE432_NLP_Project_Report.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.78 * inch,
        bottomMargin=0.75 * inch,
        title="VulnGuard NLP — CSE432 Natural Language Processing Project Report",
        author="Akhtaruzzaman Anik, Al-Javin",
    )

    story: list = []

    # =======================================================================
    # 1. COVER PAGE
    # =======================================================================
    banner_tbl = Table(
        [[Paragraph(
            "<font color='white' size='12'><b>DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING</b></font><br/>"
            "<font color='#BAE6FD' size='10'>CSE432: Natural Language Processing — Term Project Report</font>",
            ParagraphStyle("CovBan", alignment=TA_CENTER, leading=18),
        )]],
        colWidths=[6.75 * inch],
    )
    banner_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("TOPPADDING", (0, 0), (-1, -1), 16),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 16),
        ("BOX", (0, 0), (-1, -1), 1.5, CYAN),
    ]))
    story.append(Spacer(1, 0.35 * inch))
    story.append(banner_tbl)
    story.append(Spacer(1, 0.65 * inch))

    story.append(Paragraph(
        "<b>VulnGuard NLP</b>",
        ParagraphStyle("CovTitle", fontName="Helvetica-Bold", fontSize=28, leading=32, textColor=NAVY, alignment=TA_CENTER),
    ))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "Automated Multi-Class CVE Vulnerability Severity Classification<br/>with Explainable Artificial Intelligence",
        ParagraphStyle("CovSub", fontName="Helvetica-Bold", fontSize=15.5, leading=21, textColor=NAVY_ACCENT, alignment=TA_CENTER),
    ))
    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="55%", thickness=2.0, color=CYAN, hAlign="CENTER"))
    story.append(Spacer(1, 14))
    story.append(Paragraph(
        "An End-to-End Empirical Evaluation of 10 NLP Models Across 7 Algorithm Families<br/>"
        "on the 2025 NIST National Vulnerability Database Corpus with LIME, SHAP, Neural Attention &amp; Streamlit",
        ParagraphStyle("CovTag", fontName="Helvetica-Oblique", fontSize=10.5, leading=15, textColor=SLATE, alignment=TA_CENTER),
    ))
    story.append(Spacer(1, 0.65 * inch))

    # Submitted By Table
    team_tbl = Table(
        [
            [Paragraph("<b>Submitted By</b>", styles["cell_h"]), Paragraph("<b>Email / GitHub</b>", styles["cell_h"]), Paragraph("<b>Student ID</b>", styles["cell_h"])],
            [Paragraph("<b>Akhtaruzzaman Anik</b>", styles["cell"]), Paragraph("akhtaruzzamananik31@gmail.com  |  @akhtaruzzamananik", styles["cell"]), Paragraph("<i>[Insert ID]</i>", styles["cell_c"])],
            [Paragraph("<b>Al-Javin</b>", styles["cell"]), Paragraph("aljavin2002@gmail.com  |  @aljavin", styles["cell"]), Paragraph("<i>[Insert ID]</i>", styles["cell_c"])],
        ],
        colWidths=[1.85 * inch, 3.65 * inch, 1.25 * inch],
    )
    team_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY_ACCENT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ZEBRA]),
        ("GRID", (0, 0), (-1, -1), 0.6, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(team_tbl)
    story.append(Spacer(1, 0.35 * inch))

    meta_tbl = Table(
        [
            [Paragraph("<b>Course Code &amp; Title</b>", styles["cell_b"]), Paragraph("CSE432: Natural Language Processing", styles["cell"])],
            [Paragraph("<b>Problem Domain</b>", styles["cell_b"]), Paragraph("Cybersecurity — Automated Software Vulnerability Severity Triage", styles["cell"])],
            [Paragraph("<b>Dataset Source</b>", styles["cell_b"]), Paragraph(f"NIST NVD 2025 CVSS v3.x ({HF_DATASET_URL})", styles["cell"])],
            [Paragraph("<b>GitHub Repository</b>", styles["cell_b"]), Paragraph(REPO_URL, styles["cell"])],
            [Paragraph("<b>Course Instructor</b>", styles["cell_b"]), Paragraph("<i>[Course Instructor Name, Department of CSE]</i>", styles["cell"])],
            [Paragraph("<b>Submission Date</b>", styles["cell_b"]), Paragraph("December 2026", styles["cell"])],
        ],
        colWidths=[1.85 * inch, 4.90 * inch],
    )
    meta_tbl.setStyle(TableStyle([
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [LIGHT_BG, colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_tbl)
    story.append(PageBreak())

    # =======================================================================
    # TABLE OF CONTENTS
    # =======================================================================
    story.append(Paragraph("Table of Contents", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=1.0, color=CYAN, spaceAfter=8))
    toc_items = [
        ("1.", "Cover Page"),
        ("2.", "Abstract"),
        ("3.", "Introduction"),
        ("4.", "Literature Review / Related Work"),
        ("5.", "Dataset Description"),
        ("6.", "Exploratory Data Analysis (Figures 1–7)"),
        ("7.", "Data Preprocessing & Class Imbalance Handling (Tables 3–5, Figure 8)"),
        ("8.", "Feature Engineering & 7-Way Ablation Study (Tables 6–8, Figure 9)"),
        ("9.", "Model Development — 10 Models Across 7 Algorithm Families (Table 9, Figures 10–11)"),
        ("10.", "Hyperparameter Tuning — 4 Optimization Methods (Table 10, Figures 12–13)"),
        ("11.", "Experimental Results, Unified Evaluation & Error Analysis (Tables 11–12, Figures 14–18)"),
        ("12.", "Explainability and Model Interpretation — LIME, SHAP & Attention (Figures 19–23)"),
        ("13.", "End-to-End Application Description — VulnGuard NLP Streamlit Platform (Figures 24–25)"),
        ("14.", "Discussion"),
        ("15.", "Conclusion and Future Work"),
        ("16.", "References (20 IEEE Academic Citations)"),
        ("17.", "Appendix — Reproducibility, Hyperparameters & Complete Per-Class Reports"),
    ]
    toc_tbl = Table(
        [[Paragraph(f"<b>{n}</b>", styles["cell_c"]), Paragraph(t, styles["cell"])] for n, t in toc_items],
        colWidths=[0.55 * inch, 6.20 * inch],
    )
    toc_tbl.setStyle(TableStyle([
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, ZEBRA]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.3, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    story.append(toc_tbl)
    story.append(Spacer(1, 14))

    # =======================================================================
    # 2. ABSTRACT
    # =======================================================================
    section_heading(story, 2, "Abstract", styles)
    story.append(Paragraph(
        "The exponential rise in publicly disclosed software vulnerabilities—exceeding 30,000 Common Vulnerabilities and "
        "Exposures (CVEs) annually—has created severe triage backlogs in the National Vulnerability Database (NVD), leaving "
        "Security Operations Centers (SOCs) exposed while awaiting manual Common Vulnerability Scoring System (CVSS) ratings. "
        "This project presents <b>VulnGuard NLP</b>, a complete end-to-end Natural Language Processing system that automatically "
        "classifies raw English vulnerability advisory descriptions into the four official CVSS v3.x qualitative severity tiers "
        "(<b>LOW</b>, <b>MEDIUM</b>, <b>HIGH</b>, and <b>CRITICAL</b>) while providing transparent word-level explanations.",
        styles["body"],
    ))
    story.append(Paragraph(
        f"Starting from {ds['raw_total_rows']:,} historical NVD records (1999–2025), we establish a principled, leakage-free "
        f"2025 CVSS v3.x benchmark corpus of <b>{fe['final_unique_rows']:,} unique vulnerabilities</b> spanning {ds['unique_cwe_count']} "
        f"Common Weakness Enumeration (CWE) categories with a natural {ds['imbalance_ratio']}x class imbalance. We conduct thorough "
        "exploratory analytics, evaluate security-aware preprocessing and four class-imbalance remedies (boosting minority LOW-class "
        "recall by 3.4x from 15.4% to 52.3%), and benchmark five feature representations—Bag-of-Words, sublinear TF-IDF (1–2g), "
        "20 CVSS-aligned cybersecurity domain features, 100-dimensional Skip-Gram Word2Vec embeddings trained in-domain, and "
        "384-dimensional contextual MiniLM-BERT embeddings.",
        styles["body"],
    ))
    story.append(Paragraph(
        "We systematically develop and evaluate <b>10 distinct NLP models across 7 algorithm families</b> (Linear Models, "
        "Probabilistic/Bayesian, Tree-Based, Ensemble/Boosting, Multi-Kernel 1D-CNN, 2-Layer BiLSTM with Additive Self-Attention, "
        "and Fine-Tuned BERT Transformer) alongside a 5-family Soft-Voting Meta-Ensemble. Hyperparameter optimization across four "
        "architectures using GridSearchCV, RandomizedSearchCV, Optuna Bayesian Optimization, and structured neural search improves "
        "held-out Test Macro-F1 by up to <b>+4.48 points</b>. On the held-out test split (n = 1,758), <b>Tuned Random Forest</b> "
        "achieves the top single-model score (<b>0.6691 Macro-F1</b>, <b>73.21% Accuracy</b>, <b>0.9001 Macro ROC-AUC</b>), while "
        "our <b>Hybrid Multi-Family Ensemble</b> achieves peak <b>0.9029 Macro ROC-AUC</b> and <b>0.5397 minority LOW F1</b>. "
        "Crucially, <b>84.93%</b> of all errors fall strictly between adjacent CVSS tiers, with <b>0.0%</b> of CRITICAL flaws "
        "misclassified as LOW by Tuned LightGBM and TextCNN. Four Explainable AI methods (LIME, LinearSHAP, TreeSHAP, and "
        "BiLSTM/BERT attention saliency) confirm alignment with FIRST CVSS v3.1 rules while surfacing CNA template-wording bias. "
        "Finally, we deploy all models in an interactive four-view <b>Streamlit</b> web application delivering ~51 ms live triage.",
        styles["body"],
    ))
    story.append(Paragraph(
        "<b>Keywords:</b> Natural Language Processing, Cybersecurity, CVE Severity Classification, CVSS v3, Text Classification, "
        "Deep Learning, TextCNN, BiLSTM-Attention, BERT Fine-Tuning, Explainable AI, LIME, SHAP, Streamlit.",
        styles["callout"],
    ))

    # =======================================================================
    # 3. INTRODUCTION
    # =======================================================================
    section_heading(story, 3, "Introduction", styles)
    story.append(Paragraph("3.1 Background & Real-World Motivation", styles["h2"]))
    story.append(Paragraph(
        "Modern digital infrastructure relies on millions of open-source and proprietary software components. Whenever a security "
        "flaw is discovered, it is assigned a Common Vulnerabilities and Exposures (CVE) identifier and published with a concise "
        "natural-language advisory describing the affected software, attack vector, authentication prerequisites, and technical impact "
        "[1]. Downstream enterprise vulnerability management depends heavily on the NIST National Vulnerability Database (NVD), "
        "where human analysts map each textual advisory to a standardized Common Vulnerability Scoring System (CVSS v3.1) base score "
        "ranging from 0.1 to 10.0 and corresponding severity ratings: <b>LOW (0.1–3.9)</b>, <b>MEDIUM (4.0–6.9)</b>, "
        "<b>HIGH (7.0–8.9)</b>, and <b>CRITICAL (9.0–10.0)</b> [2].",
        styles["body"],
    ))
    story.append(Paragraph(
        "However, vulnerability disclosure volume has outpaced manual triage capacity. Since 2024, NVD has experienced substantial "
        "enrichment delays where thousands of published CVEs remain unanalyzed for days or weeks. During this window of exposure, "
        "threat actors weaponize newly disclosed bugs within hours while defenders lack reliable severity labels to prioritize patching. "
        "Because every newly published CVE immediately includes a textual description, automated Natural Language Processing (NLP) offers "
        "a high-leverage mechanism to estimate severity instantaneously upon disclosure.",
        styles["body"],
    ))

    story.append(Paragraph("3.2 Problem Definition & Expected Outputs", styles["h2"]))
    story.append(Paragraph(
        "We formulate automated CVE vulnerability triage as a <b>4-Class Supervised Multi-Class Text Classification</b> problem. "
        "Given an unstructured English CVE disclosure text <i>x</i>, a model learns a mapping <i>f(x) → (ŷ, p, E)</i>, where:",
        styles["body"],
    ))
    for b in [
        "<b>Predicted Qualitative Severity (ŷ ∈ {LOW, MEDIUM, HIGH, CRITICAL}):</b> Directly actionable triage tier aligned with FIRST CVSS v3.1 thresholds.",
        "<b>Calibrated Class Probabilities (p ∈ [0,1]⁴):</b> Risk-ranking probabilities allowing SOC analysts to prioritize top CRITICAL candidates first.",
        "<b>Explainable Attribution (E):</b> Token-level LIME/SHAP/Attention attributions and detected attack-vector cues so analysts can audit <i>why</i> an alert was escalated.",
    ]:
        story.append(Paragraph(f"•  {b}", styles["bullet"]))

    story.append(Paragraph("3.3 Project Objectives", styles["h2"]))
    for b in [
        "Construct a clean, temporally coherent, leakage-free 2025 NVD CVSS v3.x benchmark corpus with documented data auditing.",
        "Perform exhaustive EDA (class imbalance, length distributions, word clouds, n-grams, stopwords, co-occurrence network, CWE risk heatmaps).",
        "Design security-aware preprocessing, class-imbalance mitigation, and 5 diverse NLP feature sets with controlled ablation.",
        "Develop, tune, and benchmark 10 models across 7 algorithm families—spanning classical ML, tree ensembles, CNN, BiLSTM-Attention, and Fine-Tuned BERT—on realistic CPU hardware (Intel i5, 8 GB RAM).",
        "Audit model trustworthiness with four XAI techniques (LIME, LinearSHAP, TreeSHAP, Neural Attention) and deploy a live Streamlit SOC workbench.",
    ]:
        story.append(Paragraph(f"•  {b}", styles["bullet"]))

    # =======================================================================
    # 4. LITERATURE REVIEW / RELATED WORK
    # =======================================================================
    section_heading(story, 4, "Literature Review / Related Work", styles)
    story.append(Paragraph(
        "Automated vulnerability scoring from unstructured security text sits at the intersection of cybersecurity informatics "
        "and applied NLP. Early studies by Bozorgi et al. [3] and Spanos et al. [4] demonstrated that Bag-of-Words and TF-IDF "
        "features extracted from NVD descriptions combined with Support Vector Machines (SVM), Logistic Regression, and Decision "
        "Trees can accurately predict qualitative vulnerability severity and exploitability. Sahin and Tosun [5] further showed "
        "that ensemble tree methods such as Random Forests and Gradient Boosted Decision Trees (LightGBM [11]) capture non-linear "
        "interactions between attack-vector keywords and weakness types.",
        styles["body"],
    ))
    story.append(Paragraph(
        "With the advent of neural NLP, researchers applied dense word representations such as Word2Vec Skip-Gram [7] and deep "
        "sequence architectures to cybersecurity text. Kim [8] introduced multi-kernel 1D Convolutional Neural Networks (TextCNN) "
        "capable of extracting local n-gram vulnerability signatures (e.g., <i>'arbitrary code execution'</i>, <i>'stack-based buffer "
        "overflow'</i>), while Han et al. [6] applied Word2Vec + CNNs to predict NVD severity directly from CVE descriptions. "
        "Recurrent architectures such as Bidirectional LSTMs augmented with additive self-attention (Bahdanau et al. [9]; Yang et al. "
        "[10]) improved long-range context modeling across multi-sentence advisories while exposing interpretable token attention weights.",
        styles["body"],
    ))
    story.append(Paragraph(
        "More recently, Pretrained Transformer models such as BERT [12] and compact distilled variants like MiniLM [13] enabled "
        "contextual transfer learning for vulnerability triage and CWE categorization (Kuehn et al. [14]; Shahid and Debar [15]). "
        "Despite strong benchmarks on large multi-year GPU corpora, prior work highlights three practical gaps that our project "
        "explicitly addresses: (1) <b>Severe Class Imbalance</b>—minority LOW and CRITICAL classes are frequently neglected when "
        "studies optimize raw Accuracy rather than Macro-F1 (Chawla et al. [16]); (2) <b>Compute &amp; Latency Realities</b>—many "
        "SOCs run triage on CPU-constrained infrastructure where domain-engineered classical models and compact CNNs merit rigorous "
        "head-to-head comparison against fine-tuned Transformers; and (3) <b>Lack of Multi-Method XAI Auditing</b>—black-box severity "
        "scores are rarely trusted by security analysts unless accompanied by local LIME [17], game-theoretic SHAP [18, 19], and "
        "attention saliency verification [20].",
        styles["body"],
    ))

    # =======================================================================
    # 5. DATASET DESCRIPTION
    # =======================================================================
    section_heading(story, 5, "Dataset Description", styles)
    story.append(Paragraph(
        f"We utilize the publicly available real-world <b>NVD CVE and CWE Dataset (1999–2025)</b> hosted on Hugging Face Datasets "
        f"(<font color='#0284C7'>{HF_DATASET_URL}</font>) [20], curated directly from official NIST National Vulnerability Database "
        f"feeds [1]. The raw archive contains <b>{ds['raw_total_rows']:,}</b> vulnerability records spanning 27 years across 8 attributes "
        "(Table 1). To ensure scientific rigor, label consistency, and zero arbitrary subsampling, we performed a transparent data audit "
        "and applied three principled filtering rules:",
        styles["body"],
    ))
    for b in [
        f"<b>CVSS v3.x Schema Consistency:</b> Out of {ds['raw_total_rows']:,} raw entries, 76,036 lacked a CVSS v3 score (primarily legacy CVSS v2-only records which lacked the CRITICAL tier). Auditing the {ds['all_years_valid_cvss3_rows']:,} valid CVSS v3 records revealed a <b>{ds['cvss3_severity_match_rate_pct']}%</b> exact agreement between the raw SEVERITY string and numeric CVSS-V3 (1.46% reflected CVSS v4/v2 labels). We deterministically derived targets from numeric CVSS-V3 using official FIRST CVSS v3.1 cutoffs (0.1–3.9 LOW, 4.0–6.9 MEDIUM, 7.0–8.9 HIGH, 9.0–10.0 CRITICAL) for 100% label integrity.",
        "<b>Placeholder &amp; Rejected Entry Removal:</b> Excluded rejected/reserved NVD placeholders ('** REJECT **', '** RESERVED **', 'Rejected reason:') and degenerate descriptions under 20 characters.",
        f"<b>Complete 2025 Temporal Window:</b> Selected 100% of all valid 2025 CVSS v3 vulnerabilities (<b>{ds['filtered_rows']:,} records</b> across <b>{ds['unique_cwe_count']} distinct CWE categories</b>, 1.42 MB Parquet). Using one complete modern calendar year eliminates arbitrary random downsampling, captures contemporary 2025 vulnerability patterns (e.g., modern WordPress/web XSS, PHP/API SQLi, memory safety), and enables thorough multi-family training and tuning on local 8 GB RAM CPU hardware.",
    ]:
        story.append(Paragraph(f"•  {b}", styles["bullet"]))

    add_table(
        story, 1, "Filtered Working Dataset Schema (data/cve_cvss3_clean.parquet, N = 12,137)",
        ["Column Name", "Data Type", "Missing", "Description & Role in Pipeline"],
        [
            ["cve_id", "string", "0", "Unique NIST CVE identifier (e.g., CVE-2025-0014); metadata & error tracing"],
            ["year", "int64", "0", "Publication year extracted from cve_id (2025 complete temporal cohort)"],
            ["description", "string", "0", "Primary unstructured English vulnerability disclosure text (NLP Input)"],
            ["cvss_v3", "float64", "0", "Numeric FIRST CVSS v3.x base score (0.1–10.0) used to verify target tiers"],
            ["severity", "string", "0", "Qualitative 4-class target label: LOW, MEDIUM, HIGH, CRITICAL"],
            ["label", "int64", "0", "Integer target encoding (LOW=0, MEDIUM=1, HIGH=2, CRITICAL=3)"],
            ["cwe_id", "string", "0", "Common Weakness Enumeration tag (379 unique CWEs; used for EDA audit only, excluded from text model input to avoid label leakage)"],
        ],
        [1.15 * inch, 0.75 * inch, 0.65 * inch, 4.20 * inch],
        styles, center_cols={1, 2},
    )

    add_table(
        story, 2, "Class Distribution of 2025 CVSS v3.x Corpus Before & After Leakage-Free Deduplication",
        ["Severity Class", "CVSS v3.1 Cutoff", "Raw 2025 Count", "Raw Share (%)", "Deduplicated Count", "Mean Word Len"],
        [
            ["LOW", "0.1 – 3.9", f"{ds['filtered_class_counts']['LOW']:,}", f"{ds['filtered_class_percentages']['LOW']:.2f}%",
             f"{fe['split_class_counts']['train']['LOW'] + fe['split_class_counts']['val']['LOW'] + fe['split_class_counts']['test']['LOW']:,}",
             f"{eda['class_breakdown']['LOW']['word_mean']:.1f}"],
            ["MEDIUM", "4.0 – 6.9", f"{ds['filtered_class_counts']['MEDIUM']:,}", f"{ds['filtered_class_percentages']['MEDIUM']:.2f}%",
             f"{fe['split_class_counts']['train']['MEDIUM'] + fe['split_class_counts']['val']['MEDIUM'] + fe['split_class_counts']['test']['MEDIUM']:,}",
             f"{eda['class_breakdown']['MEDIUM']['word_mean']:.1f}"],
            ["HIGH", "7.0 – 8.9", f"{ds['filtered_class_counts']['HIGH']:,}", f"{ds['filtered_class_percentages']['HIGH']:.2f}%",
             f"{fe['split_class_counts']['train']['HIGH'] + fe['split_class_counts']['val']['HIGH'] + fe['split_class_counts']['test']['HIGH']:,}",
             f"{eda['class_breakdown']['HIGH']['word_mean']:.1f}"],
            ["CRITICAL", "9.0 – 10.0", f"{ds['filtered_class_counts']['CRITICAL']:,}", f"{ds['filtered_class_percentages']['CRITICAL']:.2f}%",
             f"{fe['split_class_counts']['train']['CRITICAL'] + fe['split_class_counts']['val']['CRITICAL'] + fe['split_class_counts']['test']['CRITICAL']:,}",
             f"{eda['class_breakdown']['CRITICAL']['word_mean']:.1f}"],
            ["TOTAL", "0.1 – 10.0", f"{ds['filtered_rows']:,}", "100.00%", f"{fe['final_unique_rows']:,}", f"{eda['overall_text_length']['word_mean']:.1f}"],
        ],
        [1.10 * inch, 1.05 * inch, 1.15 * inch, 1.00 * inch, 1.35 * inch, 1.10 * inch],
        styles, center_cols={1, 2, 3, 4, 5},
    )

    # =======================================================================
    # 6. EXPLORATORY DATA ANALYSIS
    # =======================================================================
    section_heading(story, 6, "Exploratory Data Analysis", styles)
    story.append(Paragraph(
        f"Comprehensive exploratory analysis was conducted on all {eda['total_samples']:,} 2025 CVE records to characterize "
        "class skew, sequence lengths, lexical diversity, stopword load, multi-word security phrases, term co-occurrence topology, "
        "and CWE weakness-to-severity mappings.",
        styles["body"],
    ))
    story.append(Paragraph(
        f"<b>Class Imbalance &amp; CVSS Modalities (Figure 1):</b> The corpus exhibits a natural <b>{ds['imbalance_ratio']}x imbalance</b> "
        "between MEDIUM (45.0%) and minority LOW (3.7%), with HIGH accounting for 37.4% and CRITICAL for 13.9%. The numeric CVSS "
        "histogram reveals pronounced discrete spikes at canonical CVSS vector scores—particularly 5.3, 6.5 (authenticated/stored "
        "XSS), 7.1–7.5 (reflected XSS / DoS / high-impact local), 8.8 (authenticated RCE/SQLi), and 9.8 (unauthenticated remote "
        "code execution / SQLi). Crucially, dense mass sits immediately around the 7.0 and 9.0 cutoffs, predicting that boundary "
        "ambiguity between adjacent tiers will dominate model errors.",
        styles["body"],
    ))
    add_figure(story, FIGURES_DIR / "eda_01_class_distribution.png", 1, "CVSS v3.x qualitative class distribution (left) and numeric base-score histogram with official FIRST severity cutoffs (right).", styles)

    ol = eda["overall_text_length"]
    story.append(Paragraph(
        f"<b>Sequence Length Profile (Figure 2):</b> CVE descriptions average <b>{ol['word_mean']} words</b> (median {ol['word_median']}, "
        f"std {ol['word_std']}), with a 95th percentile of <b>{ol['word_p95']} words</b> and <b>{ol['pct_within_max_seq_len_128']}%</b> "
        "fitting entirely within 128 words. This directly justifies setting MAX_SEQ_LEN=128 for TextCNN/BiLSTM and 96 subwords for "
        "CPU BERT fine-tuning, avoiding quadratic attention waste while retaining virtually complete text coverage.",
        styles["body"],
    ))
    add_figure(story, FIGURES_DIR / "eda_02_text_length_distribution.png", 2, "CVE description word-count histogram/KDE with 95th percentile & sequence limit markers (left) and severity-wise length boxplots (right).", styles)

    story.append(Paragraph(
        "<b>Lexical Regimes &amp; Word Clouds (Figure 3):</b> Severity-stratified word clouds confirm strong semantic separation "
        "even prior to modeling. LOW advisories emphasize terms such as <i>'problematic'</i>, <i>'complexity'</i>, and <i>'difficult'</i>; "
        "MEDIUM highlights <i>'Cross-Site Scripting'</i>, <i>'Stored XSS'</i>, and <i>'Missing Authorization'</i>; HIGH elevates "
        "<i>'Reflected XSS'</i>, <i>'Request Forgery'</i>, <i>'buffer overflow'</i>, and <i>'code execution'</i>; and CRITICAL "
        "is dominated by <i>'sql injection'</i>, <i>'launched remotely'</i>, <i>'unauthenticated attacker'</i>, and <i>'arbitrary code'</i>.",
        styles["body"],
    ))
    add_figure(story, FIGURES_DIR / "eda_03_wordclouds_by_severity.png", 3, "High-contrast severity-specific word clouds contrasting discriminative security vocabulary across LOW, MEDIUM, HIGH, and CRITICAL CVEs.", styles, max_h=4.35 * inch)

    vc = eda["vocabulary"]
    story.append(Paragraph(
        f"<b>N-Grams, Stopwords &amp; Vocabulary Richness (Figures 4–5):</b> The raw corpus contains <b>{vc['raw_total_tokens']:,} total "
        f"tokens</b> and <b>{vc['raw_vocab_size']:,} unique vocabulary terms</b> (Type-Token Ratio = {vc['raw_ttr']}). Standard English "
        f"stopwords ('the', 'to', 'in', 'of', 'this', 'and') represent <b>{vc['stopword_pct']}%</b> of all tokens (180.4k occurrences). "
        "Top bigrams and trigrams—such as <i>'cross-site scripting'</i> (2,294), <i>'improper neutralization'</i> (1,997), "
        "<i>'exploit disclosed public'</i> (1,823), and <i>'allows stored xss'</i> (1,057)—demonstrate why bigram/trigram TF-IDF "
        "and multi-kernel 1D-CNNs are strongly suited for vulnerability text.",
        styles["body"],
    ))
    add_figure(story, FIGURES_DIR / "eda_04_top_ngrams.png", 4, "Top 15 most frequent unigrams, bigrams, and trigrams in the 2025 NVD CVE corpus (English stopwords removed).", styles)
    add_figure(story, FIGURES_DIR / "eda_05_stopwords_and_vocab.png", 5, "Top 15 stopword frequencies (left) and token/vocabulary reduction after stopword filtering (right).", styles)

    story.append(Paragraph(
        "<b>Word Co-occurrence Topology &amp; CWE Severity Mapping (Figures 6–7):</b> Window-5 co-occurrence analysis partitions the "
        "corpus into two dense semantic communities: (1) a <i>Web Input Validation Cluster</i> (<i>cross-site</i>, <i>scripting</i>, "
        "<i>xss</i>, <i>neutralization</i>, <i>input</i>, <i>stored</i>) and (2) a <i>Remote Exploitation Cluster</i> (<i>exploit</i>, "
        "<i>disclosed</i>, <i>public</i>, <i>remotely</i>, <i>injection</i>, <i>manipulation</i>, <i>critical</i>, <i>code</i>). "
        "Cross-tabulating the top 15 CWEs confirms stark structural risk differences: <b>CWE-74 (Injection)</b> is 56.4% CRITICAL, "
        "<b>CWE-89 (SQL Injection)</b> is 85.8% HIGH/CRITICAL, <b>CWE-98 (PHP File Inclusion)</b> is 91.8% HIGH, and "
        "<b>CWE-416 (Use-After-Free)</b> is 86.4% HIGH, whereas <b>CWE-476 (NULL Pointer Dereference)</b> is 85.1% MEDIUM and 0.0% CRITICAL.",
        styles["body"],
    ))
    add_figure(story, FIGURES_DIR / "eda_06_cooccurrence_network.png", 6, "Window-5 cybersecurity term co-occurrence heatmap (left) and force-directed co-occurrence network graph (right).", styles)
    add_figure(story, FIGURES_DIR / "eda_07_cwe_severity_heatmap.png", 7, "Row-normalized severity distribution across the top 15 Common Weakness Enumeration (CWE) categories in 2025.", styles, max_h=4.35 * inch)

    # =======================================================================
    # 7. DATA PREPROCESSING
    # =======================================================================
    section_heading(story, 7, "Data Preprocessing", styles)
    story.append(Paragraph(
        "To guarantee zero train-test data leakage and preserve cybersecurity semantics, our preprocessing pipeline executes in five "
        "strictly ordered stages implemented in <b>src/text_utils.py</b> and <b>src/03_preprocess_features.py</b>:",
        styles["body"],
    ))
    for b in [
        f"<b>Leakage-Free Deduplication:</b> Removed <b>{fe['duplicates_removed']}</b> exact and case-normalized duplicate CVE descriptions prior to splitting ({fe['initial_rows']:,} → <b>{fe['final_unique_rows']:,} unique CVEs</b>), preventing identical advisories from appearing across train and test folds.",
        "<b>Security-Aware Normalization:</b> Replaced raw URLs (<i>urltoken</i>), CVE cross-references (<i>cveref</i>), long hex hashes (<i>hextoken</i>), and dotted version strings like 2.14.3 (<i>vernum</i>) while preserving compound security phrases (<i>cross_site</i>, <i>use_after_free</i>, <i>out_of_bounds</i>, <i>server_side</i>, <i>denial_of_service</i>, <i>pre_auth</i>).",
        "<b>Custom Security Stopword Filtering:</b> Standard NLTK English stopwords were pruned of 14 security-critical negation and scope qualifiers (<i>'not'</i>, <i>'no'</i>, <i>'nor'</i>, <i>'without'</i>, <i>'before'</i>, <i>'through'</i>, <i>'after'</i>, <i>'all'</i>, <i>'any'</i>, <i>'only'</i>, <i>'under'</i>, <i>'above'</i>, <i>'below'</i>, <i>'between'</i>) so phrases like <i>'without authentication'</i> retain full severity meaning.",
        "<b>Stemming vs. Lemmatization Benchmark (Table 3):</b> Controlled validation benchmarking showed that WordNet Lemmatization reduced vocabulary by 10.4% (19,505 → 17,480) and outperformed Snowball Stemming (Macro-F1 0.6014 vs. 0.5972) while keeping tokens human-readable for LIME and SHAP interpretation.",
        "<b>Zero-Leakage Stratified 70/15/15 Split (Table 4):</b> Partitioned into Train (8,204), Validation (1,758), and Held-Out Test (1,758) splits with random_state=42. Every vectorizer, scaler, Word2Vec model, and resampler was fitted exclusively on Train.",
    ]:
        story.append(Paragraph(f"•  {b}", styles["bullet"]))

    add_table(
        story, 3, "Controlled Stemming vs. Lemmatization Comparison (Validation Set, Balanced Logistic Regression)",
        ["Text Normalization Variant", "Train Vocab Size", "Val Accuracy", "Val Macro-F1", "Val Weighted-F1", "Val ROC-AUC"],
        [
            [k, f"{sl[k]['train_unique_tokens']:,}", f"{sl[k]['accuracy']:.4f}", f"{sl[k]['macro_f1']:.4f}",
             f"{sl[k]['weighted_f1']:.4f}", f"{sl[k]['roc_auc_macro']:.4f}"]
            for k in ["Raw Cleaned (No Reduction)", "Snowball Stemming", "WordNet Lemmatization"]
        ],
        [2.05 * inch, 1.05 * inch, 0.90 * inch, 0.92 * inch, 0.95 * inch, 0.88 * inch],
        styles, center_cols={1, 2, 3, 4, 5},
    )

    add_table(
        story, 4, "Stratified Train / Validation / Test Split Distribution (N = 11,720 Unique CVEs)",
        ["Split", "Ratio", "LOW", "MEDIUM", "HIGH", "CRITICAL", "Total"],
        [
            ["Train (70%)", "70.0%", str(fe["split_class_counts"]["train"]["LOW"]), str(fe["split_class_counts"]["train"]["MEDIUM"]),
             str(fe["split_class_counts"]["train"]["HIGH"]), str(fe["split_class_counts"]["train"]["CRITICAL"]), f"{fe['split_sizes']['train']:,}"],
            ["Validation (15%)", "15.0%", str(fe["split_class_counts"]["val"]["LOW"]), str(fe["split_class_counts"]["val"]["MEDIUM"]),
             str(fe["split_class_counts"]["val"]["HIGH"]), str(fe["split_class_counts"]["val"]["CRITICAL"]), f"{fe['split_sizes']['val']:,}"],
            ["Held-Out Test (15%)", "15.0%", str(fe["split_class_counts"]["test"]["LOW"]), str(fe["split_class_counts"]["test"]["MEDIUM"]),
             str(fe["split_class_counts"]["test"]["HIGH"]), str(fe["split_class_counts"]["test"]["CRITICAL"]), f"{fe['split_sizes']['test']:,}"],
        ],
        [1.55 * inch, 0.75 * inch, 0.82 * inch, 0.92 * inch, 0.85 * inch, 0.92 * inch, 0.94 * inch],
        styles, center_cols={1, 2, 3, 4, 5, 6},
    )

    story.append(Paragraph("7.1 Class Imbalance Handling Experiments", styles["h2"]))
    story.append(Paragraph(
        "Because LOW vulnerabilities comprise only 3.67% of the corpus, unweighted empirical risk minimization severely neglects "
        "the minority class (<b>LOW Recall = 15.38%</b>, Table 5). We systematically compared three imbalance remedies fitted "
        "strictly on the training fold: balanced inverse-frequency class weights, Random Oversampling, and sparse TF-IDF SMOTE [16] "
        "(balancing all four training classes from [302, 3715, 3014, 1173] to 3,715 samples each). Balanced class weights increased "
        "LOW Recall <b>3.4x</b> (15.38% → 52.31%), while SMOTE achieved the peak validation Macro-F1 of <b>0.6140</b> (+2.88 pts). "
        "For neural models and hyperparameter tuning, we adopt continuous power-smoothed inverse-frequency class weights "
        "<i>w_c ∝ (N / (K · n_c))^p</i> (p ∈ [0.45, 0.95]), avoiding synthetic interpolation overhead while simultaneously preserving "
        "both minority recall and overall accuracy.",
        styles["body"],
    ))
    add_table(
        story, 5, "Class Imbalance Handling Comparison on Validation Set (TF-IDF + Logistic Regression)",
        ["Imbalance Strategy", "Val Accuracy", "Val Macro-F1", "Val Weighted-F1", "LOW Recall", "LOW F1", "CRITICAL F1"],
        [
            [lbl_map, f"{imb['strategies'][k]['accuracy']:.4f}", f"{imb['strategies'][k]['macro_f1']:.4f}",
             f"{imb['strategies'][k]['weighted_f1']:.4f}", f"{imb['strategies'][k]['low_recall']:.4f}",
             f"{imb['strategies'][k]['low_f1']:.4f}", f"{imb['strategies'][k]['critical_f1']:.4f}"]
            for k, lbl_map in [
                ("no_handling", "No Handling (Baseline)"),
                ("class_weight_balanced", "Balanced Class Weights"),
                ("random_oversampling", "Random Oversampling"),
                ("smote", "SMOTE (Sparse TF-IDF)"),
            ]
        ],
        [1.75 * inch, 0.82 * inch, 0.85 * inch, 0.95 * inch, 0.80 * inch, 0.74 * inch, 0.84 * inch],
        styles, center_cols={1, 2, 3, 4, 5, 6},
    )
    add_figure(story, FIGURES_DIR / "pre_01_imbalance_comparison.png", 8, "Training class counts before/after SMOTE resampling (left) and validation Macro-F1 / minority LOW-class recall across imbalance remedies (right).", styles)

    # =======================================================================
    # 8. FEATURE ENGINEERING
    # =======================================================================
    section_heading(story, 8, "Feature Engineering", styles)
    story.append(Paragraph(
        "Vulnerability advisories combine precise lexical indicators (e.g., <i>'SQL injection'</i>, <i>'Reflected XSS'</i>) with "
        "broader syntactic risk context (e.g., authentication requirements and attack scope). Accordingly, we engineered and "
        "empirically ablated <b>five complementary feature representations</b>, all fitted strictly on the training split:",
        styles["body"],
    ))
    for b in [
        "<b>1. Bag-of-Words (BoW):</b> Unigram term counts (min_df=3, max_df=0.90; 4,500 active features) serving as a pure frequency baseline.",
        "<b>2. Sublinear TF-IDF (Unigrams + Bigrams):</b> Logarithmic term-frequency scaling (1 + log tf) with inverse document frequency (13,792 baseline features; expanded to 35,000 1–3 grams during tuning) to down-weight ubiquitous NVD boilerplate ('vulnerability', 'version', 'affects') and amplify discriminative attack phrases.",
        "<b>3. 20 Domain-Specific Cybersecurity Features (Table 6):</b> Handcrafted CVSS v3.1-aligned binary attack-vector, authentication, and technical-impact indicators combined with structural complexity cues.",
        "<b>4. In-Domain 100-dim Skip-Gram Word2Vec (Table 7):</b> Trained from scratch on our 8,204 training CVEs (900,754 skip-gram pairs, 5 negative samples, 5 epochs in PyTorch, vocab=5,786) to capture domain synonymy and initialize our deep learning embedding layers.",
        "<b>5. Contextual BERT Embeddings (384-dim):</b> Attention-masked mean-pooled representations extracted from pretrained <i>sentence-transformers/all-MiniLM-L6-v2</i> (6-layer BertModel) to benchmark frozen contextual transfer against task-specific lexical features and end-to-end fine-tuning.",
    ]:
        story.append(Paragraph(f"•  {b}", styles["bullet"]))

    add_table(
        story, 6, "20 Engineered Cybersecurity Domain Features Grouped by CVSS v3.1 Semantics",
        ["Feature Group", "Engineered Features", "Cybersecurity Justification"],
        [
            ["Attack Vector & Auth (5)", "is_remote, is_local, is_unauthenticated, requires_auth_or_priv, requires_user_interaction",
             "Directly mirrors CVSS v3 Exploitability metrics (AV, PR, UI) that separate CRITICAL remote pre-auth flaws from LOW/MEDIUM local flaws."],
            ["Impact & Exploit Class (10)", "has_rce_code_exec, has_sqli, has_xss, has_csrf_ssrf, has_buffer_memory, has_dos_crash, has_priv_escalation, has_info_disclosure, has_auth_bypass, has_path_file_upload",
             "Encodes high-signal CWE/impact semantics (e.g., RCE/SQLi/Memory Corruption -> HIGH/CRITICAL; XSS/DoS/Info Disclosure -> MEDIUM)."],
            ["Structural & Lexical (5)", "char_len_log, word_count_log, avg_word_len, acronym_count, has_version_or_func_ref",
             "Captures advisory verbosity, technical density (SQL/PHP/XSS/RCE acronyms), and code-level specificity."],
        ],
        [1.45 * inch, 2.55 * inch, 2.75 * inch],
        styles,
    )

    w2v_rows = [[w, ", ".join(neigh[:5])] for w, neigh in fe["word2vec_semantic_neighbors"].items()]
    add_table(
        story, 7, "Qualitative Verification of In-Domain 100-d Skip-Gram Word2Vec Nearest Neighbors (Cosine Similarity)",
        ["Query Security Term", "Top-5 Learned Nearest Neighbors (Cosine Similarity)"],
        w2v_rows,
        [1.55 * inch, 5.20 * inch],
        styles,
    )

    add_table(
        story, 8, "7-Way Controlled Feature Engineering Ablation Study (Validation Set, Balanced Logistic Regression)",
        ["Feature Representation", "Dim", "Val Acc", "Val Macro-F1", "Val Wt-F1", "Val ROC-AUC"],
        [
            [r["feature_set"], f"{r['n_features']:,}", f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}",
             f"{r['weighted_f1']:.4f}", f"{r['roc_auc_macro']:.4f}"]
            for r in fe["feature_ablation"]
        ],
        [2.55 * inch, 0.72 * inch, 0.80 * inch, 0.90 * inch, 0.88 * inch, 0.90 * inch],
        styles, center_cols={1, 2, 3, 4, 5},
    )
    add_figure(story, FIGURES_DIR / "fe_01_ablation_study.png", 9, "Validation performance across all 7 feature representations, confirming TF-IDF + 20 Domain Features achieves peak Weighted-F1 (0.695) and Macro ROC-AUC (0.878).", styles)

    # =======================================================================
    # 9. MODEL DEVELOPMENT
    # =======================================================================
    section_heading(story, 9, "Model Development", styles)
    story.append(Paragraph(
        "Exceeding the CSE432 minimum requirement of 8 models across 5 algorithm families, we developed and systematically "
        "benchmarked <b>10 distinct NLP classifiers spanning 7 algorithm families</b>—plus a 5-family Soft-Voting Meta-Ensemble "
        "(Table 9)—all trained reproducibly on local Intel Core i5-1135G7 (4 physical cores, 8 GB RAM) hardware:",
        styles["body"],
    ))
    add_table(
        story, 9, "Portfolio of 10 NLP Models Across 7 Algorithm Families + Hybrid Meta-Ensemble",
        ["#", "Algorithm Family", "Model", "Feature Representation & Architectural Design"],
        [
            ["1", "Linear Models", "Logistic Regression", "Multinomial L2-regularized softmax classifier on TF-IDF + scaled 20 Domain Features."],
            ["2", "Linear Models", "Calibrated Linear SVM", "Max-margin LinearSVC wrapped in 3-fold Platt sigmoid calibration (CalibratedClassifierCV) for calibrated probabilities."],
            ["3", "Probabilistic / Bayesian", "Multinomial Naive Bayes", "Generative multinomial likelihood over BoW unigrams with Laplace smoothing (α=1.0)."],
            ["4", "Probabilistic / Bayesian", "Complement Naive Bayes", "Skew-corrected Naive Bayes estimating weights from complement-class TF-IDF statistics [Rennie et al.]."],
            ["5", "Tree-Based Models", "Decision Tree", "CART classifier (max_depth=25, min_samples_leaf=4) providing an interpretable non-linear single-tree baseline."],
            ["6", "Ensemble / Boosting", "Random Forest", "Bagged ensemble of 200–300 randomized CART trees reducing single-tree variance on high-dimensional sparse text."],
            ["7", "Ensemble / Boosting", "LightGBM", "Leaf-wise histogram Gradient Boosted Decision Trees [11] over Top-2.5k/3k named TF-IDF terms + 20 raw Domain Features."],
            ["8", "CNN for Text (DL)", "TextCNN (1D-CNN)", "PyTorch Kim-2014 [8] architecture: Word2Vec-initialized 100-d embeddings -> parallel multi-kernel Conv1D (k=3,4,5; tuned k=1,2,3,4) -> Global Max Pooling -> LayerNorm -> Dropout -> Linear (696k params)."],
            ["9", "RNN / LSTM (DL)", "BiLSTM-Attention", "PyTorch 2-layer Bidirectional LSTM (hidden=96x2) initialized with CVE Word2Vec + masked Additive Self-Attention [9] returning exact token weights (973k params)."],
            ["10", "Transformer (BERT)", "Fine-Tuned BERT (MiniLM-L6)", "6-layer, 12-head BertForSequenceClassification (all-MiniLM-L6-v2, 22.7M total params; top 4 Transformer layers + pooler + classifier fine-tuned with differential AdamW LR & length-bucketed batching)."],
            ["+", "Meta-Ensemble", "Hybrid Soft-Voting Ensemble", "Validation-weighted probability fusion across 5 diverse families: 0.35 Tuned LightGBM + 0.25 Tuned LR + 0.15 Calibrated SVM + 0.15 Tuned TextCNN + 0.10 Fine-Tuned BERT."],
        ],
        [0.32 * inch, 1.35 * inch, 1.45 * inch, 3.63 * inch],
        styles, center_cols={0},
    )

    story.append(Paragraph(
        "<b>Deep Learning &amp; Transformer Convergence (Figures 10–11):</b> Both PyTorch neural models trained with power-smoothed "
        "weighted Cross-Entropy (power=0.60), gradient clipping (1.0), CosineAnnealingLR, and early stopping on validation Macro-F1. "
        "TextCNN converged cleanly in 124s (best Epoch 4, Test Macro-F1 0.6368, ROC-AUC 0.8908), while BiLSTM-Attention peaked at "
        "Epoch 8 (Test Macro-F1 0.6235, ROC-AUC 0.8787). End-to-end fine-tuning of MiniLM-L6 BERT (3 epochs, max_len=96, differential "
        "LR 6e-5 backbone / 4e-4 head) elevated Macro-F1 by <b>+14.06 points</b> (0.4677 → 0.6083) and ROC-AUC by <b>+10.06 points</b> "
        "(0.7674 → 0.8680) relative to frozen embeddings in Phase 3.",
        styles["body"],
    ))
    add_figure(story, FIGURES_DIR / "dl_01_learning_curves.png", 10, "PyTorch TextCNN and BiLSTM-Attention training/validation loss (left) and validation Macro-F1 / accuracy convergence (right).", styles)
    add_figure(story, FIGURES_DIR / "dl_02_bert_training_curve.png", 11, "Fine-Tuned BERT (MiniLM-L6-v2) loss convergence (left) and epoch-wise validation Macro-F1, Weighted-F1, and Macro ROC-AUC (right).", styles)

    # =======================================================================
    # 10. HYPERPARAMETER TUNING
    # =======================================================================
    section_heading(story, 10, "Hyperparameter Tuning", styles)
    story.append(Paragraph(
        "Exceeding the minimum requirement of tuning three models, we systematically tuned <b>four distinct models spanning Linear, "
        "Bagging Ensemble, Gradient Boosting, and Deep Learning families</b> using four distinct optimization methodologies "
        "(<b>GridSearchCV</b>, <b>RandomizedSearchCV</b>, <b>Optuna Bayesian TPE Optimization</b>, and <b>Structured Neural "
        "Architecture Search</b>). Every search optimized Macro-F1 strictly on training/validation folds before a single final "
        "evaluation on the held-out test set (Table 10, Figures 12–13).",
        styles["body"],
    ))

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
    add_table(
        story, 10, "Before vs. After Hyperparameter Tuning Comparison on Held-Out Test Set (n = 1,758)",
        ["Model", "Optimization Method", "Test Macro-F1 (Before → After)", "Test Accuracy", "Test Macro ROC-AUC"],
        tune_rows,
        [1.15 * inch, 1.55 * inch, 1.55 * inch, 1.15 * inch, 1.35 * inch],
        styles, center_cols={2, 3, 4},
    )
    story.append(Paragraph(
        "<b>Key Tuning Findings:</b> Expanding Logistic Regression to trigrams (1–3g, 35k features, C=5.0, soft power=0.60 weights) "
        "yielded the largest Macro-F1 surge (<b>+4.48 pts</b>, 0.6182 → 0.6630; Accuracy +4.60%). RandomizedSearchCV on Random Forest "
        "(n_estimators=300, max_features=0.03, unrestricted depth, soft class weights) improved Macro-F1 by <b>+3.49 pts</b> to "
        "<b>0.6691</b> and broke the <b>0.9001 Macro ROC-AUC</b> barrier. Adding unigram kernel size k=1 to TextCNN (kernels 1,2,3,4) "
        "allowed direct capture of atomic severity cues ('sql', 'rce', 'xss'), improving Macro-F1 (+0.78 pts) and Accuracy (+0.91%). "
        "Optuna TPE Bayesian Optimization on LightGBM (25 trials; fANOVA confirmed learning_rate=0.293 and num_leaves=0.242 as most "
        "influential) improved Validation Macro-F1 (0.6184 → 0.6266) and Test ROC-AUC (0.8902 → <b>0.8959</b>), while demonstrating "
        "classic single-validation-fold early-stopping variance on Test Macro-F1 (0.6608 → 0.6452).",
        styles["body"],
    ))
    add_figure(story, FIGURES_DIR / "tune_01_before_after_comparison.png", 12, "Before vs. After hyperparameter tuning impact on held-out Test Macro-F1 (left), Accuracy, and Macro ROC-AUC (right).", styles)
    add_figure(story, FIGURES_DIR / "tune_02_optuna_history.png", 13, "Optuna Bayesian Optimization convergence trajectory (left) and fANOVA hyperparameter importance ranking (right) for LightGBM.", styles)

    # =======================================================================
    # 11. EXPERIMENTAL RESULTS AND EVALUATION
    # =======================================================================
    section_heading(story, 11, "Experimental Results and Evaluation", styles)
    story.append(Paragraph(
        "Table 11 consolidates the final held-out test set benchmark across all <b>10 distinct NLP models spanning 7 algorithm "
        "families</b> plus our 5-family Hybrid Soft-Voting Meta-Ensemble (ranked by primary imbalance-aware metric, Macro-F1).",
        styles["body"],
    ))

    lb_rows = []
    for _, r in lb.iterrows():
        lb_rows.append([
            r["model_name"],
            r["family"],
            f"{r['accuracy']:.4f}",
            f"<b>{r['macro_f1']:.4f}</b>",
            f"{r['weighted_f1']:.4f}",
            f"{r['roc_auc_macro']:.4f}",
            f"{r['f1_LOW']:.3f}",
            f"{r['f1_CRITICAL']:.3f}",
            f"{r['inference_ms_per_sample']:.3f}" if r["inference_ms_per_sample"] < 1 else f"{r['inference_ms_per_sample']:.2f}",
        ])
    add_table(
        story, 11, "Master Held-Out Test Set Leaderboard Across All 7 Algorithm Families (n = 1,758)",
        ["Model", "Family", "Acc", "Mac-F1", "Wt-F1", "AUC", "LOW F1", "CRIT F1", "ms/CVE"],
        lb_rows,
        [1.48 * inch, 1.25 * inch, 0.56 * inch, 0.60 * inch, 0.56 * inch, 0.58 * inch, 0.56 * inch, 0.58 * inch, 0.58 * inch],
        styles, center_cols={2, 3, 4, 5, 6, 7, 8},
    )

    add_figure(story, FIGURES_DIR / "eval_01_model_comparison_bar.png", 14, "Unified test benchmark comparing Macro-F1, Weighted-F1, and Macro ROC-AUC across all 10 models and the Hybrid Meta-Ensemble.", styles)
    add_figure(story, FIGURES_DIR / "eval_02_confusion_matrices.png", 15, "Row-normalized (%) and raw-count Confusion Matrices across four representative algorithm families (LightGBM, Linear, TextCNN, BERT).", styles, max_h=4.35 * inch)
    add_figure(story, FIGURES_DIR / "eval_03_roc_curves_multiclass.png", 16, "One-vs-Rest multi-class ROC curves for Tuned Random Forest (left: LOW AUC 0.9277, CRITICAL AUC 0.9202) and cross-family Macro ROC overlay (right).", styles)
    add_figure(story, FIGURES_DIR / "eval_04_per_class_f1_heatmap.png", 17, "Per-severity-class F1-score heatmap illustrating minority LOW and CRITICAL recovery across all models.", styles, max_h=4.0 * inch)
    add_figure(story, FIGURES_DIR / "eval_05_accuracy_vs_latency.png", 18, "Operational SOC deployment trade-off: Held-out Macro-F1 vs. single-CVE CPU inference latency (log scale).", styles)

    story.append(Paragraph("11.1 Quantitative &amp; Qualitative Error Analysis", styles["h2"]))
    story.append(Paragraph(
        f"Auditing all {err['total_errors']} test errors produced by our top single model ({err['analyzed_model']}, overall error rate "
        f"{err['error_rate_pct']}%) uncovers a vital operational safety property: <b>{err['adjacent_tier_error_share_pct']}%</b> "
        f"({err['adjacent_tier_errors']}/{err['total_errors']}) of errors occur strictly between <b>adjacent CVSS tiers</b> "
        "(primarily HIGH ↔ MEDIUM and HIGH ↔ CRITICAL). Severe two-tier misses account for under 4.1% of test CVEs, and "
        "<b>0.0%</b> of CRITICAL vulnerabilities are misclassified as LOW by Tuned LightGBM and TextCNN (only 1 of 251, or 0.4%, "
        "by Tuned LR). Table 12 highlights concrete boundary cases where CVSS scores lie immediately beside the 7.0 or 9.0 cutoffs "
        "or where missing privilege/scope details in terse disclosures induce irreducible text ambiguity.",
        styles["body"],
    ))
    err_rows = [
        [e["cve_id"], f"{e['cvss_v3']:.1f}", e["true_severity"], e["predicted_severity"], f"{e['confidence']:.1%}", e["description_snippet"][:105] + "..."]
        for e in err["representative_misclassified_cves"][:6]
    ]
    add_table(
        story, 12, "Representative High-Confidence Boundary Misclassifications on Held-Out Test Set",
        ["CVE ID", "CVSS", "True", "Pred", "Conf", "Advisory Snippet"],
        err_rows,
        [1.02 * inch, 0.45 * inch, 0.68 * inch, 0.68 * inch, 0.54 * inch, 3.38 * inch],
        styles, center_cols={1, 2, 3, 4},
    )

    # =======================================================================
    # 12. EXPLAINABILITY AND INTERPRETATION
    # =======================================================================
    section_heading(story, 12, "Explainability and Interpretation", styles)
    story.append(Paragraph(
        "In cybersecurity operations, black-box risk scores are insufficient: SOC analysts must verify <i>which exact words and "
        "attack indicators</i> drove a CRITICAL escalation. We therefore applied <b>four complementary Explainable AI (XAI) "
        "frameworks</b> across linear, tree-ensemble, recurrent, and transformer models:",
        styles["body"],
    ))
    story.append(Paragraph(
        "<b>1. Local Perturbation Explanations via LIME (Figure 19):</b> LIME perturbations across four representative test CVEs "
        "confirm human-aligned reasoning. On CRITICAL <i>CVE-2025-4465</i> (CVSS 9.8, CWE-74, Conf 96.1%), the top drivers are "
        "<b>'sql' (+0.236)</b>, <b>'injection' (+0.188)</b>, and <b>'remotely' (+0.072)</b>. Strikingly, LIME distinguishes two "
        "CWE-79 XSS flaws across tiers: <b>'Reflected' (+0.422)</b> + <b>'XSS' (+0.180)</b> elevate <i>CVE-2025-26588</i> (CVSS 7.1) "
        "to HIGH, whereas <b>'DOM' (+0.118)</b> + <b>'Based' (+0.111)</b> assign <i>CVE-2025-30893</i> (CVSS 6.5) to MEDIUM. On LOW "
        "<i>CVE-2025-3688</i> (CVSS 2.4), <b>'remotely' (-0.102)</b> actively pushes against LOW.",
        styles["body"],
    ))
    add_figure(story, FIGURES_DIR / "xai_01_lime_case_studies.png", 19, "LIME local word-level attribution across representative LOW, MEDIUM, HIGH, and CRITICAL test CVEs.", styles, max_h=4.2 * inch)

    story.append(Paragraph(
        "<b>2. Global LinearSHAP &amp; Directional TreeSHAP on 20 Domain Features (Figures 20–21):</b> LinearSHAP confirms that "
        "our engineered cybersecurity cues (<i>has_xss</i>, <i>has_sqli</i>, <i>is_local</i>, <i>has_rce_code_exec</i>, "
        "<i>has_buffer_memory</i>, <i>is_remote</i>, <i>has_dos_crash</i>, <i>is_unauthenticated</i>) rank at the very top of "
        "global multi-class attribution. More profoundly, directional TreeSHAP on Tuned LightGBM validates that our model learned "
        "the exact mathematical structure of FIRST CVSS v3.1 purely from text: when present, <b>has_rce_code_exec (+0.227)</b>, "
        "<b>is_unauthenticated (+0.024)</b>, and <b>is_remote (+0.022)</b> elevate CRITICAL log-odds, whereas <b>has_dos_crash (-0.912)</b>, "
        "<b>has_xss (-0.835)</b>, <b>is_local (-0.744)</b>, and <b>has_info_disclosure (-0.335)</b> suppress CRITICAL risk.",
        styles["body"],
    ))
    add_figure(story, FIGURES_DIR / "xai_02_shap_global_tfidf.png", 20, "Global LinearSHAP stacked multi-class importance across top 18 TF-IDF n-grams and domain features (Tuned Logistic Regression).", styles)
    add_figure(story, FIGURES_DIR / "xai_03_shap_domain_features.png", 21, "TreeSHAP importance of cybersecurity domain features (left) and directional impact on CRITICAL log-odds when present (right).", styles)

    story.append(Paragraph(
        "<b>3. Neural Attention Saliency &amp; CNA Shortcut Discovery (Figures 22–23):</b> Visualizing BiLSTM additive self-attention "
        "alongside Fine-Tuned BERT 12-head [CLS] attention reveals both semantic acuity and an important real-world bias. BERT cleanly "
        "concentrates peak attention on <i>'reflected'</i> for HIGH XSS (CVSS 7.1) and <i>'site'/'scripting'/'xss'</i> for MEDIUM XSS "
        "(CVSS 6.5). Simultaneously, on VulDB-authored CNA advisories (<i>CVE-2025-4465</i>), BERT places peak attention on the "
        "template adjective <i>'critical'</i> (from <i>'classified as critical'</i>), whereas LIME on Logistic Regression relies "
        "primarily on technical root causes (<i>'sql'</i>, <i>'injection'</i>). Global log-odds weights (Figure 23) confirm authentic "
        "technical signatures—<i>'authentication' (+2.62)</i>, <i>'takeover' (+2.20)</i>, <i>'command' (+1.63)</i>, and "
        "<i>'[Domain] has_sqli' (+1.59)</i> for CRITICAL; <i>'privilege' (+3.07)</i>, <i>'execute code' (+1.73)</i>, and "
        "<i>'uaf' (+1.58)</i> for HIGH.",
        styles["body"],
    ))
    add_figure(story, FIGURES_DIR / "xai_04_attention_saliency.png", 22, "Token-level neural saliency heatmaps comparing BiLSTM Additive Self-Attention (left) and Fine-Tuned BERT 12-Head [CLS] Attention (right).", styles, max_h=4.35 * inch)
    add_figure(story, FIGURES_DIR / "xai_05_top_discriminative_terms.png", 23, "Top 12 positive discriminative log-odds weights per severity class learned by Tuned Logistic Regression.", styles, max_h=4.15 * inch)

    # =======================================================================
    # 13. END-TO-END APPLICATION DESCRIPTION
    # =======================================================================
    section_heading(story, 13, "End-to-End Application Description", styles)
    story.append(Paragraph(
        "To bridge research models and operational cybersecurity workflows, we built and locally verified <b>VulnGuard NLP</b> "
        "(<b>app.py</b>), an interactive multi-view <b>Streamlit</b> web application powered by cached inference pipelines across "
        "seven selectable architectures (Hybrid Multi-Family Ensemble, Tuned Logistic Regression, Tuned LightGBM, Calibrated SVM, "
        "Tuned TextCNN, BiLSTM-Attention, and Fine-Tuned BERT). The platform exposes four dedicated operational views (Figures 24–25):",
        styles["body"],
    ))
    for b in [
        "<b>View 1 — Live CVE Severity Analyzer &amp; Real-Time XAI:</b> Accepts any pasted security advisory (plus four one-click 2025 CVE presets), returns a color-coded CVSS severity banner with confidence and ~51 ms CPU latency, plots calibrated 4-class probabilities, renders detected domain risk pills (Remote Vector, Unauthenticated, RCE, SQLi), overlays inline word-level attribution (or live BiLSTM/BERT attention), and offers an on-demand live LIME perturbation chart.",
        "<b>View 2 — Batch CSV Vulnerability Triage:</b> Enables SOC teams to upload arbitrary CSV files (or test 25 built-in held-out CVEs), runs bulk classification in under 1 second, displays severity KPI counters and an interactive Plotly donut chart, sorts alerts CRITICAL-first, and exports a prioritized CSV triage report.",
        "<b>View 3 — Model Benchmarks &amp; Tuning Lab:</b> Provides interactive Plotly comparisons of all 10 models + Meta-Ensemble alongside tuning gains, confusion matrices, ROC curves, and latency trade-offs.",
        "<b>View 4 — EDA &amp; Global XAI Explorer:</b> Lets stakeholders interactively inspect dataset analytics, word clouds, co-occurrence graphs, SHAP summaries, attention heatmaps, and boundary error cases.",
    ]:
        story.append(Paragraph(f"•  {b}", styles["bullet"]))

    add_figure(story, SCREENSHOTS_DIR / "app_tab1_analyzer.png", 24, "Live VulnGuard NLP Streamlit interface (View 1: Real-Time CVE Analyzer predicting CRITICAL at 82.3% confidence in 51.2 ms with detected risk pills & inline word-level XAI).", styles, max_h=4.2 * inch)
    add_figure(story, SCREENSHOTS_DIR / "app_tab2_batch.png", 25, "Live VulnGuard NLP Streamlit interface (View 2: Bulk SOC CSV Vulnerability Triage processing 25 held-out 2025 CVEs in 786 ms with prioritized CSV export).", styles, max_h=4.1 * inch)

    # =======================================================================
    # 14. DISCUSSION
    # =======================================================================
    section_heading(story, 14, "Discussion", styles)
    story.append(Paragraph(
        "<b>1. Why Domain-Engineered Classical &amp; CNN Models Outperformed General-Domain BERT Under CPU Constraints:</b> A central "
        "empirical takeaway of this study is that on 8,204 domain-specific vulnerability descriptions, <b>Tuned Random Forest "
        "(0.6691 Macro-F1, 0.9001 AUC, 0.10 ms/CVE)</b>, <b>Tuned Logistic Regression (0.6630 Macro-F1, 0.8965 AUC, 0.005 ms/CVE)</b>, "
        "and <b>Tuned TextCNN (0.6446 Macro-F1, 0.8897 AUC, 0.42 ms/CVE)</b> outperformed a general-domain MiniLM-L6 BERT model "
        "(0.6083 Macro-F1, 0.8680 AUC, 15.29 ms/CVE). Two factors explain this result: (i) CVSS v3 severity hinges sharply on exact "
        "technical n-grams and attack-vector keywords that sublinear 1–3g TF-IDF and our 20 CVSS domain features encode directly "
        "without subword fragmentation; and (ii) MiniLM-L6 was pretrained on general web text rather than cybersecurity corpora, "
        "limiting transfer within a 3-epoch CPU fine-tuning budget. Notably, Fine-Tuned BERT still achieved the highest minority "
        "<b>LOW recall (60.0%)</b>, and fusing BERT with classical/CNN models produced our highest overall <b>ROC-AUC (0.9029)</b>.",
        styles["body"],
    ))
    story.append(Paragraph(
        "<b>2. CNA Template Shortcut Bias &amp; Ethical Security Auditing:</b> Our XAI audit revealed that certain CVE Numbering "
        "Authorities (e.g., VulDB) embed qualitative severity hints such as <i>'classified as problematic'</i> or <i>'classified as "
        "critical'</i> inside raw NVD text. While legitimate parts of real NVD disclosures, over-reliance on CNA boilerplate can "
        "degrade cross-CNA generalization when scoring zero-day bug reports authored without templates. Combining LIME, TreeSHAP, "
        "and neural attention proved essential for diagnosing this nuance.",
        styles["body"],
    ))
    story.append(Paragraph(
        "<b>3. Practical Limitations:</b> First, text-only advisories occasionally omit deployment context (e.g., whether a service "
        "is internet-facing or requires default credentials), creating irreducible boundary ambiguity around CVSS 4.0, 7.0, and 9.0. "
        "Second, hardware constraints (CPU-only, 8 GB RAM) bounded our corpus to the complete 2025 cohort (11,720 unique CVEs) and "
        "compact 6-layer BERT rather than multi-year GPU training of 110M–340M domain-pretrained security LLMs.",
        styles["body"],
    ))

    # =======================================================================
    # 15. CONCLUSION AND FUTURE WORK
    # =======================================================================
    section_heading(story, 15, "Conclusion and Future Work", styles)
    story.append(Paragraph(
        "This project delivered <b>VulnGuard NLP</b>, a complete, reproducible, and explainable end-to-end NLP solution for "
        "automated CVE vulnerability severity triage. By rigorously auditing the 2025 NIST NVD corpus, handling severe 12.25x class "
        "imbalance, engineering five complementary text and domain feature representations, training and tuning 10 models across "
        "7 algorithm families, auditing decisions with four XAI frameworks, and deploying a live Streamlit application, we "
        "demonstrated that transparent machine learning can triage software vulnerabilities with <b>>0.90 Macro ROC-AUC</b>, "
        "<b>73.21% exact 4-class accuracy</b>, and <b>84.93% adjacent-tier error containment</b> at millisecond CPU latencies.",
        styles["body"],
    ))
    story.append(Paragraph("Future Research &amp; Engineering Directions:", styles["h2"]))
    for b in [
        "<b>Domain-Pretrained Security Transformers:</b> Fine-tune cybersecurity-specific encoders (<i>SecBERT</i>, <i>CySecBERT</i>, or <i>SecureBERT</i>) with GPU acceleration across all 204,651 multi-year CVSS v3 records.",
        "<b>Multi-Output CVSS v4.0 Vector Prediction:</b> Extend from 4-class qualitative severity to joint multi-task prediction of individual CVSS v4.0 base metrics (Attack Vector, Attack Complexity, Privileges Required, Confidentiality/Integrity/Availability Impact) for deterministic score synthesis.",
        "<b>CNA-Debiased Adversarial Training:</b> Strip or mask explicit qualitative severity adjectives during training to guarantee strict generalization to raw zero-day vendor advisories and GitHub Security Advisories (GHSAs).",
        "<b>Live NVD REST API v2.0 Integration:</b> Connect the Streamlit SOC workbench directly to NIST's live NVD API stream and CISA KEV catalog for automated real-time vulnerability alerting.",
    ]:
        story.append(Paragraph(f"•  {b}", styles["bullet"]))

    # =======================================================================
    # 16. REFERENCES
    # =======================================================================
    section_heading(story, 16, "References", styles)
    refs = [
        "[1] National Institute of Standards and Technology (NIST), \"National Vulnerability Database (NVD),\" U.S. Department of Commerce, 2025. [Online]. Available: https://nvd.nist.gov/",
        "[2] FIRST.org, \"Common Vulnerability Scoring System v3.1: Specification Document,\" Forum of Incident Response and Security Teams, 2019. [Online]. Available: https://www.first.org/cvss/v3.1/specification-document",
        "[3] M. Bozorgi, L. K. Saul, S. Savage, and G. M. Voelker, \"Beyond heuristics: Learning to classify vulnerabilities and predict exploits,\" in Proc. 16th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD), 2010, pp. 105–114.",
        "[4] G. Spanos, L. Angelis, and D. Toloudis, \"Assessment of vulnerability severity using text mining,\" in Proc. 21st Pan-Hellenic Conf. Informatics (PCI), 2017, pp. 1–6.",
        "[5] S. E. Sahin and A. Tosun, \"A conceptual replication on predicting the severity of software vulnerabilities,\" in Proc. Evaluation and Assessment on Software Engineering (EASE), 2019, pp. 244–250.",
        "[6] Z. Han, X. Li, Z. Xing, H. Liu, and Z. Feng, \"Learning to predict severity of software vulnerability using only vulnerability description,\" in Proc. IEEE Int. Conf. Software Maintenance and Evolution (ICSME), 2017, pp. 125–136.",
        "[7] T. Mikolov, I. Sutskever, K. Chen, G. S. Corrado, and J. Dean, \"Distributed representations of words and phrases and their compositionality,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 26, 2013, pp. 3111–3119.",
        "[8] Y. Kim, \"Convolutional neural networks for sentence classification,\" in Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP), 2014, pp. 1746–1751.",
        "[9] D. Bahdanau, K. Cho, and Y. Bengio, \"Neural machine translation by jointly learning to align and translate,\" in Proc. Int. Conf. Learning Representations (ICLR), 2015.",
        "[10] Z. Yang, D. Yang, C. Dyer, X. He, A. Smola, and E. Hovy, \"Hierarchical attention networks for document classification,\" in Proc. NAACL-HLT, 2016, pp. 1480–1489.",
        "[11] G. Ke et al., \"LightGBM: A highly efficient gradient boosting decision tree,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017, pp. 3146–3154.",
        "[12] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, \"BERT: Pre-training of deep bidirectional transformers for language understanding,\" in Proc. NAACL-HLT, 2019, pp. 4171–4186.",
        "[13] W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, \"MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 33, 2020, pp. 5776–5788.",
        "[14] P. Kuehn, M. Bayer, M. Wendelborn, and C. Reuter, \"OVANA: An approach to analyze and improve the information quality of vulnerability databases,\" in Proc. 16th Int. Conf. Availability, Reliability and Security (ARES), 2021, pp. 1–11.",
        "[15] M. R. Shahid and H. Debar, \"CVSS-BERT: Explainable natural language processing to determine the severity of a computer security vulnerability from its description,\" in Proc. 20th IEEE ICMLA, 2021, pp. 1600–1607.",
        "[16] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, \"SMOTE: Synthetic minority over-sampling technique,\" Journal of Artificial Intelligence Research (JAIR), vol. 16, pp. 321–357, 2002.",
        "[17] M. T. Ribeiro, S. Singh, and C. Guestrin, \"'Why should I trust you?': Explaining the predictions of any classifier,\" in Proc. 22nd ACM SIGKDD, 2016, pp. 1135–1144.",
        "[18] S. M. Lundberg and S.-I. Lee, \"A unified approach to interpreting model predictions,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 30, 2017, pp. 4765–4774.",
        "[19] S. M. Lundberg et al., \"From local explanations to global understanding with explainable AI for trees,\" Nature Machine Intelligence, vol. 2, no. 1, pp. 56–67, 2020.",
        "[20] S. Vinokur, \"CVE and CWE Dataset (1999–2025),\" Hugging Face Datasets, 2025. [Online]. Available: https://huggingface.co/datasets/stasvinokur/cve-and-cwe-dataset-1999-2025",
    ]
    for r in refs:
        story.append(Paragraph(r, styles["ref"]))

    # =======================================================================
    # 17. APPENDIX
    # =======================================================================
    story.append(PageBreak())
    section_heading(story, 17, "Appendix", styles)

    story.append(Paragraph("A.1 Project Repository Layout &amp; Reproducibility Commands", styles["h2"]))
    story.append(Paragraph(
        "All source scripts, notebooks, experiment logs, high-resolution figures, presentation slides, and this PDF report are "
        f"version-controlled with collaborative commit history at <b>{REPO_URL}</b>. Execution environment: Windows 11, Intel Core "
        "i5-1135G7 (4C/8T), 8 GB RAM, Python 3.14.6, PyTorch 2.15.0+cpu, Transformers 5.27.0, Scikit-Learn 1.9.1, LightGBM 4.7.0, "
        "SHAP 0.54.1, LIME 0.2.0.1, Optuna 5.1.0, Streamlit 1.68.0.",
        styles["body"],
    ))
    story.append(Paragraph(
        "python -m venv .venv &amp;&amp; .venv\\Scripts\\pip install -r requirements.txt<br/>"
        "python -m src.01_download_data --min-year 2025 --max-year 2025<br/>"
        "python -m src.02_eda<br/>"
        "python -m src.03_preprocess_features<br/>"
        "python -m src.04_train_classical_ml<br/>"
        "python -m src.05_train_deep_learning &amp;&amp; python -m src.06_train_transformer<br/>"
        "python -m src.07_hyperparameter_tuning &amp;&amp; python -m src.08_evaluate_all<br/>"
        "python -m src.09_xai_analysis<br/>"
        "streamlit run app.py",
        styles["code"],
    ))

    story.append(Paragraph("A.2 Optimal Tuned Hyperparameters Summary", styles["h2"]))
    hp_rows = [
        [t["model_name"], t["method"], ", ".join(f"{k}={v}" for k, v in list(t["best_params"].items())[:6])]
        for t in tune["tuned_models"]
    ]
    add_table(
        story, 13, "Selected Optimal Hyperparameters Across Four Tuned Models",
        ["Model", "Tuning Method", "Key Best Hyperparameters"],
        hp_rows,
        [1.25 * inch, 1.50 * inch, 4.00 * inch],
        styles,
    )

    story.append(PageBreak())
    story.append(Paragraph("A.3 Additional Live Streamlit UI Views (Benchmarks &amp; Global XAI Explorer)", styles["h2"]))
    add_figure(story, SCREENSHOTS_DIR / "app_tab3_benchmarks.png", 26, "VulnGuard NLP Streamlit View 3: Interactive 10-model Plotly leaderboard and diagnostic chart viewer.", styles, max_h=3.6 * inch)
    add_figure(story, SCREENSHOTS_DIR / "app_tab4_xai.png", 27, "VulnGuard NLP Streamlit View 4: Integrated Global XAI Explorer displaying TreeSHAP, LinearSHAP, Neural Attention, and LIME.", styles, max_h=3.6 * inch)

    doc.build(story, onFirstPage=on_page_decorator, onLaterPages=on_page_decorator)
    print(f"[Phase 9B] Generated 17-Section Academic PDF Report -> {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_report()
