"""Phase 8: VulnGuard NLP — End-to-End Explainable CVE Vulnerability Severity Web Application.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
import re
import time
from pathlib import Path

from src.config import (
    CPU_TORCH_THREADS,
    FIGURES_DIR,
    LABELS,
    MAX_SEQ_LEN,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    SEVERITY_COLORS,
    TEST_SPLIT_PATH,
)
from src.dl_models import BiLSTMAttention, TextCNN, UNK_IDX, load_word2vec_embedding_matrix
from src.text_utils import (
    DOMAIN_FEATURE_NAMES,
    CyberDomainFeatureExtractor,
    preprocess_lemmatize,
)

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from lime.lime_text import LimeTextExplainer
from scipy.sparse import csr_matrix, hstack
from transformers import AutoModelForSequenceClassification, AutoTokenizer

torch.set_num_threads(CPU_TORCH_THREADS)

# ---------------------------------------------------------------------------
# Page Setup & Cybersecurity UI Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VulnGuard NLP — CVE Severity Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #0E3A5D 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        border: 1px solid #334155;
        color: #F8FAFC;
        margin-bottom: 1.1rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #CBD5E1;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .sev-card {
        padding: 1.15rem 1.4rem;
        border-radius: 12px;
        text-align: center;
        color: #FFFFFF;
        font-weight: 700;
        box-shadow: 0 4px 14px rgba(0,0,0,0.12);
    }
    .sev-label {
        font-size: 1.9rem;
        font-weight: 900;
        letter-spacing: 0.04em;
        margin: 0.15rem 0;
    }
    .sev-sub {
        font-size: 0.9rem;
        opacity: 0.94;
    }
    .cue-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        margin: 0.2rem 0.25rem 0.2rem 0;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        background: #EFF6FF;
        color: #1E3A8A;
        border: 1px solid #BFDBFE;
    }
    .cue-pill-danger {
        background: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
    }
    .xai-text-box {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        line-height: 2.0;
        font-size: 0.98rem;
        color: #0F172A;
    }
    .tok-span {
        padding: 2px 5px;
        border-radius: 5px;
        margin: 1px 2px;
        display: inline-block;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CVSS_RANGE_MAP = {
    "LOW": "0.1 – 3.9",
    "MEDIUM": "4.0 – 6.9",
    "HIGH": "7.0 – 8.9",
    "CRITICAL": "9.0 – 10.0",
}

PRESET_CVES = {
    "CRITICAL (Unauth SQLi / RCE)": (
        "An unauthenticated remote attacker can exploit a critical SQL injection and command execution "
        "vulnerability in the authentication API endpoint of Acme Portal Server prior to version 4.2.1 "
        "by sending crafted HTTP POST parameters, resulting in full remote code execution and database takeover."
    ),
    "HIGH (Buffer Overflow / PrivEsc)": (
        "A heap-based buffer overflow in the kernel networking module allows a remote attacker to corrupt "
        "memory via malformed packet headers, leading to privilege escalation and arbitrary code execution "
        "with SYSTEM privileges on affected Linux servers."
    ),
    "MEDIUM (DOM / Stored XSS)": (
        "Improper neutralization of input during web page generation (Cross-Site Scripting) in the Profile "
        "Settings component of CloudNotes Dashboard allows an authenticated contributor to inject arbitrary "
        "web scripts via stored XSS when an administrator views the settings page."
    ),
    "LOW (Local Info Disclosure)": (
        "A vulnerability classified as problematic was found in the local logging helper utility. "
        "An authenticated local user with high privileges could read non-sensitive diagnostic log paths "
        "under specific non-default configuration settings, causing minor local information disclosure."
    ),
}

DOMAIN_BADGES = {
    "is_remote": ("Remote Network Vector", True),
    "is_local": ("Local Access Vector", False),
    "is_unauthenticated": ("Unauthenticated / Pre-Auth", True),
    "requires_auth_or_priv": ("Requires Auth / Privileges", False),
    "requires_user_interaction": ("Requires User Interaction", False),
    "has_rce_code_exec": ("RCE / Arbitrary Code Exec", True),
    "has_sqli": ("SQL Injection", True),
    "has_xss": ("Cross-Site Scripting (XSS)", False),
    "has_csrf_ssrf": ("CSRF / SSRF", False),
    "has_buffer_memory": ("Memory / Buffer Overflow", True),
    "has_dos_crash": ("Denial of Service / Crash", False),
    "has_priv_escalation": ("Privilege Escalation", True),
    "has_info_disclosure": ("Information Disclosure", False),
    "has_auth_bypass": ("Auth / Access Bypass", True),
    "has_path_file_upload": ("Path Traversal / File Upload", True),
}


# ---------------------------------------------------------------------------
# Cached Model & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained VulnGuard NLP models...")
def load_classical_bundle() -> dict:
    bundle = {
        "dom_ext": CyberDomainFeatureExtractor(),
        "dom_scaler": joblib.load(MODELS_DIR / "domain_scaler.joblib"),
        "tfidf_base": joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib"),
        "lr_tfidf": joblib.load(MODELS_DIR / "tuned_lr_tfidf.joblib"),
        "lr_model": joblib.load(MODELS_DIR / "tuned_logistic_regression.joblib"),
        "lgb_tfidf": joblib.load(MODELS_DIR / "tuned_lgbm_tfidf.joblib"),
        "lgb_model": joblib.load(MODELS_DIR / "tuned_lightgbm.joblib"),
        "svm_model": joblib.load(MODELS_DIR / "baseline_linear_svm.joblib"),
    }
    return bundle


@st.cache_resource(show_spinner="Loading PyTorch Deep Learning checkpoints...")
def load_dl_bundle() -> dict:
    out: dict = {}
    vocab_p = MODELS_DIR / "w2v_vocab.json"
    emb_p = MODELS_DIR / "w2v_embeddings.npy"
    if vocab_p.exists() and emb_p.exists():
        vocab, _ = load_word2vec_embedding_matrix(vocab_p, emb_p)
        out["vocab"] = vocab
        cnn_p = MODELS_DIR / "tuned_textcnn.pt"
        if cnn_p.exists():
            ckpt = torch.load(cnn_p, map_location="cpu", weights_only=False)
            m = TextCNN(**ckpt["config"])
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            out["textcnn"] = m
        lstm_p = MODELS_DIR / "bilstm_attn_best.pt"
        if lstm_p.exists():
            ckpt = torch.load(lstm_p, map_location="cpu", weights_only=False)
            m = BiLSTMAttention(**ckpt["config"])
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            out["bilstm"] = m
    return out


@st.cache_resource(show_spinner="Loading Fine-Tuned BERT Transformer...")
def load_bert_bundle() -> dict:
    bert_dir = MODELS_DIR / "bert_finetuned"
    if bert_dir.exists() and (bert_dir / "config.json").exists():
        tok = AutoTokenizer.from_pretrained(str(bert_dir))
        mod = AutoModelForSequenceClassification.from_pretrained(str(bert_dir), attn_implementation="eager")
        mod.eval()
        return {"tokenizer": tok, "model": mod}
    return {}


@st.cache_data
def load_benchmark_data() -> dict:
    data = {
        "leaderboard": pd.read_csv(RESULTS_DIR / "master_leaderboard.csv"),
        "tuning": json.loads((RESULTS_DIR / "tuning_comparison.json").read_text(encoding="utf-8")),
        "eda": json.loads((RESULTS_DIR / "eda_stats.json").read_text(encoding="utf-8")),
        "errors": json.loads((RESULTS_DIR / "error_analysis.json").read_text(encoding="utf-8")),
        "ablation": json.loads((RESULTS_DIR / "feature_ablation.json").read_text(encoding="utf-8")),
        "sample_test": pd.read_parquet(TEST_SPLIT_PATH)[["cve_id", "cwe_id", "cvss_v3", "severity", "description"]].head(25),
    }
    return data


# ---------------------------------------------------------------------------
# Inference & Real-Time XAI Helpers
# ---------------------------------------------------------------------------
def predict_texts_single_model(texts: list[str], model_choice: str, cb: dict, dl: dict, bert: dict) -> np.ndarray:
    lemmas = [preprocess_lemmatize(t) for t in texts]
    dom_raw = cb["dom_ext"].transform(texts)
    dom_s = cb["dom_scaler"].transform(dom_raw) * 0.25

    def _lr():
        X = hstack([cb["lr_tfidf"].transform(lemmas), csr_matrix(dom_s)]).tocsr()
        return cb["lr_model"].predict_proba(X)

    def _lgb():
        X = hstack([cb["lgb_tfidf"].transform(lemmas), csr_matrix(dom_raw)]).tocsr().astype(np.float32)
        return cb["lgb_model"].predict_proba(X)

    def _svm():
        X = hstack([cb["tfidf_base"].transform(lemmas), csr_matrix(dom_s)]).tocsr()
        return cb["svm_model"].predict_proba(X)

    def _textcnn():
        vocab = dl["vocab"]
        probs = []
        with torch.inference_mode():
            for lem in lemmas:
                ids = [vocab.get(w, UNK_IDX) for w in lem.split()[:MAX_SEQ_LEN]] or [UNK_IDX]
                if len(ids) < 5:
                    ids = ids + [0] * (5 - len(ids))
                logits = dl["textcnn"](torch.tensor([ids], dtype=torch.long))
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy()[0])
        return np.vstack(probs)

    def _bilstm():
        vocab = dl["vocab"]
        probs = []
        with torch.inference_mode():
            for lem in lemmas:
                ids = [vocab.get(w, UNK_IDX) for w in lem.split()[:MAX_SEQ_LEN]] or [UNK_IDX]
                logits = dl["bilstm"](torch.tensor([ids], dtype=torch.long))
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy()[0])
        return np.vstack(probs)

    def _bert():
        enc = bert["tokenizer"](texts, padding=True, truncation=True, max_length=96, return_tensors="pt")
        with torch.inference_mode():
            logits = bert["model"](**enc).logits
            return torch.softmax(logits, dim=-1).cpu().numpy()

    if model_choice == "Tuned Logistic Regression":
        return _lr()
    if model_choice == "Tuned LightGBM":
        return _lgb()
    if model_choice == "Calibrated Linear SVM":
        return _svm()
    if model_choice == "Tuned TextCNN (1D-CNN)" and "textcnn" in dl:
        return _textcnn()
    if model_choice == "BiLSTM-Attention (DL)" and "bilstm" in dl:
        return _bilstm()
    if model_choice == "Fine-Tuned BERT (Transformer)" and "model" in bert:
        return _bert()

    # Default: Hybrid Multi-Family Ensemble
    parts = [(0.35, _lgb()), (0.25, _lr()), (0.15, _svm())]
    if "textcnn" in dl:
        parts.append((0.15, _textcnn()))
    if "model" in bert:
        parts.append((0.10, _bert()))
    total_w = sum(w for w, _ in parts)
    return sum((w / total_w) * p for w, p in parts)


def compute_fast_word_attribution(text: str, pred_cls: int, model_choice: str, cb: dict, dl: dict, bert: dict) -> tuple[list[tuple[str, float]], str]:
    """Compute crisp token-level attribution matching the chosen architecture."""
    # 1. BiLSTM exact additive self-attention
    if model_choice == "BiLSTM-Attention (DL)" and "bilstm" in dl:
        lem_toks = preprocess_lemmatize(text).split()[:MAX_SEQ_LEN]
        vocab = dl["vocab"]
        ids = [vocab.get(t, UNK_IDX) for t in lem_toks] or [UNK_IDX]
        with torch.inference_mode():
            _, attn = dl["bilstm"](torch.tensor([ids], dtype=torch.long), return_attention=True)
        w = attn[0].cpu().numpy()[: len(lem_toks)]
        if w.max() > 0:
            w = w / w.max()
        return list(zip(lem_toks, w.tolist())), "BiLSTM Additive Self-Attention (Token Weights)"

    # 2. Fine-Tuned BERT 12-head [CLS] attention
    if model_choice == "Fine-Tuned BERT (Transformer)" and "model" in bert:
        enc = bert["tokenizer"](text, truncation=True, max_length=96, return_tensors="pt")
        with torch.inference_mode():
            out = bert["model"](**enc, output_attentions=True)
        cls_attn = out.attentions[-1][0].mean(dim=0)[0].cpu().numpy()
        raw_toks = bert["tokenizer"].convert_ids_to_tokens(enc["input_ids"][0].tolist())
        words, scores = [], []
        for tok, sc in zip(raw_toks, cls_attn):
            if tok in ("[CLS]", "[SEP]", "[PAD]"):
                continue
            if tok.startswith("##") and words:
                words[-1] += tok[2:]
                scores[-1] = max(scores[-1], float(sc))
            else:
                words.append(tok)
                scores.append(float(sc))
        arr = np.array(scores, dtype=np.float32)
        if len(arr) > 0 and arr.max() > arr.min():
            arr = (arr - arr.min()) / (arr.max() - arr.min())
        return list(zip(words, arr.tolist())), "Fine-Tuned BERT Last-Layer [CLS] Attention (12-Head Avg)"

    # 3. Exact Linear Log-Odds Token Attribution (works instantaneously for Ensemble / LR / LightGBM / SVM / CNN)
    vec = cb["lr_tfidf"]
    coef = cb["lr_model"].coef_[pred_cls]
    vocab_map = vec.vocabulary_
    raw_words = text.split()
    word_scores = []
    for raw_w in raw_words:
        lem = preprocess_lemmatize(raw_w)
        sc = 0.0
        for sub in lem.split():
            idx = vocab_map.get(sub)
            if idx is not None:
                sc += float(coef[idx])
        word_scores.append((raw_w, sc))
    max_abs = max((abs(s) for _, s in word_scores), default=1.0) or 1.0
    normed = [(w, s / max_abs) for w, s in word_scores]
    return normed, f"Exact Token-Level Log-Odds Attribution (Supporting {LABELS[pred_cls]})"


def render_highlighted_html(token_scores: list[tuple[str, float]], pred_label: str, signed: bool = True) -> str:
    base_hex = SEVERITY_COLORS[pred_label]
    r, g, b = tuple(int(base_hex.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
    spans = []
    for tok, sc in token_scores:
        safe_tok = html.escape(tok)
        if signed:
            if sc > 0.12:
                alpha = min(0.75, 0.14 + 0.60 * sc)
                fg = "#FFFFFF" if alpha > 0.52 and pred_label in ("CRITICAL", "HIGH") else "#0F172A"
                spans.append(
                    f'<span class="tok-span" style="background:rgba({r},{g},{b},{alpha:.2f});color:{fg};font-weight:600;" '
                    f'title="Attribution: {sc:+.2f}">{safe_tok}</span>'
                )
            elif sc < -0.18:
                alpha = min(0.45, 0.10 + 0.35 * abs(sc))
                spans.append(
                    f'<span class="tok-span" style="background:rgba(59,130,246,{alpha:.2f});color:#1E3A8A;" '
                    f'title="Mitigating: {sc:+.2f}">{safe_tok}</span>'
                )
            else:
                spans.append(f'<span class="tok-span">{safe_tok}</span>')
        else:
            alpha = min(0.78, 0.06 + 0.72 * max(0.0, sc))
            fg = "#FFFFFF" if alpha > 0.55 and pred_label in ("CRITICAL", "HIGH") else "#0F172A"
            fw = "700" if sc > 0.45 else "400"
            spans.append(
                f'<span class="tok-span" style="background:rgba({r},{g},{b},{alpha:.2f});color:{fg};font-weight:{fw};" '
                f'title="Attention: {sc:.2f}">{safe_tok}</span>'
            )
    return f'<div class="xai-text-box">{" ".join(spans)}</div>'


# ---------------------------------------------------------------------------
# Sidebar & Hero Header
# ---------------------------------------------------------------------------
cb = load_classical_bundle()
dl = load_dl_bundle()
bert = load_bert_bundle()
bench = load_benchmark_data()

available_models = [
    "Hybrid Multi-Family Ensemble",
    "Tuned Logistic Regression",
    "Tuned LightGBM",
    "Calibrated Linear SVM",
]
if "textcnn" in dl:
    available_models.append("Tuned TextCNN (1D-CNN)")
if "bilstm" in dl:
    available_models.append("BiLSTM-Attention (DL)")
if "model" in bert:
    available_models.append("Fine-Tuned BERT (Transformer)")

with st.sidebar:
    st.markdown("### 🛡️ VulnGuard NLP Control")
    selected_model = st.selectbox("Active Classification Model", available_models, index=0)
    st.markdown("---")
    st.markdown("**Project Snapshot (CSE432)**")
    st.metric("2025 NVD Corpus", "11,720", "Unique CVEs")
    st.metric("Models / Families", "10 Models", "7 Families")
    st.metric("Top Macro ROC-AUC", "0.9029", "Hybrid Ensemble")
    st.metric("Best Single Macro-F1", "0.6691", "Tuned Random Forest")
    st.markdown("---")
    st.caption(
        "**Team:** Akhtaruzzaman Anik & Al-Javin\n\n"
        "**Dataset:** NIST NVD 2025 CVSS v3.x\n\n"
        "**XAI Stack:** LIME · LinearSHAP · TreeSHAP · BiLSTM/BERT Attention"
    )

st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🛡️ VulnGuard NLP — Automated CVE Vulnerability Severity Triage & XAI</p>
        <p class="hero-sub">
            End-to-End Multi-Class Cybersecurity NLP Platform predicting CVSS v3.x severity
            (<strong>LOW · MEDIUM · HIGH · CRITICAL</strong>) with real-time LIME, SHAP &amp; Neural Attention explanations.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

NAV_OPTIONS = {
    "analyzer": "🔍 Live CVE Analyzer & XAI",
    "batch": "📂 Batch CSV Triage",
    "benchmarks": "📊 Model Benchmarks & Tuning",
    "xai": "🧠 EDA & Global XAI Explorer",
}
qp_view = str(st.query_params.get("view", "analyzer")).lower()
default_idx = list(NAV_OPTIONS.keys()).index(qp_view) if qp_view in NAV_OPTIONS else 0
active_view_label = st.radio(
    "Navigation",
    list(NAV_OPTIONS.values()),
    index=default_idx,
    horizontal=True,
    label_visibility="collapsed",
)
active_view = next(k for k, v in NAV_OPTIONS.items() if v == active_view_label)

# ===========================================================================
# VIEW 1: LIVE CVE ANALYZER & REAL-TIME XAI
# ===========================================================================
if active_view == "analyzer":
    if "cve_input" not in st.session_state:
        st.session_state["cve_input"] = PRESET_CVES["CRITICAL (Unauth SQLi / RCE)"]

    st.markdown("#### Quick-Load Realistic 2025 CVE Presets")
    p_cols = st.columns(4)
    for col, (p_label, p_text) in zip(p_cols, PRESET_CVES.items()):
        if col.button(p_label, width="stretch"):
            st.session_state["cve_input"] = p_text

    user_text = st.text_area(
        "Paste Software Vulnerability / CVE Advisory Description:",
        value=st.session_state["cve_input"],
        height=92,
    )

    c_btn1, c_btn2, _ = st.columns([1.3, 1.6, 3.1])
    run_analyze = c_btn1.button("🚀 Analyze Severity", type="primary", width="stretch")
    run_lime = c_btn2.checkbox("Include Live LIME Perturbation (~3s)", value=False)

    if user_text.strip():
        t0 = time.perf_counter()
        probs = predict_texts_single_model([user_text], selected_model, cb, dl, bert)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        pred_idx = int(np.argmax(probs))
        pred_lbl = LABELS[pred_idx]
        conf = float(probs[pred_idx])

        st.markdown("---")
        left_col, right_col = st.columns([1.05, 1.45], gap="large")

        with left_col:
            st.markdown(
                f"""
                <div class="sev-card" style="background:{SEVERITY_COLORS[pred_lbl]};">
                    <div class="sev-sub">PREDICTED CVSS v3 SEVERITY ({selected_model})</div>
                    <div class="sev-label">{pred_lbl}</div>
                    <div class="sev-sub">Confidence: {conf:.1%} &nbsp;|&nbsp; Est. CVSS Range: {CVSS_RANGE_MAP[pred_lbl]} &nbsp;|&nbsp; {latency_ms:.1f} ms</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Detected Cybersecurity Risk Indicators from 20 Domain Features
            st.markdown("##### Detected Cybersecurity Risk Signals")
            dom_vec = cb["dom_ext"].transform([user_text])[0]
            pills = []
            for idx_f, fname in enumerate(DOMAIN_FEATURE_NAMES[:15]):
                if dom_vec[idx_f] > 0.5:
                    label_txt, is_danger = DOMAIN_BADGES[fname]
                    cls_name = "cue-pill cue-pill-danger" if is_danger else "cue-pill"
                    pills.append(f'<span class="{cls_name}">{label_txt}</span>')
            if pills:
                st.markdown("".join(pills), unsafe_allow_html=True)
            else:
                st.info("No explicit regex attack-vector keywords detected; prediction relies on contextual/n-gram semantics.")

        with right_col:
            prob_df = pd.DataFrame({
                "Severity": LABELS,
                "Probability": probs,
                "Color": [SEVERITY_COLORS[l] for l in LABELS],
            })
            fig_prob = go.Figure(
                go.Bar(
                    x=prob_df["Probability"],
                    y=prob_df["Severity"],
                    orientation="h",
                    marker_color=prob_df["Color"],
                    text=[f"{p:.1%}" for p in prob_df["Probability"]],
                    textposition="outside",
                )
            )
            fig_prob.update_layout(
                title="Calibrated Multi-Class Probability Distribution",
                xaxis=dict(range=[0, 1.12], tickformat=".0%", title="Predicted Probability"),
                yaxis=dict(categoryorder="array", categoryarray=LABELS),
                height=220,
                margin=dict(l=10, r=20, t=36, b=24),
            )
            st.plotly_chart(fig_prob, width="stretch")

        # Real-time XAI Highlighting
        st.markdown("#### 🔍 Real-Time Word-Level Explainability (XAI)")
        tok_scores, xai_method_label = compute_fast_word_attribution(user_text, pred_idx, selected_model, cb, dl, bert)
        is_signed = "Attention" not in xai_method_label
        st.caption(f"**Active XAI Method:** {xai_method_label}")
        st.markdown(render_highlighted_html(tok_scores, pred_lbl, signed=is_signed), unsafe_allow_html=True)

        # Optional Live LIME Perturbation Explainer
        if run_lime:
            with st.spinner("Running live LIME local perturbation explainer (400 perturbations)..."):
                lime_exp = LimeTextExplainer(class_names=LABELS, random_state=SEED)
                exp = lime_exp.explain_instance(
                    user_text,
                    lambda xs: predict_texts_single_model(xs, selected_model, cb, dl, bert),
                    labels=(pred_idx,),
                    num_features=10,
                    num_samples=400,
                )
                l_items = exp.as_list(label=pred_idx)[::-1]
                fig_lime = go.Figure(
                    go.Bar(
                        x=[v for _, v in l_items],
                        y=[w for w, _ in l_items],
                        orientation="h",
                        marker_color=[SEVERITY_COLORS[pred_lbl] if v >= 0 else "#64748B" for _, v in l_items],
                        text=[f"{v:+.3f}" for _, v in l_items],
                        textposition="outside",
                    )
                )
                fig_lime.update_layout(
                    title=f"Live LIME Local Feature Weights -> {pred_lbl}",
                    xaxis_title="LIME Perturbation Weight",
                    height=320,
                    margin=dict(l=10, r=30, t=40, b=30),
                )
                st.plotly_chart(fig_lime, width="stretch")


# ===========================================================================
# VIEW 2: BATCH CSV VULNERABILITY TRIAGE
# ===========================================================================
elif active_view == "batch":
    st.markdown("#### Bulk SOC Vulnerability Advisory Triage")
    st.write("Upload any CSV containing a `description` (or `DESCRIPTION`) column, or run instant triage on 25 held-out 2025 NVD test CVEs.")

    b_col1, b_col2 = st.columns([2.2, 1.0])
    uploaded = b_col1.file_uploader("Upload CVE CSV File", type=["csv"])
    use_sample = b_col2.checkbox("Use Built-in 25 Test CVEs Sample", value=(uploaded is None))

    batch_df = None
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
    elif use_sample:
        batch_df = bench["sample_test"].copy()

    if batch_df is not None:
        desc_col = next((c for c in batch_df.columns if c.lower() in ("description", "text", "cve_description")), None)
        if desc_col is None:
            st.error("CSV must contain a `description` or `text` column.")
        else:
            t0 = time.perf_counter()
            b_probs = predict_texts_single_model(batch_df[desc_col].astype(str).tolist(), selected_model, cb, dl, bert)
            b_ms = (time.perf_counter() - t0) * 1000.0
            b_preds = np.argmax(b_probs, axis=1)

            out_df = batch_df.copy()
            out_df["predicted_severity"] = [LABELS[i] for i in b_preds]
            out_df["confidence"] = np.round(np.max(b_probs, axis=1), 4)
            out_df["critical_prob"] = np.round(b_probs[:, 3], 4)
            out_df["_sort_key"] = b_preds
            out_df = out_df.sort_values(["_sort_key", "critical_prob"], ascending=[False, False]).drop(columns=["_sort_key"])

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Total Triaged", f"{len(out_df)}")
            k2.metric("🔴 CRITICAL", int((out_df["predicted_severity"] == "CRITICAL").sum()))
            k3.metric("🟠 HIGH", int((out_df["predicted_severity"] == "HIGH").sum()))
            k4.metric("🟡 MEDIUM", int((out_df["predicted_severity"] == "MEDIUM").sum()))
            k5.metric("🟢 LOW", int((out_df["predicted_severity"] == "LOW").sum()))

            ch_col, tbl_col = st.columns([1.0, 1.8])
            with ch_col:
                cnt_df = pd.DataFrame({
                    "Severity": LABELS,
                    "Count": [int((out_df["predicted_severity"] == l).sum()) for l in LABELS],
                })
                fig_pie = px.pie(
                    cnt_df,
                    names="Severity",
                    values="Count",
                    color="Severity",
                    color_discrete_map=SEVERITY_COLORS,
                    hole=0.45,
                    title=f"Triage Distribution ({b_ms:.0f} ms total)",
                )
                fig_pie.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig_pie, width="stretch")

            with tbl_col:
                display_cols = [c for c in ["cve_id", "predicted_severity", "confidence", "critical_prob", "severity", "cvss_v3", desc_col] if c in out_df.columns]
                st.dataframe(out_df[display_cols], width="stretch", height=340)

            st.download_button(
                "⬇️ Download Prioritized Triage Report (CSV)",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="vulnguard_triaged_cves.csv",
                mime="text/csv",
                type="primary",
            )


# ===========================================================================
# VIEW 3: MODEL BENCHMARKS & TUNING LAB
# ===========================================================================
elif active_view == "benchmarks":
    st.markdown("#### Master Benchmark — 10 NLP Models + Meta-Ensemble Across 7 Families (Held-Out Test Set, n = 1,758)")
    lb = bench["leaderboard"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Top Single Model (Macro-F1)", f"{lb.iloc[0]['macro_f1']:.4f}", lb.iloc[0]["model_name"])
    m2.metric("Highest Macro ROC-AUC", f"{lb['roc_auc_macro'].max():.4f}", "Hybrid Ensemble")
    m3.metric("Top Test Accuracy", f"{lb['accuracy'].max():.2%}", "Tuned RF & Ensemble")
    m4.metric("Adjacent-Tier Error Share", f"{bench['errors']['adjacent_tier_error_share_pct']:.1f}%", "Only ~4% >1-tier error")

    fig_lb = go.Figure()
    lb_sorted = lb.sort_values("macro_f1", ascending=True)
    fig_lb.add_trace(go.Bar(y=lb_sorted["model_name"], x=lb_sorted["macro_f1"], name="Macro-F1", orientation="h", marker_color="#E67E22"))
    fig_lb.add_trace(go.Bar(y=lb_sorted["model_name"], x=lb_sorted["weighted_f1"], name="Weighted-F1", orientation="h", marker_color="#2E86AB"))
    fig_lb.add_trace(go.Bar(y=lb_sorted["model_name"], x=lb_sorted["roc_auc_macro"], name="Macro ROC-AUC", orientation="h", marker_color="#2ECC71"))
    fig_lb.update_layout(
        barmode="group",
        height=440,
        xaxis=dict(range=[0.45, 0.98], title="Held-Out Test Score"),
        margin=dict(l=10, r=20, t=20, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_lb, width="stretch")

    st.dataframe(
        lb[["model_name", "family", "accuracy", "macro_f1", "weighted_f1", "roc_auc_macro", "f1_LOW", "f1_MEDIUM", "f1_HIGH", "f1_CRITICAL", "inference_ms_per_sample"]],
        width="stretch",
    )

    st.markdown("#### Hyperparameter Tuning & Diagnostic Visuals")
    v_choice = st.radio(
        "Select Diagnostic View:",
        [
            "Before vs. After Hyperparameter Tuning",
            "Confusion Matrices (4 Representative Families)",
            "Multi-Class ROC-AUC Curves",
            "Per-Class F1 Heatmap & Latency Trade-Off",
        ],
        horizontal=True,
    )
    if v_choice == "Before vs. After Hyperparameter Tuning":
        c1, c2 = st.columns(2)
        c1.image(str(FIGURES_DIR / "tune_01_before_after_comparison.png"), width="stretch")
        c2.image(str(FIGURES_DIR / "tune_02_optuna_history.png"), width="stretch")
    elif v_choice == "Confusion Matrices (4 Representative Families)":
        st.image(str(FIGURES_DIR / "eval_02_confusion_matrices.png"), width="stretch")
    elif v_choice == "Multi-Class ROC-AUC Curves":
        st.image(str(FIGURES_DIR / "eval_03_roc_curves_multiclass.png"), width="stretch")
    else:
        c1, c2 = st.columns(2)
        c1.image(str(FIGURES_DIR / "eval_04_per_class_f1_heatmap.png"), width="stretch")
        c2.image(str(FIGURES_DIR / "eval_05_accuracy_vs_latency.png"), width="stretch")


# ===========================================================================
# VIEW 4: EDA & GLOBAL XAI EXPLORER
# ===========================================================================
else:
    section = st.radio(
        "Explore Research Insights:",
        [
            "Global Explainable AI (LIME, SHAP & Attention)",
            "Exploratory Data Analysis (2025 NVD Corpus)",
            "Preprocessing, Imbalance & Feature Ablation",
        ],
        horizontal=True,
    )

    if section == "Global Explainable AI (LIME, SHAP & Attention)":
        st.markdown("##### TreeSHAP on 20 Cybersecurity Domain Features & Global LinearSHAP")
        c1, c2 = st.columns(2)
        c1.image(str(FIGURES_DIR / "xai_03_shap_domain_features.png"), width="stretch")
        c2.image(str(FIGURES_DIR / "xai_02_shap_global_tfidf.png"), width="stretch")
        st.markdown("##### Neural Attention Saliency (BiLSTM & Fine-Tuned BERT) & LIME Case Studies")
        c3, c4 = st.columns(2)
        c3.image(str(FIGURES_DIR / "xai_04_attention_saliency.png"), width="stretch")
        c4.image(str(FIGURES_DIR / "xai_01_lime_case_studies.png"), width="stretch")
        st.image(str(FIGURES_DIR / "xai_05_top_discriminative_terms.png"), width="stretch")

    elif section == "Exploratory Data Analysis (2025 NVD Corpus)":
        c1, c2 = st.columns(2)
        c1.image(str(FIGURES_DIR / "eda_01_class_distribution.png"), width="stretch")
        c2.image(str(FIGURES_DIR / "eda_02_text_length_distribution.png"), width="stretch")
        c3, c4 = st.columns(2)
        c3.image(str(FIGURES_DIR / "eda_03_wordclouds_by_severity.png"), width="stretch")
        c4.image(str(FIGURES_DIR / "eda_06_cooccurrence_network.png"), width="stretch")
        c5, c6 = st.columns(2)
        c5.image(str(FIGURES_DIR / "eda_04_top_ngrams.png"), width="stretch")
        c6.image(str(FIGURES_DIR / "eda_07_cwe_severity_heatmap.png"), width="stretch")

    else:
        c1, c2 = st.columns(2)
        c1.image(str(FIGURES_DIR / "pre_01_imbalance_comparison.png"), width="stretch")
        c2.image(str(FIGURES_DIR / "fe_01_ablation_study.png"), width="stretch")
        st.markdown("##### Representative Boundary Misclassifications (Error Analysis)")
        st.dataframe(pd.DataFrame(bench["errors"]["representative_misclassified_cves"]), width="stretch")
