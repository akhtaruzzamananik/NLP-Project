"""VulnGuard NLP — Explainable CVE Vulnerability Severity Triage Platform.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import base64
import html
import json
import time
import urllib.parse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from lime.lime_text import LimeTextExplainer
from scipy.sparse import csr_matrix, hstack

from src.config import (
    COURSE_CODE,
    CPU_TORCH_THREADS,
    DEPARTMENT_NAME,
    DIU_LOGO_PATH,
    FIGURES_DIR,
    HF_DATASET_ID,
    HF_DATASET_URL,
    INSTRUCTOR_DESIGNATION,
    INSTRUCTOR_NAME,
    LABELS,
    MAX_SEQ_LEN,
    MODELS_DIR,
    REPO_URL,
    RESULTS_DIR,
    SEED,
    SEMESTER_LABEL,
    SEVERITY_COLORS,
    TEAM_MEMBERS,
    TEST_SPLIT_PATH,
    UNIVERSITY_NAME,
)
from src.text_utils import (
    DOMAIN_FEATURE_NAMES,
    CyberDomainFeatureExtractor,
    preprocess_lemmatize,
)

# Optional deep-learning / transformer backends (loaded locally when checkpoints + torch exist;
# skipped cleanly on lightweight Streamlit Community Cloud containers)
try:
    import torch
    from src.dl_models import (
        UNK_IDX,
        BiLSTMAttention,
        TextCNN,
        load_word2vec_embedding_matrix,
    )

    torch.set_num_threads(CPU_TORCH_THREADS)
    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    UNK_IDX = 1
    BiLSTMAttention = None  # type: ignore[assignment]
    TextCNN = None  # type: ignore[assignment]
    load_word2vec_embedding_matrix = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    _HAS_TRANSFORMERS = True
except ImportError:
    AutoModelForSequenceClassification = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    _HAS_TRANSFORMERS = False

# ---------------------------------------------------------------------------
# Navigation, Presets & Domain Metadata
# ---------------------------------------------------------------------------
NAV_PAGES: tuple[str, ...] = (
    "Overview",
    "Analyze & Triage",
    "Result & XAI",
    "Benchmarks",
    "Dataset & Team",
)

PAGE_TO_SLUG: dict[str, str] = {
    "Overview": "overview",
    "Analyze & Triage": "analyze",
    "Result & XAI": "result",
    "Benchmarks": "benchmarks",
    "Dataset & Team": "team",
}

SLUG_TO_PAGE: dict[str, str] = {
    "overview": "Overview",
    "home": "Overview",
    "analyze": "Analyze & Triage",
    "triage": "Analyze & Triage",
    "batch": "Analyze & Triage",
    "result": "Result & XAI",
    "analyzer": "Result & XAI",
    "benchmarks": "Benchmarks",
    "performance": "Benchmarks",
    "team": "Dataset & Team",
    "dataset": "Dataset & Team",
    "about": "Dataset & Team",
    "xai": "Dataset & Team",
}

CVSS_RANGE_MAP: dict[str, str] = {
    "LOW": "0.1 – 3.9",
    "MEDIUM": "4.0 – 6.9",
    "HIGH": "7.0 – 8.9",
    "CRITICAL": "9.0 – 10.0",
}

PRESET_CARDS: tuple[dict[str, str], ...] = (
    {
        "key": "critical_sqli_rce",
        "severity": "CRITICAL",
        "title": "CRITICAL: Unauth SQLi/RCE",
        "short_title": "Unauth SQLi / RCE",
        "dot": "#E11D48",
        "cvss": "CVSS 9.0–10.0",
        "summary": "Remote pre-auth SQL injection and command execution in portal API.",
        "text": (
            "An unauthenticated remote attacker can exploit a critical SQL injection and command execution "
            "vulnerability in the authentication API endpoint of Acme Portal Server prior to version 4.2.1 "
            "by sending crafted HTTP POST parameters, resulting in full remote code execution and database takeover."
        ),
    },
    {
        "key": "high_bof_privesc",
        "severity": "HIGH",
        "title": "HIGH: Buffer Overflow/PrivEsc",
        "short_title": "Buffer Overflow / PrivEsc",
        "dot": "#EA580C",
        "cvss": "CVSS 7.0–8.9",
        "summary": "Heap buffer overflow in kernel networking leading to SYSTEM escalation.",
        "text": (
            "A heap-based buffer overflow in the kernel networking module allows a remote attacker to corrupt "
            "memory via malformed packet headers, leading to privilege escalation and arbitrary code execution "
            "with SYSTEM privileges on affected Linux servers."
        ),
    },
    {
        "key": "medium_xss",
        "severity": "MEDIUM",
        "title": "MEDIUM: DOM/Stored XSS",
        "short_title": "DOM / Stored XSS",
        "dot": "#D97706",
        "cvss": "CVSS 4.0–6.9",
        "summary": "Authenticated contributor stored XSS in dashboard profile settings.",
        "text": (
            "Improper neutralization of input during web page generation (Cross-Site Scripting) in the Profile "
            "Settings component of CloudNotes Dashboard allows an authenticated contributor to inject arbitrary "
            "web scripts via stored XSS when an administrator views the settings page."
        ),
    },
    {
        "key": "low_info_disc",
        "severity": "LOW",
        "title": "LOW: Local Info Disclosure",
        "short_title": "Local Info Disclosure",
        "dot": "#059669",
        "cvss": "CVSS 0.1–3.9",
        "summary": "High-privilege local user reads non-sensitive diagnostic log paths.",
        "text": (
            "A vulnerability classified as problematic was found in the local logging helper utility. "
            "An authenticated local user with high privileges could read non-sensitive diagnostic log paths "
            "under specific non-default configuration settings, causing minor local information disclosure."
        ),
    },
)

DOMAIN_BADGES: dict[str, tuple[str, bool]] = {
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

# Crisp Lucide-inspired inline SVG icon paths (zero emojis anywhere)
_SVG_PATHS: dict[str, str] = {
    "overview": '<path d="M3 10.5L12 3l9 7.5"/><path d="M5 9.5V20a1 1 0 0 0 1 1h4v-6h4v6h4a1 1 0 0 0 1-1V9.5"/>',
    "analyze": '<circle cx="11" cy="11" r="7"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/>',
    "result": '<path d="M3 3v18h18"/><rect x="7" y="10" width="3" height="7" rx="1"/><rect x="12" y="6" width="3" height="11" rx="1"/><rect x="17" y="13" width="3" height="4" rx="1"/>',
    "benchmarks": '<path d="M3 17l6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
    "team": '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/>',
    "alert": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "grad": '<path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "menu": '<line x1="4" y1="7" x2="20" y2="7"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="17" x2="20" y2="17"/>',
    "close_drawer": '<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>',
}


def _svg_icon(name: str, color: str = "currentColor", size: int = 16) -> str:
    paths = _SVG_PATHS.get(name, _SVG_PATHS["activity"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">'
        f"{paths}</svg>"
    )


def _svg_data_uri(name: str, color: str) -> str:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        f"{_SVG_PATHS[name]}</svg>"
    )
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg)


def _brand_logo_svg(size: int = 20) -> str:
    """Custom VulnGuard NLP shield + telemetry pulse vector emblem."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        'fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" opacity="0.95"/>'
        '<polyline points="7.5 12.2 10 12.2 11.4 9 13.1 15 14.5 12.2 16.5 12.2"/>'
        "</svg>"
    )


def _render_html(markup: str) -> None:
    """Render HTML safely without CommonMark 4-space code-block artifacts."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def _set_nav_page(page_name: str) -> None:
    st.session_state["nav_page"] = page_name
    slug = PAGE_TO_SLUG.get(page_name, "overview")
    st.session_state["_synced_qp_view"] = slug
    try:
        st.query_params["view"] = slug
    except Exception:
        pass


def _set_analyze_mode(mode_name: str) -> None:
    st.session_state["analyze_mode"] = mode_name
    mode_slug = "batch" if mode_name == "Batch CSV Triage" else "single"
    st.session_state["_synced_qp_mode"] = mode_slug


def _toggle_theme() -> None:
    st.session_state["ui_dark_mode"] = not bool(st.session_state.get("ui_dark_mode", False))


@st.cache_data(show_spinner=False)
def _load_logo_b64(path_str: str) -> str | None:
    p = Path(path_str)
    if not p.is_file():
        return None
    return base64.b64encode(p.read_bytes()).decode("ascii")


# ---------------------------------------------------------------------------
# Theme Tokens & Fluent SaaS CSS (Light Default + Full Dark Mode)
# ---------------------------------------------------------------------------
def _theme_tokens(dark_mode: bool) -> dict[str, str]:
    if dark_mode:
        return {
            "bg": "#080D1C",
            "bg_mesh": (
                "radial-gradient(ellipse 70% 42% at 50% -6%, rgba(99, 102, 241, 0.22), transparent 65%), "
                "radial-gradient(circle at 88% 12%, rgba(20, 184, 166, 0.11), transparent 36%)"
            ),
            "sidebar_bg": "#0C1326",
            "surface": "#111A31",
            "surface_alt": "#172342",
            "surface_glass": "rgba(17, 26, 49, 0.92)",
            "border": "#223156",
            "border_strong": "#334778",
            "text": "#F8FAFC",
            "text_sec": "#CBD5E1",
            "text_muted": "#94A3B8",
            "accent": "#818CF8",
            "accent_strong": "#4F46E5",
            "accent_grad": "linear-gradient(135deg, #4F46E5 0%, #6366F1 60%, #4338CA 100%)",
            "btn_primary_bg": "linear-gradient(135deg, #4F46E5 0%, #6366F1 60%, #4338CA 100%)",
            "btn_primary_fg": "#FFFFFF",
            "btn_primary_border": "#4F46E5",
            "accent_soft": "rgba(99, 102, 241, 0.18)",
            "accent_border": "rgba(129, 140, 248, 0.45)",
            "pill_track_bg": "#0C1326",
            "pill_inactive_bg": "rgba(99, 102, 241, 0.16)",
            "pill_inactive_hover": "rgba(99, 102, 241, 0.28)",
            "pill_inactive_text": "#C7D2FE",
            "pill_active_bg": "linear-gradient(135deg, #4F46E5 0%, #6366F1 100%)",
            "pill_active_text": "#FFFFFF",
            "nav_hover": "rgba(148, 163, 184, 0.12)",
            "nav_icon": "#94A3B8",
            "nav_icon_active": "#818CF8",
            "nav_text": "#CBD5E1",
            "nav_active_text": "#EEF2FF",
            "logo_bg": "linear-gradient(135deg, #4F46E5 0%, #6366F1 60%, #4338CA 100%)",
            "logo_border": "transparent",
            "status_bg": "rgba(16, 185, 129, 0.15)",
            "status_border": "rgba(52, 211, 153, 0.35)",
            "status_text": "#6EE7B7",
            "status_dot": "#34D399",
            "meta_bg": "#172342",
            "meta_text": "#CBD5E1",
            "sev_low_hero": "linear-gradient(135deg, rgba(13, 148, 136, 0.22) 0%, #111A31 68%)",
            "sev_low_border": "rgba(45, 212, 191, 0.42)",
            "sev_low_badge_bg": "rgba(20, 184, 166, 0.22)",
            "sev_low_badge_text": "#99F6E4",
            "sev_med_hero": "linear-gradient(135deg, rgba(217, 119, 6, 0.22) 0%, #111A31 68%)",
            "sev_med_border": "rgba(251, 191, 36, 0.42)",
            "sev_med_badge_bg": "rgba(245, 158, 11, 0.22)",
            "sev_med_badge_text": "#FDE68A",
            "sev_high_hero": "linear-gradient(135deg, rgba(234, 88, 12, 0.24) 0%, #111A31 68%)",
            "sev_high_border": "rgba(251, 146, 60, 0.45)",
            "sev_high_badge_bg": "rgba(234, 88, 12, 0.24)",
            "sev_high_badge_text": "#FED7AA",
            "sev_crit_hero": "linear-gradient(135deg, rgba(225, 29, 72, 0.24) 0%, #111A31 68%)",
            "sev_crit_border": "rgba(251, 113, 133, 0.45)",
            "sev_crit_badge_bg": "rgba(225, 29, 72, 0.24)",
            "sev_crit_badge_text": "#FECDD3",
            "cue_danger_bg": "rgba(225, 29, 72, 0.18)",
            "cue_danger_border": "rgba(251, 113, 133, 0.40)",
            "cue_danger_fg": "#FECDD3",
            "cue_info_bg": "rgba(99, 102, 241, 0.18)",
            "cue_info_border": "rgba(129, 140, 248, 0.40)",
            "cue_info_fg": "#C7D2FE",
            "xai_box_bg": "#0B1224",
            "xai_tok_fg": "#F1F5F9",
            "shadow": "0 1px 2px rgba(2, 6, 23, 0.45), 0 12px 30px -14px rgba(2, 6, 23, 0.72)",
            "input_bg": "#0A1124",
            "flow_num_bg": "rgba(99, 102, 241, 0.18)",
            "flow_num_text": "#A5B4FC",
            "avatar_bg": "rgba(99, 102, 241, 0.18)",
            "avatar_border": "rgba(129, 140, 248, 0.40)",
            "avatar_text": "#C7D2FE",
            "code_bg": "#1B284B",
            "code_text": "#A5B4FC",
            "tile_indigo_bg": "rgba(99, 102, 241, 0.18)",
            "tile_indigo_fg": "#818CF8",
            "tile_teal_bg": "rgba(20, 184, 166, 0.16)",
            "tile_teal_fg": "#2DD4BF",
            "tile_emerald_bg": "rgba(16, 185, 129, 0.16)",
            "tile_emerald_fg": "#34D399",
            "tile_amber_bg": "rgba(245, 158, 11, 0.16)",
            "tile_amber_fg": "#FBBF24",
            "tile_orange_bg": "rgba(234, 88, 12, 0.18)",
            "tile_orange_fg": "#FB923C",
            "tile_rose_bg": "rgba(244, 63, 94, 0.16)",
            "tile_rose_fg": "#FB7185",
            "hero_surface": "linear-gradient(135deg, #0D132B 0%, #1E1B4B 54%, #312E81 100%)",
            "hero_border": "rgba(129, 140, 248, 0.28)",
            "hero_shadow": "0 24px 48px -20px rgba(2, 6, 23, 0.65)",
            "hero_title": "#FFFFFF",
            "hero_sub_accent": "#93C5FD",
            "hero_sub": "rgba(241, 245, 249, 0.90)",
            "hero_eyebrow_bg": "rgba(129, 140, 248, 0.16)",
            "hero_eyebrow_border": "rgba(129, 140, 248, 0.34)",
            "hero_eyebrow_fg": "#C7D2FE",
            "hero_tag_bg": "rgba(15, 23, 42, 0.44)",
            "hero_tag_border": "rgba(255, 255, 255, 0.16)",
            "hero_tag_fg": "#E2E8F0",
            "hero_tag_icon": "#A5B4FC",
            "hero_panel_bg": "rgba(10, 18, 36, 0.56)",
            "hero_panel_border": "rgba(148, 163, 184, 0.20)",
            "hero_panel_divider": "rgba(255, 255, 255, 0.12)",
            "hero_panel_title": "#A5B4FC",
            "hero_panel_model": "#E2E8F0",
            "hero_panel_text": "#FFFFFF",
            "hero_panel_sub": "rgba(241, 245, 249, 0.86)",
            "hero_ring_track": "rgba(255, 255, 255, 0.14)",
            "hero_ring_stroke": "#38BDF8",
            "hero_mini_bg": "rgba(255, 255, 255, 0.06)",
            "hero_mini_border": "rgba(255, 255, 255, 0.10)",
            "hero_mini_lbl": "rgba(226, 232, 240, 0.72)",
            "notice_bg": "rgba(99, 102, 241, 0.12)",
            "notice_border": "rgba(129, 140, 248, 0.30)",
            "notice_text": "#E0E7FF",
            "notice_strong": "#A5B4FC",
        }

    return {
        "bg": "#F8FAFC",
        "bg_mesh": (
            "radial-gradient(ellipse 75% 42% at 50% -8%, rgba(79, 70, 229, 0.08), transparent 64%), "
            "radial-gradient(circle at 90% 8%, rgba(14, 165, 233, 0.06), transparent 36%)"
        ),
        "sidebar_bg": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "surface_glass": "rgba(255, 255, 255, 0.96)",
        "border": "#E2E8F0",
        "border_strong": "#CBD5E1",
        "text": "#0F172A",
        "text_sec": "#334155",
        "text_muted": "#64748B",
        "accent": "#4F46E5",
        "accent_strong": "#4338CA",
        "accent_grad": "linear-gradient(135deg, #4F46E5 0%, #5B50F6 55%, #4338CA 100%)",
        "btn_primary_bg": "linear-gradient(135deg, #4F46E5 0%, #5B50F6 55%, #4338CA 100%)",
        "btn_primary_fg": "#FFFFFF",
        "btn_primary_border": "#4338CA",
        "accent_soft": "#EEF2FF",
        "accent_border": "#C7D2FE",
        "pill_track_bg": "#FFFFFF",
        "pill_inactive_bg": "#EEF2FF",
        "pill_inactive_hover": "#E0E7FF",
        "pill_inactive_text": "#4338CA",
        "pill_active_bg": "linear-gradient(135deg, #4F46E5 0%, #4338CA 100%)",
        "pill_active_text": "#FFFFFF",
        "nav_hover": "#F1F5F9",
        "nav_icon": "#64748B",
        "nav_icon_active": "#4F46E5",
        "nav_text": "#334155",
        "nav_active_text": "#4338CA",
        "logo_bg": "linear-gradient(135deg, #4F46E5 0%, #5B50F6 55%, #4338CA 100%)",
        "logo_border": "transparent",
        "status_bg": "#ECFDF5",
        "status_border": "#A7F3D0",
        "status_text": "#065F46",
        "status_dot": "#10B981",
        "meta_bg": "#F1F5F9",
        "meta_text": "#475569",
        "sev_low_hero": "linear-gradient(135deg, #ECFDF5 0%, #FFFFFF 68%)",
        "sev_low_border": "#A7F3D0",
        "sev_low_badge_bg": "#D1FAE5",
        "sev_low_badge_text": "#065F46",
        "sev_med_hero": "linear-gradient(135deg, #FFFBEB 0%, #FFFFFF 68%)",
        "sev_med_border": "#FDE68A",
        "sev_med_badge_bg": "#FEF3C7",
        "sev_med_badge_text": "#92400E",
        "sev_high_hero": "linear-gradient(135deg, #FFF7ED 0%, #FFFFFF 68%)",
        "sev_high_border": "#FED7AA",
        "sev_high_badge_bg": "#FFEDD5",
        "sev_high_badge_text": "#9A3412",
        "sev_crit_hero": "linear-gradient(135deg, #FFF1F2 0%, #FFFFFF 68%)",
        "sev_crit_border": "#FECDD3",
        "sev_crit_badge_bg": "#FFE4E6",
        "sev_crit_badge_text": "#9F1239",
        "cue_danger_bg": "#FFF1F2",
        "cue_danger_border": "#FECDD3",
        "cue_danger_fg": "#9F1239",
        "cue_info_bg": "#EEF2FF",
        "cue_info_border": "#C7D2FE",
        "cue_info_fg": "#3730A3",
        "xai_box_bg": "#F8FAFC",
        "xai_tok_fg": "#0F172A",
        "shadow": "0 1px 2px rgba(15, 23, 42, 0.04), 0 10px 26px -14px rgba(15, 23, 42, 0.12)",
        "input_bg": "#FFFFFF",
        "flow_num_bg": "#EEF2FF",
        "flow_num_text": "#4338CA",
        "avatar_bg": "#EEF2FF",
        "avatar_border": "#C7D2FE",
        "avatar_text": "#4F46E5",
        "code_bg": "#EEF2FF",
        "code_text": "#4338CA",
        "tile_indigo_bg": "#EEF2FF",
        "tile_indigo_fg": "#4F46E5",
        "tile_teal_bg": "#CCFBF1",
        "tile_teal_fg": "#0F766E",
        "tile_emerald_bg": "#ECFDF5",
        "tile_emerald_fg": "#059669",
        "tile_amber_bg": "#FFFBEB",
        "tile_amber_fg": "#D97706",
        "tile_orange_bg": "#FFF7ED",
        "tile_orange_fg": "#EA580C",
        "tile_rose_bg": "#FFF1F2",
        "tile_rose_fg": "#E11D48",
        "hero_surface": "linear-gradient(135deg, #FFFFFF 0%, #F5F7FF 56%, #EEF2FF 100%)",
        "hero_border": "#DCE3FA",
        "hero_shadow": "0 16px 38px -20px rgba(79, 70, 229, 0.24)",
        "hero_title": "#0F172A",
        "hero_sub_accent": "#4F46E5",
        "hero_sub": "#475569",
        "hero_eyebrow_bg": "#EEF2FF",
        "hero_eyebrow_border": "#C7D2FE",
        "hero_eyebrow_fg": "#4338CA",
        "hero_tag_bg": "#FFFFFF",
        "hero_tag_border": "#E2E8F0",
        "hero_tag_fg": "#334155",
        "hero_tag_icon": "#4F46E5",
        "hero_panel_bg": "#FFFFFF",
        "hero_panel_border": "#E2E8F0",
        "hero_panel_divider": "#E2E8F0",
        "hero_panel_title": "#4F46E5",
        "hero_panel_model": "#334155",
        "hero_panel_text": "#0F172A",
        "hero_panel_sub": "#475569",
        "hero_ring_track": "#E2E8F0",
        "hero_ring_stroke": "#4F46E5",
        "hero_mini_bg": "#F8FAFC",
        "hero_mini_border": "#E2E8F0",
        "hero_mini_lbl": "#64748B",
        "notice_bg": "#EEF2FF",
        "notice_border": "#C7D2FE",
        "notice_text": "#312E81",
        "notice_strong": "#4338CA",
    }


def _inject_styles(dark_mode: bool) -> None:
    t = _theme_tokens(dark_mode)
    icon_names = ("overview", "analyze", "result", "benchmarks", "team")
    nav_icon_css = "\n".join(
        f"""
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child({idx}) [data-testid="stRadioOption"] p::before {{
            content: "";
            display: inline-block;
            width: 17px;
            height: 17px;
            margin-right: 0.68rem;
            vertical-align: -3px;
            background-image: url("{_svg_data_uri(icon_name, t['nav_icon'])}");
            background-size: 17px 17px;
            background-repeat: no-repeat;
            opacity: 0.92;
            flex-shrink: 0;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child({idx}) [data-testid="stRadioOption"]:has(input:checked) p::before,
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child({idx}) [data-testid="stRadioOption"][data-selected="true"] p::before {{
            background-image: url("{_svg_data_uri(icon_name, t['nav_icon_active'])}");
            opacity: 1;
        }}
        """
        for idx, icon_name in enumerate(icon_names, start=1)
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Poppins:wght@600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

        html, body, .stApp {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {t["text"]};
            -webkit-font-smoothing: antialiased;
        }}
        .stMarkdown, .stButton, .stRadio, .stCheckbox, .stToggle, .stSelectbox,
        .stTextArea, .stDataFrame, .stAlert, .stTabs, input, button, textarea {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}
        /* Strictly preserve Streamlit Material Symbols icons */
        [data-testid="stIconMaterial"],
        span[data-testid="stIconMaterial"],
        .material-symbols-rounded,
        .material-icons {{
            font-family: 'Material Symbols Rounded', 'Material Icons' !important;
            font-style: normal !important;
            font-weight: 400 !important;
            line-height: 1 !important;
        }}
        h1, h2, h3, .vg-display {{
            font-family: 'Poppins', 'Inter', sans-serif !important;
        }}
        .stApp {{
            background-color: {t["bg"]} !important;
            background-image: {t["bg_mesh"]} !important;
            color: {t["text"]} !important;
        }}
        code, pre, .vg-mono {{
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
        }}
        .vg-tabular {{
            font-variant-numeric: tabular-nums !important;
        }}
        .stMarkdown code {{
            background: {t["code_bg"]} !important;
            color: {t["code_text"]} !important;
            padding: 0.12rem 0.38rem !important;
            border-radius: 6px !important;
            font-size: 0.84em !important;
            border: 1px solid {t["border"]};
        }}
        .stMarkdown p, .stMarkdown li, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4,
        label, .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {t["text"]};
        }}
        [data-testid="stCaptionContainer"] p {{
            color: {t["text_muted"]} !important;
            font-size: 0.82rem !important;
        }}

        /* Hide Deploy & MainMenu cleanly — keep stToolbar visible for sidebar toggle */
        [data-testid="stAppDeployButton"],
        .stDeployButton,
        [data-testid="stMainMenu"],
        [data-testid="stToolbarActions"],
        #MainMenu {{
            display: none !important;
        }}
        [data-testid="stToolbar"] {{
            visibility: visible !important;
            display: flex !important;
        }}
        header[data-testid="stHeader"],
        header[data-testid="stAppHeader"] {{
            background: transparent !important;
            border-bottom: none !important;
            height: 3.1rem !important;
        }}

        /* Single-Row Glassmorphic Top Navbar + Center Pill Track */
        .st-key-vg_top_navbar {{
            background: {t["surface_glass"]} !important;
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid {t["border"]} !important;
            border-radius: 18px !important;
            padding: 0.45rem 0.9rem !important;
            box-shadow: 0 4px 20px -8px rgba(15, 23, 42, 0.14) !important;
            margin-bottom: 1.25rem !important;
        }}
        .st-key-vg_top_navbar [data-testid="stHorizontalBlock"] {{
            align-items: center !important;
        }}
        .st-key-vg_top_navbar [data-testid="stElementContainer"],
        .st-key-vg_top_navbar [data-testid="stMarkdownContainer"],
        .st-key-vg_top_navbar [data-testid="stMarkdownContainer"] p {{
            margin: 0 !important;
            padding: 0 !important;
            display: flex !important;
            align-items: center !important;
        }}
        .st-key-vg_pill_track,
        .st-key-vg_mode_track {{
            background: {t["pill_track_bg"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 999px !important;
            padding: 0.24rem 0.34rem !important;
        }}
        .st-key-vg_pill_track .stButton > button,
        .st-key-vg_mode_track .stButton > button {{
            border-radius: 999px !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            padding: 0.42rem 0.55rem !important;
            min-height: 36px !important;
            line-height: 1.1 !important;
            white-space: nowrap !important;
        }}
        .st-key-vg_pill_track .stButton > button[kind="secondary"],
        .st-key-vg_mode_track .stButton > button[kind="secondary"] {{
            background: {t["pill_inactive_bg"]} !important;
            border: 1px solid transparent !important;
            color: {t["pill_inactive_text"]} !important;
            box-shadow: none !important;
        }}
        .st-key-vg_pill_track .stButton > button[kind="secondary"]:hover,
        .st-key-vg_mode_track .stButton > button[kind="secondary"]:hover {{
            background: {t["pill_inactive_hover"]} !important;
            color: {t["pill_inactive_text"]} !important;
            transform: none !important;
        }}
        .st-key-vg_pill_track .stButton > button[kind="primary"],
        .st-key-vg_mode_track .stButton > button[kind="primary"] {{
            background: {t["pill_active_bg"]} !important;
            border: 1px solid {t["btn_primary_border"]} !important;
            color: {t["pill_active_text"]} !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.14) !important;
        }}
        .st-key-vg_pill_track .stButton > button[kind="primary"] p,
        .st-key-vg_mode_track .stButton > button[kind="primary"] p {{
            color: {t["pill_active_text"]} !important;
        }}
        .st-key-nav_theme_pill {{
            display: flex !important;
            justify-content: flex-end !important;
        }}
        .st-key-nav_theme_pill button {{
            width: 42px !important;
            height: 38px !important;
            min-width: 42px !important;
            min-height: 38px !important;
            padding: 0 !important;
            border-radius: 999px !important;
            background: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            color: {t["accent"]} !important;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06) !important;
        }}
        .st-key-nav_theme_pill button:hover {{
            border-color: {t["accent"]} !important;
            background: {t["accent_soft"]} !important;
        }}
        .st-key-nav_theme_pill [data-testid="stIconMaterial"] {{
            font-size: 19px !important;
            color: {t["accent"]} !important;
            margin: 0 !important;
        }}

        @media (max-width: 820px) {{
            .st-key-vg_top_navbar {{
                display: none !important;
            }}
            [data-testid="stMainBlockContainer"],
            .block-container {{
                padding-top: 3.4rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
            }}
        }}

        /* Push-Aside Sidebar */
        section[data-testid="stSidebar"],
        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"] {{
            background-color: {t["sidebar_bg"]} !important;
            color: {t["text"]} !important;
        }}
        section[data-testid="stSidebar"][data-collapsed="false"],
        [data-testid="stSidebar"][data-collapsed="false"] {{
            border-right: 1px solid {t["border"]} !important;
            width: 286px !important;
            min-width: 286px !important;
            max-width: 286px !important;
        }}
        section[data-testid="stSidebar"][data-collapsed="true"],
        [data-testid="stSidebar"][data-collapsed="true"] {{
            width: 0px !important;
            min-width: 0px !important;
            max-width: 0px !important;
            flex: 0 0 0px !important;
            margin: 0 !important;
            padding: 0 !important;
            border-right: none !important;
            overflow: hidden !important;
        }}
        section[data-testid="stMain"],
        [data-testid="stAppViewContainer"] > section.main {{
            flex: 1 1 auto !important;
            width: 100% !important;
            min-width: 0 !important;
        }}
        [data-testid="stMainBlockContainer"],
        .block-container {{
            max-width: 1200px !important;
            width: 100% !important;
            margin-left: auto !important;
            margin-right: auto !important;
            padding-top: 2.55rem !important;
            padding-bottom: 3.2rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
        }}

        /* Sidebar collapse & expand buttons */
        [data-testid="stSidebarHeader"] {{
            padding: 0.7rem 0.9rem 0.25rem 0.9rem !important;
            min-height: 3.1rem !important;
            display: flex !important;
            align-items: center !important;
            justify-content: flex-end !important;
        }}
        [data-testid="stSidebarCollapseButton"] {{
            display: inline-flex !important;
            opacity: 1 !important;
            visibility: visible !important;
            pointer-events: auto !important;
        }}
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stExpandSidebarButton"],
        button[data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapsedControl"] button {{
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            opacity: 1 !important;
            visibility: visible !important;
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            border-radius: 10px !important;
            color: {t["text"]} !important;
            width: 38px !important;
            height: 38px !important;
            min-width: 38px !important;
            min-height: 38px !important;
            padding: 0 !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.14) !important;
            transition: all 0.16s ease !important;
            cursor: pointer !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 20px 20px !important;
        }}
        [data-testid="stExpandSidebarButton"],
        button[data-testid="stExpandSidebarButton"] {{
            background-image: url("{_svg_data_uri("menu", t["text"])}") !important;
        }}
        [data-testid="stExpandSidebarButton"]:hover,
        button[data-testid="stExpandSidebarButton"]:hover {{
            background-image: url("{_svg_data_uri("menu", t["accent"])}") !important;
            border-color: {t["accent"]} !important;
            background-color: {t["accent_soft"]} !important;
            transform: translateY(-1px);
        }}
        [data-testid="stSidebarCollapseButton"] button {{
            background-image: url("{_svg_data_uri("close_drawer", t["text"])}") !important;
        }}
        [data-testid="stSidebarCollapseButton"] button:hover {{
            background-image: url("{_svg_data_uri("close_drawer", t["accent"])}") !important;
            border-color: {t["accent"]} !important;
            background-color: {t["accent_soft"]} !important;
            transform: translateY(-1px);
        }}
        [data-testid="stSidebarCollapseButton"] button > *,
        [data-testid="stExpandSidebarButton"] > *,
        button[data-testid="stExpandSidebarButton"] > * {{
            opacity: 0 !important;
            width: 0 !important;
            height: 0 !important;
            overflow: hidden !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding-top: 0.2rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }}

        /* Sidebar brand & nav */
        .vg-brand {{
            display: flex;
            align-items: center;
            gap: 0.78rem;
            padding: 0.15rem 0.2rem 0.9rem 0.2rem;
            border-bottom: 1px solid {t["border"]};
            margin-bottom: 0.75rem;
        }}
        .vg-brand-logo {{
            width: 38px;
            height: 38px;
            border-radius: 11px;
            background: {t["logo_bg"]};
            border: 1px solid {t["logo_border"]};
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .vg-brand-title {{
            font-family: 'Poppins', sans-serif;
            font-weight: 700;
            font-size: 1.04rem;
            color: {t["text"]};
            letter-spacing: -0.02em;
            line-height: 1.15;
        }}
        .vg-brand-sub {{
            font-size: 0.70rem;
            color: {t["text_muted"]};
            font-weight: 600;
            margin-top: 0.12rem;
        }}
        .vg-nav-section-label {{
            font-size: 0.66rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.10em;
            color: {t["text_muted"]};
            margin: 0.85rem 0 0.42rem 0.24rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] {{
            gap: 0.26rem !important;
            width: 100% !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > * {{
            width: 100% !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"] {{
            background: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 10px !important;
            padding: 0.56rem 0.82rem !important;
            margin: 0 !important;
            width: 100% !important;
            transition: all 0.15s ease !important;
            cursor: pointer !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{
            background: {t["nav_hover"]} !important;
            transform: translateX(2px);
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked),
        section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{
            background: {t["accent_soft"]} !important;
            border: 1px solid {t["accent_border"]} !important;
            box-shadow: inset 3px 0 0 {t["accent"]} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child,
        section[data-testid="stSidebar"] [data-testid="stRadioOption"] input[type="radio"] {{
            display: none !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"] p {{
            font-size: 0.86rem !important;
            font-weight: 600 !important;
            color: {t["nav_text"]} !important;
            display: flex !important;
            align-items: center !important;
            margin: 0 !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p,
        section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{
            color: {t["nav_active_text"]} !important;
            font-weight: 700 !important;
        }}
        {nav_icon_css}

        .st-key-ui_dark_mode {{
            background: {t["surface_alt"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 11px !important;
            padding: 0.52rem 0.82rem !important;
            margin: 0 !important;
        }}
        .st-key-ui_dark_mode [data-testid="stCheckbox"],
        .st-key-ui_dark_mode label {{
            background: transparent !important;
            margin: 0 !important;
            padding: 0 !important;
        }}
        .st-key-ui_dark_mode label,
        .st-key-ui_dark_mode p,
        .st-key-ui_dark_mode span {{
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            color: {t["text"]} !important;
        }}

        /* Sidebar Integrity / Corpus Card */
        .vg-side-card {{
            margin-top: 0.25rem;
            padding: 0.88rem 0.92rem;
            border-radius: 12px;
            background: {t["surface_alt"]};
            border: 1px solid {t["border"]};
        }}
        .vg-side-card-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.56rem;
        }}
        .vg-side-card-title {{
            font-size: 0.67rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {t["text_muted"]};
        }}
        .vg-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.34rem;
            font-size: 0.66rem;
            font-weight: 700;
            padding: 0.16rem 0.52rem;
            border-radius: 999px;
            background: {t["status_bg"]};
            border: 1px solid {t["status_border"]};
            color: {t["status_text"]};
            white-space: nowrap;
        }}
        .vg-dot {{
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: {t["status_dot"]};
            display: inline-block;
            box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.22);
        }}
        .vg-kv-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.74rem;
            padding: 0.28rem 0;
            border-bottom: 1px solid {t["border"]};
            gap: 0.4rem;
        }}
        .vg-kv-row:last-child {{
            border-bottom: none;
            padding-bottom: 0;
        }}
        .vg-kv-label {{
            color: {t["text_muted"]};
            font-weight: 500;
        }}
        .vg-kv-val {{
            color: {t["text"]};
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.71rem;
            text-align: right;
        }}
        .vg-side-foot {{
            margin-top: 0.85rem;
            padding: 0.7rem 0.82rem;
            border-radius: 11px;
            background: {t["notice_bg"]};
            border: 1px solid {t["notice_border"]};
            font-size: 0.73rem;
            line-height: 1.48;
            color: {t["notice_text"]};
        }}
        .vg-side-foot strong {{
            color: {t["notice_strong"]};
        }}

        /* Top Navbar Brand */
        .vg-nav-brand-inline {{
            display: inline-flex;
            align-items: center;
            gap: 0.65rem;
            height: 42px;
            margin: 0;
            padding: 0;
        }}
        .vg-nav-logo-sm {{
            width: 36px;
            height: 36px;
            border-radius: 11px;
            background: {t["logo_bg"]};
            border: 1px solid {t["logo_border"]};
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .vg-nav-wordmark {{
            font-family: 'Poppins', sans-serif;
            font-weight: 700;
            font-size: 1.02rem;
            color: {t["text"]};
            letter-spacing: -0.02em;
            line-height: 1.1;
            white-space: nowrap;
        }}
        .vg-nav-subtag {{
            font-size: 0.67rem;
            font-weight: 600;
            color: {t["text_muted"]};
            display: block;
            line-height: 1.15;
            white-space: nowrap;
        }}

        /* Flagship Bento Hero */
        .vg-hero {{
            display: grid;
            grid-template-columns: 1.54fr 1fr;
            gap: 1.45rem;
            align-items: center;
            padding: 1.75rem 2.0rem;
            border-radius: 22px;
            background: {t["hero_surface"]};
            border: 1px solid {t["hero_border"]};
            color: {t["hero_title"]};
            box-shadow: {t["hero_shadow"]};
            margin-bottom: 0.95rem;
        }}
        @media (max-width: 960px) {{
            .vg-hero {{
                grid-template-columns: 1fr;
                padding: 1.45rem;
            }}
        }}
        .vg-hero-eyebrow {{
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            font-size: 0.71rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            background: {t["hero_eyebrow_bg"]};
            border: 1px solid {t["hero_eyebrow_border"]};
            color: {t["hero_eyebrow_fg"]};
            margin-bottom: 0.85rem;
        }}
        .vg-hero h1 {{
            margin: 0 0 0.5rem 0;
            font-size: 2.2rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: {t["hero_title"]} !important;
            line-height: 1.15;
        }}
        .vg-hero-accent {{
            color: {t["hero_sub_accent"]};
            font-weight: 600;
            font-size: 1.38rem;
            letter-spacing: -0.02em;
        }}
        .stMarkdown .vg-hero p,
        .vg-hero p,
        .vg-hero-sub {{
            margin: 0 0 1.15rem 0 !important;
            font-size: 0.94rem !important;
            color: {t["hero_sub"]} !important;
            line-height: 1.58 !important;
            max-width: 610px;
        }}
        .vg-hero-tags {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
        }}
        .vg-hero-tag {{
            display: inline-flex;
            align-items: center;
            gap: 0.32rem;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.26rem 0.62rem;
            border-radius: 9px;
            background: {t["hero_tag_bg"]};
            border: 1px solid {t["hero_tag_border"]};
            color: {t["hero_tag_fg"]};
            white-space: nowrap;
        }}
        .vg-hero-panel {{
            background: {t["hero_panel_bg"]};
            border: 1px solid {t["hero_panel_border"]};
            backdrop-filter: blur(14px);
            border-radius: 17px;
            padding: 1.2rem 1.28rem;
            box-shadow: {t["shadow"]};
        }}
        .vg-hero-panel-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.85rem;
            padding-bottom: 0.62rem;
            border-bottom: 1px solid {t["hero_panel_divider"]};
        }}
        .vg-hero-panel-title {{
            font-size: 0.70rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {t["hero_panel_title"]};
        }}
        .vg-hero-ring-row {{
            display: flex;
            align-items: center;
            gap: 1rem;
            margin-bottom: 0.88rem;
        }}
        .vg-hero-mini-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.52rem;
        }}
        .vg-hero-mini {{
            background: {t["hero_mini_bg"]};
            border: 1px solid {t["hero_mini_border"]};
            border-radius: 10px;
            padding: 0.54rem 0.6rem;
        }}
        .vg-hero-mini-lbl {{
            font-size: 0.64rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t["hero_mini_lbl"]};
            font-weight: 600;
        }}
        .vg-hero-mini-val {{
            font-size: 0.96rem;
            font-weight: 800;
            color: {t["hero_panel_text"]};
            margin-top: 0.16rem;
            font-variant-numeric: tabular-nums;
        }}

        /* Subpage header */
        .vg-page-head {{
            margin-bottom: 0.72rem;
        }}
        .vg-page-kicker {{
            font-size: 0.70rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: {t["accent"]};
            margin-bottom: 0.16rem;
        }}
        .vg-page-title {{
            font-size: 1.68rem;
            font-weight: 800;
            color: {t["text"]} !important;
            letter-spacing: -0.025em;
            margin: 0 0 0.22rem 0;
            line-height: 1.16;
        }}
        .stMarkdown .vg-page-desc,
        .vg-page-desc {{
            font-size: 0.91rem !important;
            color: {t["text_muted"]} !important;
            margin: 0 !important;
            line-height: 1.5 !important;
        }}

        /* Bento KPI grids */
        .vg-kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 0.85rem;
        }}
        .vg-kpi-grid-5 {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 0.95rem;
        }}
        @media (max-width: 960px) {{
            .vg-kpi-grid, .vg-kpi-grid-5 {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .vg-kpi-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 15px;
            padding: 1.0rem 1.12rem;
            box-shadow: {t["shadow"]};
            transition: transform 0.16s ease, border-color 0.16s ease;
        }}
        .vg-kpi-card:hover {{
            transform: translateY(-2px);
            border-color: {t["accent_border"]};
        }}
        .vg-kpi-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.58rem;
        }}
        .vg-kpi-label {{
            font-size: 0.70rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {t["text_muted"]};
        }}
        .vg-icon-tile {{
            width: 30px;
            height: 30px;
            border-radius: 9px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .vg-kpi-value {{
            font-family: 'Poppins', 'Inter', sans-serif;
            font-size: 1.38rem;
            font-weight: 800;
            color: {t["text"]};
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin-bottom: 0.24rem;
            font-variant-numeric: tabular-nums;
            word-break: break-word;
        }}
        .vg-kpi-sub {{
            font-size: 0.76rem;
            color: {t["text_muted"]};
            font-weight: 500;
        }}

        /* Surface cards */
        .vg-surface {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 16px;
            padding: 1.2rem 1.35rem;
            box-shadow: {t["shadow"]};
            margin-bottom: 1rem;
        }}
        .vg-surface-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.65rem;
            margin-bottom: 0.75rem;
        }}
        .vg-surface-title-wrap {{
            display: flex;
            align-items: center;
            gap: 0.62rem;
        }}
        .vg-surface h3 {{
            margin: 0;
            font-size: 1.0rem;
            font-weight: 700;
            color: {t["text"]} !important;
        }}
        .vg-list {{
            margin: 0;
            padding-left: 1.15rem;
            color: {t["text_sec"]};
            font-size: 0.87rem;
            line-height: 1.6;
        }}
        .vg-list li {{
            margin-bottom: 0.45rem;
            color: {t["text_sec"]};
        }}
        .vg-list strong {{
            color: {t["text"]};
        }}

        /* 4-Step Pipeline Flow */
        .vg-flow-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin: 0.65rem 0 1.2rem 0;
        }}
        @media (max-width: 960px) {{
            .vg-flow-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .vg-flow-step {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 14px;
            padding: 1.0rem 1.05rem;
            box-shadow: {t["shadow"]};
        }}
        .vg-flow-num {{
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.66rem;
            font-weight: 700;
            color: {t["flow_num_text"]};
            background: {t["flow_num_bg"]};
            border-radius: 6px;
            padding: 0.14rem 0.5rem;
            margin-bottom: 0.48rem;
        }}
        .vg-flow-title {{
            font-size: 0.89rem;
            font-weight: 700;
            color: {t["text"]};
            margin-bottom: 0.25rem;
        }}
        .vg-flow-desc {{
            font-size: 0.77rem;
            color: {t["text_muted"]};
            line-height: 1.46;
        }}

        /* Preset cards */
        .vg-preset-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 13px;
            padding: 0.82rem 0.92rem;
            margin-bottom: 0.45rem;
            box-shadow: {t["shadow"]};
            min-height: 92px;
        }}
        .vg-preset-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.35rem;
            margin-bottom: 0.3rem;
        }}
        .vg-preset-title {{
            font-size: 0.82rem;
            font-weight: 700;
            color: {t["text"]};
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
        }}
        .vg-preset-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }}
        .vg-preset-desc {{
            font-size: 0.74rem;
            color: {t["text_muted"]};
            line-height: 1.4;
        }}

        /* Severity Result Hero */
        .vg-result-hero {{
            border-radius: 18px;
            padding: 1.15rem 1.38rem;
            margin-bottom: 0.88rem;
            border: 1px solid {t["border"]};
            box-shadow: {t["shadow"]};
        }}
        .vg-result-hero.sev-low {{
            background: {t["sev_low_hero"]};
            border-color: {t["sev_low_border"]};
            border-left: 5px solid #0D9488;
        }}
        .vg-result-hero.sev-medium {{
            background: {t["sev_med_hero"]};
            border-color: {t["sev_med_border"]};
            border-left: 5px solid #D97706;
        }}
        .vg-result-hero.sev-high {{
            background: {t["sev_high_hero"]};
            border-color: {t["sev_high_border"]};
            border-left: 5px solid #EA580C;
        }}
        .vg-result-hero.sev-critical {{
            background: {t["sev_crit_hero"]};
            border-color: {t["sev_crit_border"]};
            border-left: 5px solid #E11D48;
        }}
        .vg-result-top {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-bottom: 0.95rem;
        }}
        .vg-sev-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.42rem 1.05rem;
            border-radius: 999px;
            font-family: 'Poppins', sans-serif;
            font-weight: 700;
            font-size: 1.04rem;
            letter-spacing: 0.03em;
        }}
        .vg-sev-badge.sev-low {{
            background: {t["sev_low_badge_bg"]};
            color: {t["sev_low_badge_text"]};
            border: 1px solid {t["sev_low_border"]};
        }}
        .vg-sev-badge.sev-medium {{
            background: {t["sev_med_badge_bg"]};
            color: {t["sev_med_badge_text"]};
            border: 1px solid {t["sev_med_border"]};
        }}
        .vg-sev-badge.sev-high {{
            background: {t["sev_high_badge_bg"]};
            color: {t["sev_high_badge_text"]};
            border: 1px solid {t["sev_high_border"]};
        }}
        .vg-sev-badge.sev-critical {{
            background: {t["sev_crit_badge_bg"]};
            color: {t["sev_crit_badge_text"]};
            border: 1px solid {t["sev_crit_border"]};
        }}
        .vg-meta-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            color: {t["meta_text"]};
            background: {t["meta_bg"]};
            border: 1px solid {t["border"]};
            padding: 0.28rem 0.64rem;
            border-radius: 8px;
            display: inline-flex;
            align-items: center;
            gap: 0.34rem;
            white-space: nowrap;
            flex-shrink: 0;
        }}

        /* Risk signal pills & Word XAI box */
        .vg-cue-wrap {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
            margin-top: 0.35rem;
        }}
        .vg-cue-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.34rem;
            padding: 0.3rem 0.68rem;
            border-radius: 999px;
            font-size: 0.77rem;
            font-weight: 600;
            background: {t["cue_info_bg"]};
            color: {t["cue_info_fg"]};
            border: 1px solid {t["cue_info_border"]};
        }}
        .vg-cue-pill-danger {{
            background: {t["cue_danger_bg"]};
            color: {t["cue_danger_fg"]};
            border: 1px solid {t["cue_danger_border"]};
        }}
        .vg-xai-box {{
            background: {t["xai_box_bg"]};
            border: 1px solid {t["border"]};
            border-radius: 12px;
            padding: 0.95rem 1.12rem;
            line-height: 2.05;
            font-size: 0.94rem;
            color: {t["xai_tok_fg"]};
        }}
        .vg-tok-span {{
            padding: 2px 6px;
            border-radius: 6px;
            margin: 1px 2px;
            display: inline-block;
        }}

        /* Distribution bars */
        .vg-bar-track {{
            width: 100%;
            height: 11px;
            border-radius: 999px;
            background: {t["surface_alt"]};
            border: 1px solid {t["border"]};
            overflow: hidden;
            display: flex;
            margin: 0.5rem 0 0.42rem 0;
        }}

        /* 5-Member Team Grid */
        .vg-team-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.8rem;
            margin: 0.55rem 0 1.15rem 0;
        }}
        @media (max-width: 1050px) {{
            .vg-team-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .vg-member-card {{
            background: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 15px;
            padding: 1.0rem 0.92rem;
            box-shadow: {t["shadow"]};
            transition: transform 0.16s ease, border-color 0.16s ease;
        }}
        .vg-member-card:hover {{
            transform: translateY(-2px);
            border-color: {t["accent_border"]};
        }}
        .vg-avatar {{
            width: 40px;
            height: 40px;
            border-radius: 11px;
            background: {t["avatar_bg"]};
            border: 1px solid {t["avatar_border"]};
            color: {t["avatar_text"]};
            font-family: 'Poppins', sans-serif;
            font-weight: 700;
            font-size: 0.86rem;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.62rem;
        }}
        .vg-member-name {{
            font-size: 0.89rem;
            font-weight: 700;
            color: {t["text"]};
            line-height: 1.25;
        }}
        .vg-member-id {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            color: {t["accent"]};
            font-weight: 600;
            margin: 0.2rem 0 0.45rem 0;
        }}
        .vg-member-role {{
            font-size: 0.75rem;
            color: {t["text_muted"]};
            line-height: 1.42;
        }}

        /* Native Streamlit controls themed uniformly */
        .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.83rem !important;
            padding: 0.48rem 0.88rem !important;
            transition: all 0.15s ease !important;
            white-space: nowrap !important;
        }}
        .stButton > button:not([kind="primary"]),
        .stDownloadButton > button {{
            background: {t["surface"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            color: {t["text"]} !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
        }}
        .stButton > button:not([kind="primary"]):hover,
        .stDownloadButton > button:hover {{
            border-color: {t["accent"]} !important;
            color: {t["accent"]} !important;
            background: {t["accent_soft"]} !important;
            transform: translateY(-1px);
        }}
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button[kind="primary"] {{
            background: {t["btn_primary_bg"]} !important;
            border: 1px solid {t["btn_primary_border"]} !important;
            color: {t["btn_primary_fg"]} !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.12) !important;
        }}
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button[kind="primary"]:hover {{
            opacity: 0.92;
            transform: translateY(-1px);
        }}
        .stButton > button[kind="primary"] p,
        .stFormSubmitButton > button[kind="primary"] p {{
            color: {t["btn_primary_fg"]} !important;
        }}
        div[data-baseweb="input"],
        div[data-baseweb="base-input"],
        div[data-baseweb="textarea"],
        div[data-baseweb="select"] > div {{
            background-color: {t["input_bg"]} !important;
            border-color: {t["border_strong"]} !important;
            color: {t["text"]} !important;
            border-radius: 11px !important;
        }}
        div[data-baseweb="textarea"] textarea,
        textarea {{
            background-color: {t["input_bg"]} !important;
            color: {t["text"]} !important;
            font-size: 0.9rem !important;
            line-height: 1.55 !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background: {t["surface"]} !important;
            border: 1.5px dashed {t["border_strong"]} !important;
            border-radius: 14px !important;
            color: {t["text"]} !important;
            padding: 1.0rem !important;
        }}
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] span {{
            color: {t["text_muted"]} !important;
        }}
        [data-testid="stExpander"] {{
            background: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 14px !important;
            box-shadow: {t["shadow"]};
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {{
            color: {t["text"]} !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stPlotlyChart"] {{
            background: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 16px !important;
            padding: 0.6rem 0.75rem 0.2rem 0.75rem !important;
            box-shadow: {t["shadow"]};
        }}
        div[data-testid="stImage"] img {{
            border-radius: 14px;
            border: 1px solid {t["border"]};
            box-shadow: {t["shadow"]};
        }}
        div[data-testid="stAlert"] {{
            border-radius: 13px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _apply_plotly_theme(fig: go.Figure, dark_mode: bool, height: int = 280) -> go.Figure:
    fg = "#F8FAFC" if dark_mode else "#0F172A"
    sub = "#CBD5E1" if dark_mode else "#475569"
    grid = "#223156" if dark_mode else "#E2E8F0"
    hover_bg = "#111A31" if dark_mode else "#FFFFFF"
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=sub, size=12),
        title_font=dict(family="Poppins, Inter, sans-serif", color=fg, size=14),
        height=height,
        hoverlabel=dict(
            bgcolor=hover_bg,
            bordercolor=grid,
            font=dict(family="Inter, sans-serif", color=fg, size=12),
        ),
        legend=dict(font=dict(color=sub)),
    )
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, tickfont=dict(color=sub))
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, tickfont=dict(color=sub))
    return fig


# ---------------------------------------------------------------------------
# Cached Model & Artifact Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained VulnGuard NLP models...")
def load_classical_bundle() -> dict[str, Any]:
    # Pre-warm NLTK WordNet lemmatizer inside cached loader so live inference reflects warm latency
    preprocess_lemmatize("Remote attacker exploits SQL injection vulnerability.")
    return {
        "dom_ext": CyberDomainFeatureExtractor(),
        "dom_scaler": joblib.load(MODELS_DIR / "domain_scaler.joblib"),
        "tfidf_base": joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib"),
        "lr_tfidf": joblib.load(MODELS_DIR / "tuned_lr_tfidf.joblib"),
        "lr_model": joblib.load(MODELS_DIR / "tuned_logistic_regression.joblib"),
        "lgb_tfidf": joblib.load(MODELS_DIR / "tuned_lgbm_tfidf.joblib"),
        "lgb_model": joblib.load(MODELS_DIR / "tuned_lightgbm.joblib"),
        "svm_model": joblib.load(MODELS_DIR / "baseline_linear_svm.joblib"),
    }


@st.cache_resource(show_spinner=False)
def load_dl_bundle() -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not _HAS_TORCH:
        return out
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
            with torch.inference_mode():
                m(torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long))
            out["textcnn"] = m
        lstm_p = MODELS_DIR / "bilstm_attn_best.pt"
        if lstm_p.exists():
            ckpt = torch.load(lstm_p, map_location="cpu", weights_only=False)
            m = BiLSTMAttention(**ckpt["config"])
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            with torch.inference_mode():
                m(torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long))
            out["bilstm"] = m
    return out


@st.cache_resource(show_spinner=False)
def load_bert_bundle() -> dict[str, Any]:
    if not (_HAS_TORCH and _HAS_TRANSFORMERS):
        return {}
    bert_dir = MODELS_DIR / "bert_finetuned"
    if bert_dir.exists() and (bert_dir / "config.json").exists():
        tok = AutoTokenizer.from_pretrained(str(bert_dir))
        mod = AutoModelForSequenceClassification.from_pretrained(
            str(bert_dir), attn_implementation="eager"
        )
        mod.eval()
        with torch.inference_mode():
            enc = tok(["warmup"], padding=True, truncation=True, max_length=16, return_tensors="pt")
            mod(**enc)
        return {"tokenizer": tok, "model": mod}
    return {}


@st.cache_data(show_spinner=False)
def load_benchmark_data() -> dict[str, Any]:
    return {
        "leaderboard": pd.read_csv(RESULTS_DIR / "master_leaderboard.csv"),
        "tuning": json.loads((RESULTS_DIR / "tuning_comparison.json").read_text(encoding="utf-8")),
        "eda": json.loads((RESULTS_DIR / "eda_stats.json").read_text(encoding="utf-8")),
        "dataset": json.loads((RESULTS_DIR / "dataset_summary.json").read_text(encoding="utf-8")),
        "errors": json.loads((RESULTS_DIR / "error_analysis.json").read_text(encoding="utf-8")),
        "ablation": json.loads((RESULTS_DIR / "feature_ablation.json").read_text(encoding="utf-8")),
        "sample_test": pd.read_parquet(TEST_SPLIT_PATH)[
            ["cve_id", "cwe_id", "cvss_v3", "severity", "description"]
        ].head(25),
    }


# ---------------------------------------------------------------------------
# Inference & Real-Time XAI Helpers
# ---------------------------------------------------------------------------
def predict_texts_single_model(
    texts: list[str],
    model_choice: str,
    cb: dict[str, Any],
    dl: dict[str, Any],
    bert: dict[str, Any],
) -> np.ndarray:
    lemmas = [preprocess_lemmatize(t) for t in texts]
    dom_raw = cb["dom_ext"].transform(texts)
    dom_s = cb["dom_scaler"].transform(dom_raw) * 0.25

    def _lr() -> np.ndarray:
        x_mat = hstack([cb["lr_tfidf"].transform(lemmas), csr_matrix(dom_s)]).tocsr()
        return cb["lr_model"].predict_proba(x_mat)

    def _lgb() -> np.ndarray:
        x_mat = hstack([cb["lgb_tfidf"].transform(lemmas), csr_matrix(dom_raw)]).tocsr().astype(np.float32)
        return cb["lgb_model"].predict_proba(x_mat)

    def _svm() -> np.ndarray:
        x_mat = hstack([cb["tfidf_base"].transform(lemmas), csr_matrix(dom_s)]).tocsr()
        return cb["svm_model"].predict_proba(x_mat)

    def _textcnn() -> np.ndarray:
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

    def _bilstm() -> np.ndarray:
        vocab = dl["vocab"]
        probs = []
        with torch.inference_mode():
            for lem in lemmas:
                ids = [vocab.get(w, UNK_IDX) for w in lem.split()[:MAX_SEQ_LEN]] or [UNK_IDX]
                logits = dl["bilstm"](torch.tensor([ids], dtype=torch.long))
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy()[0])
        return np.vstack(probs)

    def _bert() -> np.ndarray:
        enc = bert["tokenizer"](
            texts, padding=True, truncation=True, max_length=96, return_tensors="pt"
        )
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

    parts = [(0.35, _lgb()), (0.25, _lr()), (0.15, _svm())]
    if "textcnn" in dl:
        parts.append((0.15, _textcnn()))
    if "model" in bert:
        parts.append((0.10, _bert()))
    total_w = sum(w for w, _ in parts)
    return sum((w / total_w) * p for w, p in parts)


def compute_fast_word_attribution(
    text: str,
    pred_cls: int,
    model_choice: str,
    cb: dict[str, Any],
    dl: dict[str, Any],
    bert: dict[str, Any],
) -> tuple[list[tuple[str, float]], str]:
    if model_choice == "BiLSTM-Attention (DL)" and "bilstm" in dl:
        lem_toks = preprocess_lemmatize(text).split()[:MAX_SEQ_LEN]
        vocab = dl["vocab"]
        ids = [vocab.get(tok, UNK_IDX) for tok in lem_toks] or [UNK_IDX]
        with torch.inference_mode():
            _, attn = dl["bilstm"](torch.tensor([ids], dtype=torch.long), return_attention=True)
        weights = attn[0].cpu().numpy()[: len(lem_toks)]
        if weights.max() > 0:
            weights = weights / weights.max()
        return list(zip(lem_toks, weights.tolist())), "BiLSTM Additive Self-Attention (Token Weights)"

    if model_choice == "Fine-Tuned BERT (Transformer)" and "model" in bert:
        enc = bert["tokenizer"](text, truncation=True, max_length=96, return_tensors="pt")
        with torch.inference_mode():
            out = bert["model"](**enc, output_attentions=True)
        cls_attn = out.attentions[-1][0].mean(dim=0)[0].cpu().numpy()
        raw_toks = bert["tokenizer"].convert_ids_to_tokens(enc["input_ids"][0].tolist())
        words: list[str] = []
        scores: list[float] = []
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


def render_highlighted_html(
    token_scores: list[tuple[str, float]],
    pred_label: str,
    dark_mode: bool,
    signed: bool = True,
) -> str:
    base_hex = SEVERITY_COLORS[pred_label]
    r, g, b = tuple(int(base_hex.lstrip("#")[i : i + 2], 16) for i in (0, 2, 4))
    default_fg = "#F1F5F9" if dark_mode else "#0F172A"
    mit_fg = "#C7D2FE" if dark_mode else "#1E3A8A"
    spans = []
    for tok, sc in token_scores:
        safe_tok = html.escape(tok)
        if signed:
            if sc > 0.12:
                alpha = min(0.78, 0.18 + 0.58 * sc)
                fg = "#FFFFFF" if (dark_mode or (alpha > 0.50 and pred_label in ("CRITICAL", "HIGH"))) else "#0F172A"
                spans.append(
                    f'<span class="vg-tok-span" style="background:rgba({r},{g},{b},{alpha:.2f});'
                    f'color:{fg};font-weight:600;" title="Supporting weight: {sc:+.2f}">{safe_tok}</span>'
                )
            elif sc < -0.18:
                alpha = min(0.42, 0.12 + 0.30 * abs(sc))
                spans.append(
                    f'<span class="vg-tok-span" style="background:rgba(79,70,229,{alpha:.2f});'
                    f'color:{mit_fg};" title="Mitigating weight: {sc:+.2f}">{safe_tok}</span>'
                )
            else:
                spans.append(f'<span class="vg-tok-span" style="color:{default_fg};">{safe_tok}</span>')
        else:
            alpha = min(0.78, 0.08 + 0.70 * max(0.0, sc))
            fg = "#FFFFFF" if (dark_mode or (alpha > 0.52 and pred_label in ("CRITICAL", "HIGH"))) else "#0F172A"
            fw = "700" if sc > 0.45 else "400"
            spans.append(
                f'<span class="vg-tok-span" style="background:rgba({r},{g},{b},{alpha:.2f});'
                f'color:{fg};font-weight:{fw};" title="Attention weight: {sc:.2f}">{safe_tok}</span>'
            )
    return f'<div class="vg-xai-box">{" ".join(spans)}</div>'


def _run_analysis(
    text: str,
    model_choice: str,
    cb: dict[str, Any],
    dl: dict[str, Any],
    bert: dict[str, Any],
    preset_label: str = "Custom Advisory",
    compute_lime: bool = False,
) -> dict[str, Any]:
    clean_text = text.strip()
    t0 = time.perf_counter()
    probs = predict_texts_single_model([clean_text], model_choice, cb, dl, bert)[0]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    pred_idx = int(np.argmax(probs))
    pred_lbl = LABELS[pred_idx]
    conf = float(probs[pred_idx])
    dom_vec = cb["dom_ext"].transform([clean_text])[0]
    signals = []
    for idx_f, fname in enumerate(DOMAIN_FEATURE_NAMES[:15]):
        if dom_vec[idx_f] > 0.5:
            lbl, is_danger = DOMAIN_BADGES[fname]
            signals.append({"name": fname, "label": lbl, "is_danger": is_danger})
    tok_scores, xai_method = compute_fast_word_attribution(
        clean_text, pred_idx, model_choice, cb, dl, bert
    )
    lime_items: list[tuple[str, float]] | None = None
    if compute_lime:
        lime_exp = LimeTextExplainer(class_names=LABELS, random_state=SEED)
        exp = lime_exp.explain_instance(
            clean_text,
            lambda xs: predict_texts_single_model(xs, model_choice, cb, dl, bert),
            labels=(pred_idx,),
            num_features=10,
            num_samples=400,
        )
        lime_items = exp.as_list(label=pred_idx)[::-1]

    result = {
        "text": clean_text,
        "preset_label": preset_label,
        "model": model_choice,
        "probs": [float(p) for p in probs],
        "pred_idx": pred_idx,
        "pred_label": pred_lbl,
        "confidence": conf,
        "latency_ms": float(latency_ms),
        "signals": signals,
        "tok_scores": tok_scores,
        "xai_method": xai_method,
        "is_signed": "Attention" not in xai_method,
        "lime_items": lime_items,
    }
    st.session_state["last_analysis"] = result
    return result


def _ensure_analysis_ready(
    selected_model: str,
    cb: dict[str, Any],
    dl: dict[str, Any],
    bert: dict[str, Any],
) -> dict[str, Any]:
    if "cve_input" not in st.session_state:
        st.session_state["cve_input"] = PRESET_CARDS[0]["text"]
        st.session_state["active_preset_label"] = PRESET_CARDS[0]["title"]
    existing = st.session_state.get("last_analysis")
    if (
        existing is None
        or existing.get("model") != selected_model
        or not str(existing.get("text", "")).strip()
    ):
        return _run_analysis(
            text=str(st.session_state["cve_input"]),
            model_choice=selected_model,
            cb=cb,
            dl=dl,
            bert=bert,
            preset_label=str(st.session_state.get("active_preset_label", PRESET_CARDS[0]["title"])),
            compute_lime=False,
        )
    return existing


# ---------------------------------------------------------------------------
# Shared UI Chrome Components
# ---------------------------------------------------------------------------
def _render_top_navbar(selected_page: str, dark_mode: bool) -> None:
    with st.container(key="vg_top_navbar"):
        c_brand, c_track, c_theme = st.columns(
            [1.82, 5.68, 0.45],
            vertical_alignment="center",
            gap="small",
        )
        with c_brand:
            _render_html(
                f"""
                <div class="vg-nav-brand-inline">
                    <span class="vg-nav-logo-sm">{_brand_logo_svg(19)}</span>
                    <span style="display:flex;flex-direction:column;justify-content:center;">
                        <span class="vg-nav-wordmark">VulnGuard NLP</span>
                        <span class="vg-nav-subtag">CVE Severity AI</span>
                    </span>
                </div>
                """
            )
        with c_track:
            with st.container(key="vg_pill_track"):
                nav_cols = st.columns([0.85, 1.38, 1.08, 1.04, 1.32], gap="small")
                for col_slot, page_key in zip(nav_cols, NAV_PAGES):
                    with col_slot:
                        st.button(
                            page_key,
                            key=f"topnav_{PAGE_TO_SLUG[page_key]}",
                            type="primary" if selected_page == page_key else "secondary",
                            width="stretch",
                            on_click=_set_nav_page,
                            args=(page_key,),
                        )
        with c_theme:
            st.button(
                "",
                icon=":material/light_mode:" if dark_mode else ":material/dark_mode:",
                key="nav_theme_pill",
                type="secondary",
                on_click=_toggle_theme,
            )


def _render_page_header(kicker: str, title: str, subtitle: str) -> None:
    _render_html(
        f"""
        <div class="vg-page-head">
            <div class="vg-page-kicker">{html.escape(kicker)}</div>
            <h1 class="vg-page-title">{html.escape(title)}</h1>
            <p class="vg-page-desc">{html.escape(subtitle)}</p>
        </div>
        """
    )


def _render_prob_chart(probs: list[float], dark_mode: bool, height: int = 235) -> None:
    prob_df = pd.DataFrame(
        {
            "Severity": LABELS,
            "Probability": probs,
            "Color": [SEVERITY_COLORS[lbl] for lbl in LABELS],
        }
    )
    fig = go.Figure(
        go.Bar(
            x=prob_df["Probability"],
            y=prob_df["Severity"],
            orientation="h",
            marker=dict(color=prob_df["Color"], line=dict(width=0)),
            text=[f"{p:.1%}" for p in prob_df["Probability"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title="Calibrated Multi-Class Probability Distribution",
        xaxis=dict(range=[0, 1.15], tickformat=".0%", title="Posterior Probability"),
        yaxis=dict(categoryorder="array", categoryarray=LABELS, title=""),
        margin=dict(l=8, r=28, t=38, b=30),
    )
    _apply_plotly_theme(fig, dark_mode=dark_mode, height=height)
    st.plotly_chart(fig, width="stretch")


def _render_result_hero(res: dict[str, Any], dark_mode: bool, compact: bool = False) -> None:
    t = _theme_tokens(dark_mode)
    lbl = str(res["pred_label"])
    sev_cls = f"sev-{lbl.lower()}"
    badge_fg_map = {
        "LOW": t["sev_low_badge_text"],
        "MEDIUM": t["sev_med_badge_text"],
        "HIGH": t["sev_high_badge_text"],
        "CRITICAL": t["sev_crit_badge_text"],
    }
    tile_map = {
        "LOW": (t["tile_emerald_bg"], t["tile_emerald_fg"]),
        "MEDIUM": (t["tile_amber_bg"], t["tile_amber_fg"]),
        "HIGH": (t["tile_orange_bg"], t["tile_orange_fg"]),
        "CRITICAL": (t["tile_rose_bg"], t["tile_rose_fg"]),
    }
    t_bg, t_fg = tile_map[lbl]
    kpis_html = ""
    if not compact:
        kpis_html = f"""
        <div class="vg-kpi-grid" style="margin-bottom:0;">
            <div class="vg-kpi-card">
                <div class="vg-kpi-head">
                    <span class="vg-kpi-label">Predicted Tier</span>
                    <span class="vg-icon-tile" style="background:{t_bg};">{_svg_icon("target", t_fg, 15)}</span>
                </div>
                <div class="vg-kpi-value">{html.escape(lbl)}</div>
                <div class="vg-kpi-sub">CVSS v3.x Qualitative Class</div>
            </div>
            <div class="vg-kpi-card">
                <div class="vg-kpi-head">
                    <span class="vg-kpi-label">Model Confidence</span>
                    <span class="vg-icon-tile" style="background:{t['tile_indigo_bg']};">{_svg_icon("activity", t['tile_indigo_fg'], 15)}</span>
                </div>
                <div class="vg-kpi-value vg-mono">{res['confidence']:.1%}</div>
                <div class="vg-kpi-sub">Calibrated top-class probability</div>
            </div>
            <div class="vg-kpi-card">
                <div class="vg-kpi-head">
                    <span class="vg-kpi-label">Est. CVSS Range</span>
                    <span class="vg-icon-tile" style="background:{t['tile_teal_bg']};">{_svg_icon("shield", t['tile_teal_fg'], 15)}</span>
                </div>
                <div class="vg-kpi-value vg-mono">{html.escape(CVSS_RANGE_MAP[lbl])}</div>
                <div class="vg-kpi-sub">NIST NVD v3.1 Severity Scale</div>
            </div>
            <div class="vg-kpi-card">
                <div class="vg-kpi-head">
                    <span class="vg-kpi-label">Inference Latency</span>
                    <span class="vg-icon-tile" style="background:{t['tile_amber_bg']};">{_svg_icon("clock", t['tile_amber_fg'], 15)}</span>
                </div>
                <div class="vg-kpi-value vg-mono">{res['latency_ms']:.1f} ms</div>
                <div class="vg-kpi-sub">Single-advisory CPU runtime</div>
            </div>
        </div>
        """

    _render_html(
        f"""
        <div class="vg-result-hero {sev_cls}">
            <div class="vg-result-top" style="margin-bottom:{'0' if compact else '0.95rem'};">
                <div>
                    <div style="font-size:0.71rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:{t['text_muted']};margin-bottom:0.35rem;">
                        Predicted CVSS v3.x Vulnerability Severity
                    </div>
                    <span class="vg-sev-badge {sev_cls}">
                        {_svg_icon("shield", badge_fg_map[lbl], 16)}
                        {html.escape(lbl)}
                    </span>
                </div>
                <div style="display:flex;flex-wrap:wrap;gap:0.42rem;">
                    <span class="vg-meta-pill">{_svg_icon("cpu", t['accent'], 13)} {html.escape(str(res['model']))}</span>
                    <span class="vg-meta-pill">Confidence: {res['confidence']:.1%}</span>
                    <span class="vg-meta-pill">CVSS {html.escape(CVSS_RANGE_MAP[lbl])}</span>
                    <span class="vg-meta-pill">{res['latency_ms']:.1f} ms</span>
                </div>
            </div>
            {kpis_html}
        </div>
        """
    )


def _render_signals_card(res: dict[str, Any], dark_mode: bool) -> None:
    t = _theme_tokens(dark_mode)
    signals = res.get("signals", [])
    if signals:
        pills = "".join(
            f'<span class="vg-cue-pill {"vg-cue-pill-danger" if s["is_danger"] else ""}">'
            f'{_svg_icon("alert" if s["is_danger"] else "check", t["cue_danger_fg"] if s["is_danger"] else t["cue_info_fg"], 12)}'
            f'{html.escape(str(s["label"]))}</span>'
            for s in signals
        )
        body_html = f'<div class="vg-cue-wrap">{pills}</div>'
    else:
        body_html = (
            f'<div style="font-size:0.84rem;color:{t["text_muted"]};line-height:1.5;">'
            "No explicit regex attack-vector keywords triggered; classification relies on TF-IDF n-grams and dense contextual semantics."
            "</div>"
        )
    _render_html(
        f"""
        <div class="vg-surface" style="height:100%;">
            <div class="vg-surface-head">
                <div class="vg-surface-title-wrap">
                    <span class="vg-icon-tile" style="background:{t['tile_rose_bg']};">
                        {_svg_icon("zap", t['tile_rose_fg'], 15)}
                    </span>
                    <h3>Detected Cybersecurity Risk Signals</h3>
                </div>
                <span class="vg-meta-pill">{len(signals)} / 15 Active</span>
            </div>
            {body_html}
            <div style="font-size:0.75rem;color:{t['text_muted']};margin-top:0.85rem;padding-top:0.65rem;border-top:1px solid {t['border']};">
                Extracted from 15 binary CVSS attack/impact patterns fused with 5 lexical density features (20 engineered domain signals).
            </div>
        </div>
        """
    )


def _render_lime_chart(lime_items: list[tuple[str, float]], pred_lbl: str, dark_mode: bool) -> None:
    fig_lime = go.Figure(
        go.Bar(
            x=[v for _, v in lime_items],
            y=[w for w, _ in lime_items],
            orientation="h",
            marker_color=[
                SEVERITY_COLORS[pred_lbl] if v >= 0 else ("#64748B" if not dark_mode else "#475569")
                for _, v in lime_items
            ],
            text=[f"{v:+.3f}" for _, v in lime_items],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig_lime.update_layout(
        title=f"Live LIME Local Perturbation Weights -> {pred_lbl}",
        xaxis_title="Perturbation Weight",
        yaxis_title="",
        margin=dict(l=10, r=42, t=40, b=30),
    )
    _apply_plotly_theme(fig_lime, dark_mode=dark_mode, height=320)
    st.plotly_chart(fig_lime, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------
def _render_overview_page(bench: dict[str, Any], dark_mode: bool) -> None:
    t = _theme_tokens(dark_mode)
    lb = bench["leaderboard"]
    best_auc = float(lb["roc_auc_macro"].max())
    best_f1 = float(lb["macro_f1"].max())
    best_acc = float(lb["accuracy"].max())
    adj_pct = float(bench["errors"]["adjacent_tier_error_share_pct"])

    circumference = 2.0 * 3.14159 * 26.0
    dash_offset = circumference * (1.0 - max(0.0, min(1.0, best_auc)))

    _render_html(
        f"""
        <div class="vg-hero">
            <div>
                <div class="vg-hero-eyebrow">
                    {_svg_icon("shield", t["hero_eyebrow_fg"], 13)}
                    CSE432 NLP &middot; NIST NVD 2025
                </div>
                <h1>VulnGuard NLP<br/><span class="vg-hero-accent">Explainable CVE Vulnerability Severity Triage</span></h1>
                <p class="vg-hero-sub">
                    An end-to-end multi-class cybersecurity NLP platform classifying 2025 NIST NVD
                    advisories across LOW, MEDIUM, HIGH, and CRITICAL CVSS v3.x tiers with real-time
                    LIME, SHAP, and Neural Attention explainability.
                </p>
                <div class="vg-hero-tags">
                    <span class="vg-hero-tag">{_svg_icon("database", t["hero_tag_icon"], 13)} 11,720 Unique 2025 CVEs</span>
                    <span class="vg-hero-tag">{_svg_icon("cpu", t["hero_tag_icon"], 13)} 10 Models &middot; 7 Families</span>
                    <span class="vg-hero-tag">{_svg_icon("layers", t["hero_tag_icon"], 13)} TF-IDF + 20 Cyber Cues</span>
                    <span class="vg-hero-tag">{_svg_icon("activity", t["hero_tag_icon"], 13)} LIME &middot; SHAP &middot; Attention</span>
                </div>
            </div>
            <div class="vg-hero-panel">
                <div class="vg-hero-panel-head">
                    <span class="vg-hero-panel-title">Held-Out Test Benchmark</span>
                    <span class="vg-mono" style="font-size:0.71rem;color:{t['hero_panel_model']};font-weight:600;">
                        Hybrid Ensemble
                    </span>
                </div>
                <div class="vg-hero-ring-row">
                    <svg width="70" height="70" viewBox="0 0 68 68" style="flex-shrink:0;">
                        <circle cx="34" cy="34" r="26" fill="none" stroke="{t['hero_ring_track']}" stroke-width="6"/>
                        <circle cx="34" cy="34" r="26" fill="none" stroke="{t['hero_ring_stroke']}" stroke-width="6"
                                stroke-linecap="round"
                                stroke-dasharray="{circumference:.2f}"
                                stroke-dashoffset="{dash_offset:.2f}"
                                transform="rotate(-90 34 34)"/>
                        <text x="34" y="38" text-anchor="middle" fill="{t['hero_panel_text']}" font-size="13" font-weight="800"
                              font-family="Poppins, Inter, sans-serif">{best_auc:.3f}</text>
                    </svg>
                    <div>
                        <div style="font-size:0.71rem;text-transform:uppercase;letter-spacing:0.06em;color:{t['hero_panel_title']};font-weight:700;">
                            Macro ROC-AUC (n = 1,758)
                        </div>
                        <div style="font-size:0.83rem;color:{t['hero_panel_sub']};margin-top:0.2rem;line-height:1.42;">
                            Peak multi-class discrimination across 5 fused model families on unseen 2025 NVD records.
                        </div>
                    </div>
                </div>
                <div class="vg-hero-mini-grid">
                    <div class="vg-hero-mini">
                        <div class="vg-hero-mini-lbl">Macro-F1</div>
                        <div class="vg-hero-mini-val">{best_f1:.3f}</div>
                    </div>
                    <div class="vg-hero-mini">
                        <div class="vg-hero-mini-lbl">Accuracy</div>
                        <div class="vg-hero-mini-val">{best_acc * 100:.1f}%</div>
                    </div>
                    <div class="vg-hero-mini">
                        <div class="vg-hero-mini-lbl">Adj-Tier</div>
                        <div class="vg-hero-mini-val">{adj_pct:.1f}%</div>
                    </div>
                </div>
            </div>
        </div>
        """
    )

    cta1, cta2, _ = st.columns([1.28, 1.28, 2.44], gap="small")
    with cta1:
        st.button(
            "Start Live Analysis",
            icon=":material/radar:",
            type="primary",
            width="stretch",
            key="hero_cta_analyze",
            on_click=_set_nav_page,
            args=("Analyze & Triage",),
        )
    with cta2:
        st.button(
            "Explore Benchmarks",
            icon=":material/monitoring:",
            type="secondary",
            width="stretch",
            key="hero_cta_bench",
            on_click=_set_nav_page,
            args=("Benchmarks",),
        )

    st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)
    st.markdown("### End-to-End Explainable NLP Pipeline")
    _render_html(
        """
        <div class="vg-flow-grid">
            <div class="vg-flow-step">
                <span class="vg-flow-num">01 &middot; INGEST</span>
                <div class="vg-flow-title">1. Ingest CVE Text</div>
                <div class="vg-flow-desc">Clean 2025 NIST NVD advisories, deduplicate exact reports, preserve security tokens, and apply WordNet lemmatization.</div>
            </div>
            <div class="vg-flow-step">
                <span class="vg-flow-num">02 &middot; FEATURES</span>
                <div class="vg-flow-title">2. Extract TF-IDF + 20 Cues</div>
                <div class="vg-flow-desc">Fuse up to 35,000 word/character TF-IDF n-grams with 20 engineered CVSS attack-vector and impact regex signals.</div>
            </div>
            <div class="vg-flow-step">
                <span class="vg-flow-num">03 &middot; INFERENCE</span>
                <div class="vg-flow-title">3. Multi-Family Inference</div>
                <div class="vg-flow-desc">Score across 7 live model families: Linear, Boosting, TextCNN, BiLSTM-Attention, Fine-Tuned BERT, and Hybrid Ensemble.</div>
            </div>
            <div class="vg-flow-step">
                <span class="vg-flow-num">04 &middot; EXPLAIN</span>
                <div class="vg-flow-title">4. LIME/SHAP/Attention XAI</div>
                <div class="vg-flow-desc">Surface real-time token log-odds, BiLSTM/BERT attention saliency, live LIME perturbations, and global TreeSHAP rankings.</div>
            </div>
        </div>
        """
    )

    col_l, col_r = st.columns(2, gap="medium")
    with col_l:
        _render_html(
            f"""
            <div class="vg-surface">
                <div class="vg-surface-head">
                    <div class="vg-surface-title-wrap">
                        <span class="vg-icon-tile" style="background:{t['tile_indigo_bg']};">
                            {_svg_icon("check", t['tile_indigo_fg'], 15)}
                        </span>
                        <h3>Operational SOC Triage Capabilities</h3>
                    </div>
                </div>
                <ul class="vg-list">
                    <li><strong>7 Switchable Live Models:</strong> Compare Hybrid Multi-Family Ensemble, Tuned Logistic Regression, Tuned LightGBM, Calibrated Linear SVM, Tuned TextCNN, BiLSTM-Attention, and Fine-Tuned BERT directly from the sidebar.</li>
                    <li><strong>Single &amp; Bulk CSV Scoring:</strong> Triage individual zero-day advisories in milliseconds or rank bulk SOC CSV queues automatically by critical probability.</li>
                    <li><strong>Architecture-Matched XAI:</strong> Automatically switches between BiLSTM additive self-attention, 12-head BERT [CLS] attention, exact log-odds attribution, and optional live LIME perturbations.</li>
                </ul>
            </div>
            """
        )
    with col_r:
        _render_html(
            f"""
            <div class="vg-surface">
                <div class="vg-surface-head">
                    <div class="vg-surface-title-wrap">
                        <span class="vg-icon-tile" style="background:{t['tile_emerald_bg']};">
                            {_svg_icon("shield", t['tile_emerald_fg'], 15)}
                        </span>
                        <h3>Rigorous Leakage-Free Evaluation</h3>
                    </div>
                </div>
                <ul class="vg-list">
                    <li><strong>2025 NVD Corpus Integrity:</strong> Filtered from 280,694 historical records to 11,720 unique, deduplicated 2025 CVSS v3.x advisories spanning 379 CWE categories.</li>
                    <li><strong>Stratified 70 / 15 / 15 Splits:</strong> Vectorizers, scalers, and Word2Vec embeddings are fitted strictly on the 8,204 training rows with zero validation or test leakage.</li>
                    <li><strong>Safe Ordinal Error Profile:</strong> 84.9% of held-out misclassifications fall within one adjacent severity tier (only 4.0% differ by more than one level).</li>
                </ul>
            </div>
            """
        )


# ---------------------------------------------------------------------------
# PAGE 2: ANALYZE & TRIAGE (SINGLE CVE + BATCH CSV)
# ---------------------------------------------------------------------------
def _render_analyze_page(
    selected_model: str,
    cb: dict[str, Any],
    dl: dict[str, Any],
    bert: dict[str, Any],
    bench: dict[str, Any],
    dark_mode: bool,
) -> None:
    t = _theme_tokens(dark_mode)
    _render_page_header(
        kicker="Interactive Vulnerability Intelligence · 7-Family Live Inference",
        title="Analyze & Triage Advisories",
        subtitle=(
            "Run single-advisory CVSS v3.x severity triage with instant risk-signal extraction, "
            "or process bulk CSV queues ranked by critical probability."
        ),
    )

    if "analyze_mode" not in st.session_state:
        st.session_state["analyze_mode"] = "Single CVE Analyzer"
    active_mode = str(st.session_state["analyze_mode"])

    c_mode, c_meta = st.columns([2.2, 2.8], vertical_alignment="center", gap="medium")
    with c_mode:
        with st.container(key="vg_mode_track"):
            m1, m2 = st.columns(2, gap="small")
            with m1:
                st.button(
                    "Single CVE Analyzer",
                    key="mode_btn_single",
                    type="primary" if active_mode == "Single CVE Analyzer" else "secondary",
                    width="stretch",
                    on_click=_set_analyze_mode,
                    args=("Single CVE Analyzer",),
                )
            with m2:
                st.button(
                    "Batch CSV Triage",
                    key="mode_btn_batch",
                    type="primary" if active_mode == "Batch CSV Triage" else "secondary",
                    width="stretch",
                    on_click=_set_analyze_mode,
                    args=("Batch CSV Triage",),
                )
    with c_meta:
        _render_html(
            f"""
            <div style="display:flex;justify-content:flex-end;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                <span class="vg-meta-pill">{_svg_icon("cpu", t["accent"], 13)} Active Model: {html.escape(selected_model)}</span>
                <span class="vg-meta-pill">Switch in Sidebar</span>
            </div>
            """
        )

    st.markdown('<div style="height:0.35rem;"></div>', unsafe_allow_html=True)

    if active_mode == "Single CVE Analyzer":
        res = _ensure_analysis_ready(selected_model, cb, dl, bert)

        st.markdown("#### Quick-Load Realistic 2025 CVE Presets")
        p_cols = st.columns(4, gap="small")
        for col_box, card in zip(p_cols, PRESET_CARDS):
            with col_box:
                _render_html(
                    f"""
                    <div class="vg-preset-card">
                        <div class="vg-preset-head">
                            <span class="vg-preset-title">
                                <span class="vg-preset-dot" style="background:{card['dot']};"></span>
                                {html.escape(card['short_title'])}
                            </span>
                            <span class="vg-mono" style="font-size:0.68rem;color:{t['text_muted']};font-weight:600;">
                                {html.escape(card['severity'])}
                            </span>
                        </div>
                        <div class="vg-preset-desc">{html.escape(card['summary'])}</div>
                    </div>
                    """
                )
                if st.button(card["title"], key=f"preset_{card['key']}", width="stretch"):
                    st.session_state["cve_input"] = card["text"]
                    st.session_state["active_preset_label"] = card["title"]
                    res = _run_analysis(
                        text=card["text"],
                        model_choice=selected_model,
                        cb=cb,
                        dl=dl,
                        bert=bert,
                        preset_label=card["title"],
                        compute_lime=bool(st.session_state.get("include_lime_toggle", False)),
                    )

        user_text = st.text_area(
            "Software Vulnerability / CVE Advisory Description",
            key="cve_input",
            height=105,
            placeholder="Paste a NIST NVD CVE description or security advisory text...",
        )

        a1, a2, a3 = st.columns([1.35, 1.55, 1.35], vertical_alignment="center", gap="small")
        with a1:
            run_clicked = st.button(
                "Run Severity Analysis",
                icon=":material/play_arrow:",
                type="primary",
                width="stretch",
                key="btn_run_analysis",
            )
        with a2:
            include_lime = st.toggle(
                "Include Live LIME Perturbation (~3s)",
                value=bool(st.session_state.get("include_lime_toggle", False)),
                key="include_lime_toggle",
            )
        with a3:
            st.button(
                "Open Full Result & XAI",
                icon=":material/analytics:",
                type="secondary",
                width="stretch",
                key="btn_goto_result",
                on_click=_set_nav_page,
                args=("Result & XAI",),
            )

        if run_clicked and user_text.strip():
            with st.spinner(
                "Running inference and live LIME perturbations..."
                if include_lime
                else "Running multi-family CVE severity inference..."
            ):
                res = _run_analysis(
                    text=user_text,
                    model_choice=selected_model,
                    cb=cb,
                    dl=dl,
                    bert=bert,
                    preset_label=str(st.session_state.get("active_preset_label", "Custom Advisory")),
                    compute_lime=include_lime,
                )
        elif not user_text.strip():
            st.warning("Enter a CVE description above or select one of the 2025 presets.")
            return

        st.markdown('<div style="height:0.35rem;"></div>', unsafe_allow_html=True)
        _render_result_hero(res, dark_mode=dark_mode, compact=True)

        left_col, right_col = st.columns([1.25, 1.0], gap="medium")
        with left_col:
            _render_prob_chart(res["probs"], dark_mode=dark_mode, height=225)
        with right_col:
            _render_signals_card(res, dark_mode=dark_mode)

        _render_html(
            f"""
            <div class="vg-surface">
                <div class="vg-surface-head">
                    <div class="vg-surface-title-wrap">
                        <span class="vg-icon-tile" style="background:{t['tile_indigo_bg']};">
                            {_svg_icon("activity", t['tile_indigo_fg'], 15)}
                        </span>
                        <h3>Inline Token-Level Attribution Preview</h3>
                    </div>
                    <span class="vg-meta-pill">{html.escape(str(res['xai_method']))}</span>
                </div>
                {render_highlighted_html(res['tok_scores'], res['pred_label'], dark_mode=dark_mode, signed=bool(res['is_signed']))}
            </div>
            """
        )

        if res.get("lime_items"):
            _render_lime_chart(res["lime_items"], res["pred_label"], dark_mode=dark_mode)

    else:
        # Batch CSV Triage Mode
        u1, u2 = st.columns([2.15, 1.15], gap="medium", vertical_alignment="center")
        with u1:
            uploaded = st.file_uploader(
                "Upload CVE CSV File (requires a `description`, `text`, or `cve_description` column)",
                type=["csv"],
                key="batch_csv_uploader",
            )
        with u2:
            use_sample = st.toggle(
                "Use Built-in 25 Held-Out 2025 Test CVEs",
                value=(uploaded is None),
                key="batch_use_sample_toggle",
            )
            st.caption(
                "In-memory SOC batch scoring sorts advisories by predicted tier and CRITICAL probability."
            )

        batch_df = None
        if uploaded is not None:
            try:
                batch_df = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Could not parse CSV file: {exc}")
                return
        elif use_sample:
            batch_df = bench["sample_test"].copy()

        if batch_df is None or len(batch_df) == 0:
            st.info("Upload a CSV file or enable the 25 held-out 2025 test CVEs sample to begin batch triage.")
            return

        desc_col = next(
            (c for c in batch_df.columns if c.lower() in ("description", "text", "cve_description")),
            None,
        )
        if desc_col is None:
            st.error("Uploaded CSV must include a `description`, `text`, or `cve_description` column.")
            return

        t0 = time.perf_counter()
        b_probs = predict_texts_single_model(
            batch_df[desc_col].astype(str).tolist(), selected_model, cb, dl, bert
        )
        b_ms = (time.perf_counter() - t0) * 1000.0
        b_preds = np.argmax(b_probs, axis=1)

        out_df = batch_df.copy()
        out_df["predicted_severity"] = [LABELS[i] for i in b_preds]
        out_df["confidence"] = np.round(np.max(b_probs, axis=1), 4)
        out_df["critical_prob"] = np.round(b_probs[:, 3], 4)
        out_df["_sort_key"] = b_preds
        out_df = out_df.sort_values(["_sort_key", "critical_prob"], ascending=[False, False]).drop(
            columns=["_sort_key"]
        )

        n_tot = len(out_df)
        n_crit = int((out_df["predicted_severity"] == "CRITICAL").sum())
        n_high = int((out_df["predicted_severity"] == "HIGH").sum())
        n_med = int((out_df["predicted_severity"] == "MEDIUM").sum())
        n_low = int((out_df["predicted_severity"] == "LOW").sum())

        _render_html(
            f"""
            <div class="vg-kpi-grid-5">
                <div class="vg-kpi-card">
                    <div class="vg-kpi-head">
                        <span class="vg-kpi-label">Total Triaged</span>
                        <span class="vg-icon-tile" style="background:{t['tile_indigo_bg']};">{_svg_icon("file", t['tile_indigo_fg'], 15)}</span>
                    </div>
                    <div class="vg-kpi-value">{n_tot}</div>
                    <div class="vg-kpi-sub">{b_ms:.0f} ms batch runtime</div>
                </div>
                <div class="vg-kpi-card">
                    <div class="vg-kpi-head">
                        <span class="vg-kpi-label">CRITICAL</span>
                        <span class="vg-icon-tile" style="background:{t['tile_rose_bg']};">{_svg_icon("alert", t['tile_rose_fg'], 15)}</span>
                    </div>
                    <div class="vg-kpi-value" style="color:#E11D48;">{n_crit}</div>
                    <div class="vg-kpi-sub">{(n_crit / n_tot * 100):.1f}% &middot; CVSS 9.0–10.0</div>
                </div>
                <div class="vg-kpi-card">
                    <div class="vg-kpi-head">
                        <span class="vg-kpi-label">HIGH</span>
                        <span class="vg-icon-tile" style="background:{t['tile_orange_bg']};">{_svg_icon("zap", t['tile_orange_fg'], 15)}</span>
                    </div>
                    <div class="vg-kpi-value" style="color:#EA580C;">{n_high}</div>
                    <div class="vg-kpi-sub">{(n_high / n_tot * 100):.1f}% &middot; CVSS 7.0–8.9</div>
                </div>
                <div class="vg-kpi-card">
                    <div class="vg-kpi-head">
                        <span class="vg-kpi-label">MEDIUM</span>
                        <span class="vg-icon-tile" style="background:{t['tile_amber_bg']};">{_svg_icon("shield", t['tile_amber_fg'], 15)}</span>
                    </div>
                    <div class="vg-kpi-value" style="color:#D97706;">{n_med}</div>
                    <div class="vg-kpi-sub">{(n_med / n_tot * 100):.1f}% &middot; CVSS 4.0–6.9</div>
                </div>
                <div class="vg-kpi-card">
                    <div class="vg-kpi-head">
                        <span class="vg-kpi-label">LOW</span>
                        <span class="vg-icon-tile" style="background:{t['tile_emerald_bg']};">{_svg_icon("check", t['tile_emerald_fg'], 15)}</span>
                    </div>
                    <div class="vg-kpi-value" style="color:#059669;">{n_low}</div>
                    <div class="vg-kpi-sub">{(n_low / n_tot * 100):.1f}% &middot; CVSS 0.1–3.9</div>
                </div>
            </div>
            """
        )

        ch_col, tbl_col = st.columns([1.0, 1.85], gap="medium")
        with ch_col:
            cnt_df = pd.DataFrame(
                {
                    "Severity": LABELS,
                    "Count": [n_low, n_med, n_high, n_crit],
                }
            )
            fig_pie = px.pie(
                cnt_df,
                names="Severity",
                values="Count",
                color="Severity",
                color_discrete_map=SEVERITY_COLORS,
                hole=0.52,
                title=f"Severity Distribution ({b_ms:.0f} ms)",
            )
            fig_pie.update_traces(
                textinfo="percent+label",
                textposition="inside",
                insidetextorientation="horizontal",
                marker=dict(line=dict(color="#111A31" if dark_mode else "#FFFFFF", width=2)),
            )
            fig_pie.update_layout(
                margin=dict(l=8, r=8, t=42, b=16),
                legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
                annotations=[
                    dict(
                        text=f"<b>{n_tot}</b><br>CVEs",
                        x=0.5,
                        y=0.5,
                        font=dict(
                            size=15,
                            family="Poppins, Inter, sans-serif",
                            color="#F8FAFC" if dark_mode else "#0F172A",
                        ),
                        showarrow=False,
                    )
                ],
            )
            _apply_plotly_theme(fig_pie, dark_mode=dark_mode, height=305)
            st.plotly_chart(fig_pie, width="stretch")

        with tbl_col:
            display_cols = [
                c
                for c in [
                    "cve_id",
                    "predicted_severity",
                    "confidence",
                    "critical_prob",
                    "severity",
                    "cvss_v3",
                    desc_col,
                ]
                if c in out_df.columns
            ]
            rename_map = {
                "cve_id": "CVE ID",
                "predicted_severity": "Predicted Tier",
                "confidence": "Confidence",
                "critical_prob": "P(CRITICAL)",
                "severity": "True Tier",
                "cvss_v3": "CVSS v3",
                desc_col: "Advisory Description",
            }
            st.dataframe(
                out_df[display_cols].rename(columns=rename_map),
                width="stretch",
                hide_index=True,
                height=318,
            )

        dl1, _ = st.columns([1.45, 3.55])
        with dl1:
            st.download_button(
                "Download Prioritized Triage Report (CSV)",
                icon=":material/download:",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="vulnguard_triaged_cves.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )


# ---------------------------------------------------------------------------
# PAGE 3: RESULT & XAI STUDIO
# ---------------------------------------------------------------------------
def _render_result_page(
    selected_model: str,
    cb: dict[str, Any],
    dl: dict[str, Any],
    bert: dict[str, Any],
    dark_mode: bool,
) -> None:
    t = _theme_tokens(dark_mode)
    _render_page_header(
        kicker="Severity Classification & Local / Global Explainability Studio",
        title="Prediction Result & XAI Attribution",
        subtitle=(
            "Inspect calibrated CVSS v3.x class probabilities, triggered attack-vector signals, "
            "word-level saliency or neural attention weights, and global SHAP/LIME artifacts."
        ),
    )

    res = _ensure_analysis_ready(selected_model, cb, dl, bert)

    # Compact Preset Switcher + Edit Link
    q_cols = st.columns([1.0, 1.0, 1.0, 1.0, 1.05], gap="small")
    for slot, card in zip(q_cols[:4], PRESET_CARDS):
        with slot:
            is_curr = res.get("text") == card["text"]
            if st.button(
                card["short_title"],
                key=f"res_preset_{card['key']}",
                type="primary" if is_curr else "secondary",
                width="stretch",
            ):
                st.session_state["cve_input"] = card["text"]
                st.session_state["active_preset_label"] = card["title"]
                res = _run_analysis(
                    text=card["text"],
                    model_choice=selected_model,
                    cb=cb,
                    dl=dl,
                    bert=bert,
                    preset_label=card["title"],
                    compute_lime=False,
                )
    with q_cols[4]:
        st.button(
            "Edit Custom CVE",
            icon=":material/edit:",
            key="res_edit_custom",
            type="secondary",
            width="stretch",
            on_click=_set_nav_page,
            args=("Analyze & Triage",),
        )

    st.markdown('<div style="height:0.3rem;"></div>', unsafe_allow_html=True)
    _render_result_hero(res, dark_mode=dark_mode, compact=False)

    col_prob, col_sig = st.columns([1.22, 1.0], gap="medium")
    with col_prob:
        _render_prob_chart(res["probs"], dark_mode=dark_mode, height=212)
    with col_sig:
        _render_signals_card(res, dark_mode=dark_mode)

    # Word-Level Attribution / Neural Attention Card
    legend_extra = (
        '<span class="vg-cue-pill">Indigo = Mitigating term</span>'
        if res.get("is_signed", True)
        else '<span class="vg-cue-pill">Higher intensity = Higher attention weight</span>'
    )
    _render_html(
        f"""
        <div class="vg-surface">
            <div class="vg-surface-head">
                <div class="vg-surface-title-wrap">
                    <span class="vg-icon-tile" style="background:{t['tile_indigo_bg']};">
                        {_svg_icon("activity", t['tile_indigo_fg'], 15)}
                    </span>
                    <h3>Word-Level Attribution &amp; Neural Attention Highlight</h3>
                </div>
                <div style="display:flex;flex-wrap:wrap;gap:0.4rem;align-items:center;">
                    <span class="vg-meta-pill">{html.escape(str(res['xai_method']))}</span>
                    {legend_extra}
                </div>
            </div>
            {render_highlighted_html(res['tok_scores'], res['pred_label'], dark_mode=dark_mode, signed=bool(res['is_signed']))}
        </div>
        """
    )

    # Optional Live LIME Local Perturbation
    l_c1, l_c2 = st.columns([1.5, 3.5], vertical_alignment="center")
    with l_c1:
        run_lime_here = st.button(
            "Run Live LIME Perturbation (~3s)",
            icon=":material/science:",
            type="secondary",
            width="stretch",
            key="res_run_lime_btn",
        )
    with l_c2:
        st.caption(
            f"Model-agnostic local surrogate (400 perturbations) for `{selected_model}` predicting `{res['pred_label']}`."
        )

    if run_lime_here:
        with st.spinner("Computing 400 LIME local perturbations..."):
            res = _run_analysis(
                text=str(res["text"]),
                model_choice=selected_model,
                cb=cb,
                dl=dl,
                bert=bert,
                preset_label=str(res.get("preset_label", "Custom Advisory")),
                compute_lime=True,
            )

    if res.get("lime_items"):
        _render_lime_chart(res["lime_items"], res["pred_label"], dark_mode=dark_mode)

    # Expandable Global XAI Gallery (xai_01 - xai_05)
    with st.expander(
        "Global Explainable AI Artifact Gallery (LIME · LinearSHAP · TreeSHAP · Neural Attention)",
        expanded=False,
    ):
        g1, g2 = st.columns(2, gap="medium")
        for col_slot, fname, cap in (
            (g1, "xai_03_shap_domain_features.png", "XAI-03 — TreeSHAP Importance on 20 Engineered Cybersecurity Domain Features"),
            (g2, "xai_02_shap_global_tfidf.png", "XAI-02 — Global LinearSHAP Top Discriminative TF-IDF Tokens"),
        ):
            p = FIGURES_DIR / fname
            if p.is_file():
                col_slot.image(str(p), caption=cap, width="stretch")

        g3, g4 = st.columns(2, gap="medium")
        for col_slot, fname, cap in (
            (g3, "xai_04_attention_saliency.png", "XAI-04 — Neural Attention Saliency (BiLSTM & Fine-Tuned BERT)"),
            (g4, "xai_01_lime_case_studies.png", "XAI-01 — LIME Multi-Class Case Studies Across All 4 CVSS Severity Tiers"),
        ):
            p = FIGURES_DIR / fname
            if p.is_file():
                col_slot.image(str(p), caption=cap, width="stretch")

        p5 = FIGURES_DIR / "xai_05_top_discriminative_terms.png"
        if p5.is_file():
            st.image(
                str(p5),
                caption="XAI-05 — Class-Conditional Top Discriminative Cybersecurity Vocabulary",
                width="stretch",
            )


# ---------------------------------------------------------------------------
# PAGE 4: MODEL BENCHMARKS & TUNING LAB
# ---------------------------------------------------------------------------
def _render_benchmarks_page(bench: dict[str, Any], dark_mode: bool) -> None:
    t = _theme_tokens(dark_mode)
    lb = bench["leaderboard"]
    best_single = lb.iloc[0]
    best_auc = float(lb["roc_auc_macro"].max())
    best_acc = float(lb["accuracy"].max())
    adj_pct = float(bench["errors"]["adjacent_tier_error_share_pct"])

    _render_page_header(
        kicker="Held-Out Test Evaluation · n = 1,758 Unseen 2025 NVD CVEs",
        title="Model Benchmarks & Tuning Lab",
        subtitle=(
            "Standardized evaluation across 10 NLP architectures and a 5-family Hybrid Meta-Ensemble "
            "spanning Probabilistic, Linear, Tree, Ensemble, CNN, RNN, and Transformer families."
        ),
    )

    _render_html(
        f"""
        <div class="vg-kpi-grid">
            <div class="vg-kpi-card">
                <div class="vg-kpi-head">
                    <span class="vg-kpi-label">Best Single Macro-F1</span>
                    <span class="vg-icon-tile" style="background:{t['tile_indigo_bg']};">{_svg_icon("target", t['tile_indigo_fg'], 15)}</span>
                </div>
                <div class="vg-kpi-value">{float(best_single['macro_f1']):.4f}</div>
                <div class="vg-kpi-sub">{html.escape(str(best_single['model_name']))}</div>
            </div>
            <div class="vg-kpi-card">
                <div class="vg-kpi-head">
                    <span class="vg-kpi-label">Peak Macro ROC-AUC</span>
                    <span class="vg-icon-tile" style="background:{t['tile_emerald_bg']};">{_svg_icon("benchmarks", t['tile_emerald_fg'], 15)}</span>
                </div>
                <div class="vg-kpi-value">{best_auc:.4f}</div>
                <div class="vg-kpi-sub">Hybrid Multi-Family Ensemble</div>
            </div>
            <div class="vg-kpi-card">
                <div class="vg-kpi-head">
                    <span class="vg-kpi-label">Top Test Accuracy</span>
                    <span class="vg-icon-tile" style="background:{t['tile_teal_bg']};">{_svg_icon("check", t['tile_teal_fg'], 15)}</span>
                </div>
                <div class="vg-kpi-value">{best_acc * 100:.2f}%</div>
                <div class="vg-kpi-sub">Tuned RF &amp; Hybrid Ensemble</div>
            </div>
            <div class="vg-kpi-card">
                <div class="vg-kpi-head">
                    <span class="vg-kpi-label">Adjacent-Tier Errors</span>
                    <span class="vg-icon-tile" style="background:{t['tile_amber_bg']};">{_svg_icon("shield", t['tile_amber_fg'], 15)}</span>
                </div>
                <div class="vg-kpi-value">{adj_pct:.1f}%</div>
                <div class="vg-kpi-sub">Only 4.0% differ by &gt;1 tier</div>
            </div>
        </div>
        """
    )

    lb_sorted = lb.sort_values("macro_f1", ascending=True)
    fig_lb = go.Figure()
    fig_lb.add_trace(
        go.Bar(
            y=lb_sorted["model_name"],
            x=lb_sorted["macro_f1"],
            name="Macro-F1",
            orientation="h",
            marker_color="#4F46E5",
        )
    )
    fig_lb.add_trace(
        go.Bar(
            y=lb_sorted["model_name"],
            x=lb_sorted["weighted_f1"],
            name="Weighted-F1",
            orientation="h",
            marker_color="#0EA5E9",
        )
    )
    fig_lb.add_trace(
        go.Bar(
            y=lb_sorted["model_name"],
            x=lb_sorted["roc_auc_macro"],
            name="Macro ROC-AUC",
            orientation="h",
            marker_color="#10B981",
        )
    )
    fig_lb.update_layout(
        title="Held-Out Test Comparison — All 10 Models + Hybrid Meta-Ensemble",
        barmode="group",
        xaxis=dict(range=[0.45, 0.96], title="Held-Out Test Score"),
        yaxis=dict(title=""),
        margin=dict(l=10, r=20, t=48, b=34),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    _apply_plotly_theme(fig_lb, dark_mode=dark_mode, height=372)
    st.plotly_chart(fig_lb, width="stretch")

    st.markdown("#### Master Benchmark Leaderboard (n = 1,758)")
    lb_display = lb[
        [
            "model_name",
            "family",
            "tuned",
            "accuracy",
            "macro_f1",
            "weighted_f1",
            "roc_auc_macro",
            "f1_LOW",
            "f1_MEDIUM",
            "f1_HIGH",
            "f1_CRITICAL",
            "inference_ms_per_sample",
        ]
    ].rename(
        columns={
            "model_name": "Model",
            "family": "Architecture Family",
            "tuned": "Tuned",
            "accuracy": "Accuracy",
            "macro_f1": "Macro-F1",
            "weighted_f1": "Weighted-F1",
            "roc_auc_macro": "ROC-AUC",
            "f1_LOW": "F1 LOW",
            "f1_MEDIUM": "F1 MED",
            "f1_HIGH": "F1 HIGH",
            "f1_CRITICAL": "F1 CRIT",
            "inference_ms_per_sample": "ms / CVE",
        }
    )
    st.dataframe(lb_display, width="stretch", hide_index=True)

    st.markdown("#### Hyperparameter Tuning & Diagnostic Visuals")
    diag_view = st.radio(
        "Diagnostic Artifact Group",
        options=[
            "Tuning Before / After",
            "Confusion Matrices",
            "Multi-Class ROC Curves",
            "Per-Class F1 Heatmap & Latency",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="bench_diag_radio",
    )

    if diag_view == "Tuning Before / After":
        c1, c2 = st.columns(2, gap="medium")
        p1 = FIGURES_DIR / "tune_01_before_after_comparison.png"
        p2 = FIGURES_DIR / "tune_02_optuna_history.png"
        if p1.is_file():
            c1.image(str(p1), caption="Before vs. After Hyperparameter Optimization Across 4 Families", width="stretch")
        if p2.is_file():
            c2.image(str(p2), caption="Optuna Bayesian Tuning Convergence History (LightGBM & TextCNN)", width="stretch")
    elif diag_view == "Confusion Matrices":
        p = FIGURES_DIR / "eval_02_confusion_matrices.png"
        if p.is_file():
            st.image(str(p), caption="Normalized Confusion Matrices Across Four Representative Model Families", width="stretch")
    elif diag_view == "Multi-Class ROC Curves":
        p = FIGURES_DIR / "eval_03_roc_curves_multiclass.png"
        if p.is_file():
            st.image(str(p), caption="One-vs-Rest Multi-Class ROC-AUC Curves (Held-Out Test Set, n = 1,758)", width="stretch")
    else:
        c1, c2 = st.columns(2, gap="medium")
        p1 = FIGURES_DIR / "eval_04_per_class_f1_heatmap.png"
        p2 = FIGURES_DIR / "eval_05_accuracy_vs_latency.png"
        if p1.is_file():
            c1.image(str(p1), caption="Per-Class F1-Score Heatmap Across All Evaluated Architectures", width="stretch")
        if p2.is_file():
            c2.image(str(p2), caption="Macro-F1 Performance vs. CPU Inference Latency Pareto Trade-Off", width="stretch")


# ---------------------------------------------------------------------------
# PAGE 5: DATASET, EDA & RESEARCH TEAM
# ---------------------------------------------------------------------------
def _render_team_page(bench: dict[str, Any], dark_mode: bool) -> None:
    t = _theme_tokens(dark_mode)
    ds = bench["dataset"]
    ab = bench["ablation"]
    split_sizes = ab.get("split_sizes", {"train": 8204, "val": 1758, "test": 1758})
    cls_pct = ds.get(
        "filtered_class_percentages",
        {"LOW": 3.67, "MEDIUM": 45.02, "HIGH": 37.41, "CRITICAL": 13.90},
    )

    _render_page_header(
        kicker="NIST NVD 2025 Provenance, EDA Gallery & Academic Team",
        title="Dataset, EDA & Project Team",
        subtitle=(
            "Course supervision details, 5-member DIU CSE432 research team, 2025 NVD corpus statistics, "
            "exploratory data analysis figures, and error auditing."
        ),
    )

    logo_b64 = _load_logo_b64(str(DIU_LOGO_PATH))
    logo_html = (
        f'<img src="data:image/png;base64,{logo_b64}" alt="DIU Logo" '
        'style="width:44px;height:44px;object-fit:contain;border-radius:10px;background:#FFFFFF;padding:4px;border:1px solid #E2E8F0;flex-shrink:0;"/>'
        if logo_b64
        else f'<span class="vg-icon-tile" style="background:{t["tile_indigo_bg"]};width:42px;height:42px;">{_svg_icon("grad", t["tile_indigo_fg"], 20)}</span>'
    )

    col_course, col_data = st.columns(2, gap="medium")
    with col_course:
        _render_html(
            f"""
            <div class="vg-surface" style="height:100%;">
                <div class="vg-surface-head">
                    <div class="vg-surface-title-wrap">
                        {logo_html}
                        <div>
                            <h3 style="margin:0;">Course &amp; Academic Supervision</h3>
                            <div style="font-size:0.75rem;color:{t['accent']};font-weight:600;margin-top:0.1rem;">
                                {html.escape(UNIVERSITY_NAME)}
                            </div>
                        </div>
                    </div>
                    <span class="vg-status-pill"><span class="vg-dot"></span>{html.escape(SEMESTER_LABEL)}</span>
                </div>
                <ul class="vg-list">
                    <li><strong>University:</strong> {html.escape(UNIVERSITY_NAME)}</li>
                    <li><strong>Department:</strong> {html.escape(DEPARTMENT_NAME)}</li>
                    <li><strong>Course:</strong> <code>{html.escape(COURSE_CODE)}</code></li>
                    <li><strong>Supervised By:</strong> <strong>{html.escape(INSTRUCTOR_NAME)}</strong> — {html.escape(INSTRUCTOR_DESIGNATION)}</li>
                    <li><strong>Repository:</strong> <a href="{html.escape(REPO_URL)}" target="_blank" style="color:{t['accent']};text-decoration:none;font-weight:600;">{html.escape(REPO_URL)}</a></li>
                </ul>
            </div>
            """
        )

    with col_data:
        _render_html(
            f"""
            <div class="vg-surface" style="height:100%;">
                <div class="vg-surface-head">
                    <div class="vg-surface-title-wrap">
                        <span class="vg-icon-tile" style="background:{t['tile_teal_bg']};">
                            {_svg_icon("database", t['tile_teal_fg'], 15)}
                        </span>
                        <h3>NIST NVD 2025 Dataset Card</h3>
                    </div>
                    <span class="vg-meta-pill">11,720 Unique CVEs</span>
                </div>
                <ul class="vg-list">
                    <li><strong>Source Corpus:</strong> <a href="{html.escape(HF_DATASET_URL)}" target="_blank" style="color:{t['accent']};text-decoration:none;font-weight:600;"><code>{html.escape(HF_DATASET_ID)}</code></a></li>
                    <li><strong>Filtering Pipeline:</strong> <code>{ds.get('raw_total_rows', 280694):,}</code> total NVD records &rarr; <code>{ds.get('filtered_rows', 12137):,}</code> 2025 CVSS v3.x &rarr; <code>{ab.get('final_unique_rows', 11720):,}</code> deduplicated rows.</li>
                    <li><strong>Taxonomy &amp; Imbalance:</strong> <code>{ds.get('unique_cwe_count', 379)}</code> unique CWE classes; <code>{ds.get('imbalance_ratio', 12.25):.2f}x</code> class imbalance ratio (MEDIUM vs. LOW).</li>
                    <li><strong>Stratified Splits:</strong> 70% Train (<code>{split_sizes['train']:,}</code>) / 15% Val (<code>{split_sizes['val']:,}</code>) / 15% Test (<code>{split_sizes['test']:,}</code>), Seed <code>42</code>.</li>
                </ul>
            </div>
            """
        )

    st.markdown("#### Research Team — CSE432 Natural Language Processing (DIU)")
    cards_html = "".join(
        (
            '<div class="vg-member-card">'
            f'<div class="vg-avatar">{html.escape(m["initials"])}</div>'
            f'<div class="vg-member-name">{html.escape(m["name"])}</div>'
            f'<div class="vg-member-id">{html.escape(m["student_id"])}</div>'
            f'<div class="vg-member-role">{html.escape(m["role"])}</div>'
            "</div>"
        )
        for m in TEAM_MEMBERS
    )
    _render_html(f'<div class="vg-team-grid">{cards_html}</div>')

    # Class & Partition Distribution Bars
    b1, b2 = st.columns(2, gap="medium")
    with b1:
        _render_html(
            f"""
            <div class="vg-surface">
                <div class="vg-kpi-label">CVSS v3.x Class Distribution (2025 NVD Corpus)</div>
                <div class="vg-bar-track">
                    <div style="width:{cls_pct['LOW']}%;background:{SEVERITY_COLORS['LOW']};"></div>
                    <div style="width:{cls_pct['MEDIUM']}%;background:{SEVERITY_COLORS['MEDIUM']};"></div>
                    <div style="width:{cls_pct['HIGH']}%;background:{SEVERITY_COLORS['HIGH']};"></div>
                    <div style="width:{cls_pct['CRITICAL']}%;background:{SEVERITY_COLORS['CRITICAL']};"></div>
                </div>
                <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;font-size:0.75rem;color:{t['text_sec']};font-weight:600;">
                    <span>LOW: {cls_pct['LOW']:.1f}%</span>
                    <span>MEDIUM: {cls_pct['MEDIUM']:.1f}%</span>
                    <span>HIGH: {cls_pct['HIGH']:.1f}%</span>
                    <span>CRITICAL: {cls_pct['CRITICAL']:.1f}%</span>
                </div>
            </div>
            """
        )
    with b2:
        _render_html(
            f"""
            <div class="vg-surface">
                <div class="vg-kpi-label">Leakage-Free Stratified Partition (11,720 Unique CVEs)</div>
                <div class="vg-bar-track">
                    <div style="width:70%;background:#4F46E5;"></div>
                    <div style="width:15%;background:#0EA5E9;"></div>
                    <div style="width:15%;background:#10B981;"></div>
                </div>
                <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;font-size:0.75rem;color:{t['text_sec']};font-weight:600;">
                    <span>Train (70%): {split_sizes['train']:,}</span>
                    <span>Validation (15%): {split_sizes['val']:,}</span>
                    <span>Held-Out Test (15%): {split_sizes['test']:,}</span>
                </div>
            </div>
            """
        )

    st.markdown("#### Exploratory Data Analysis, Feature Engineering & Error Audit")
    eda_section = st.radio(
        "EDA Visual Group",
        options=[
            "Class & Length Distributions (EDA 01–02)",
            "Wordclouds, N-Grams & Vocabulary (EDA 03–05)",
            "Co-Occurrence & CWE Severity Heatmap (EDA 06–07)",
            "Imbalance, Feature Ablation & Error Analysis",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="team_eda_radio",
    )

    if eda_section == "Class & Length Distributions (EDA 01–02)":
        c1, c2 = st.columns(2, gap="medium")
        for col_slot, fname, cap in (
            (c1, "eda_01_class_distribution.png", "EDA-01 — CVSS v3.x Severity Class Distribution (2025 NVD)"),
            (c2, "eda_02_text_length_distribution.png", "EDA-02 — Advisory Token & Character Length Distributions by Tier"),
        ):
            p = FIGURES_DIR / fname
            if p.is_file():
                col_slot.image(str(p), caption=cap, width="stretch")
    elif eda_section == "Wordclouds, N-Grams & Vocabulary (EDA 03–05)":
        c1, c2 = st.columns(2, gap="medium")
        for col_slot, fname, cap in (
            (c1, "eda_03_wordclouds_by_severity.png", "EDA-03 — Severity-Stratified Cybersecurity Word Clouds"),
            (c2, "eda_04_top_ngrams.png", "EDA-04 — Top Unigrams & Bigrams Across Vulnerability Advisories"),
        ):
            p = FIGURES_DIR / fname
            if p.is_file():
                col_slot.image(str(p), caption=cap, width="stretch")
        p5 = FIGURES_DIR / "eda_05_stopwords_and_vocab.png"
        if p5.is_file():
            st.image(str(p5), caption="EDA-05 — Stopword Profile & Corpus Vocabulary Richness", width="stretch")
    elif eda_section == "Co-Occurrence & CWE Severity Heatmap (EDA 06–07)":
        c1, c2 = st.columns(2, gap="medium")
        for col_slot, fname, cap in (
            (c1, "eda_06_cooccurrence_network.png", "EDA-06 — Vulnerability Keyword Co-Occurrence Network"),
            (c2, "eda_07_cwe_severity_heatmap.png", "EDA-07 — Top CWE Categories vs. CVSS Severity Distribution Heatmap"),
        ):
            p = FIGURES_DIR / fname
            if p.is_file():
                col_slot.image(str(p), caption=cap, width="stretch")
    else:
        c1, c2 = st.columns(2, gap="medium")
        for col_slot, fname, cap in (
            (c1, "pre_01_imbalance_comparison.png", "PRE-01 — Class Imbalance Mitigation Study (Weighted vs. Oversampled)"),
            (c2, "fe_01_ablation_study.png", "FE-01 — Feature Engineering Ablation (BoW vs. TF-IDF vs. TF-IDF + 20 Cyber Cues)"),
        ):
            p = FIGURES_DIR / fname
            if p.is_file():
                col_slot.image(str(p), caption=cap, width="stretch")

        st.markdown("##### Representative Boundary Misclassifications (Error Analysis)")
        err_df = pd.DataFrame(bench["errors"]["representative_misclassified_cves"]).rename(
            columns={
                "cve_id": "CVE ID",
                "cwe_id": "CWE",
                "cvss_v3": "CVSS v3",
                "true_severity": "True Tier",
                "predicted_severity": "Predicted Tier",
                "confidence": "Confidence",
                "description_snippet": "Advisory Snippet",
            }
        )
        st.dataframe(err_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# MAIN APPLICATION ENTRYPOINT
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="VulnGuard NLP — Explainable CVE Severity Intelligence",
        page_icon=":material/security:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    if "ui_dark_mode" not in st.session_state:
        st.session_state["ui_dark_mode"] = False
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Overview"

    # Sync URL query params (?view=overview|analyze|result|benchmarks|team & ?mode=single|batch)
    qp_view = str(st.query_params.get("view", "")).strip().lower()
    if qp_view and qp_view != st.session_state.get("_synced_qp_view"):
        if qp_view in SLUG_TO_PAGE:
            st.session_state["nav_page"] = SLUG_TO_PAGE[qp_view]
            if qp_view == "batch":
                st.session_state["analyze_mode"] = "Batch CSV Triage"
        st.session_state["_synced_qp_view"] = qp_view

    qp_mode = str(st.query_params.get("mode", "")).strip().lower()
    if qp_mode and qp_mode != st.session_state.get("_synced_qp_mode"):
        if qp_mode == "batch":
            st.session_state["analyze_mode"] = "Batch CSV Triage"
        elif qp_mode == "single":
            st.session_state["analyze_mode"] = "Single CVE Analyzer"
        st.session_state["_synced_qp_mode"] = qp_mode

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

    if "selected_model" not in st.session_state or st.session_state["selected_model"] not in available_models:
        st.session_state["selected_model"] = available_models[0]

    with st.sidebar:
        _render_html(
            f"""
            <div class="vg-brand">
                <div class="vg-brand-logo">{_brand_logo_svg(20)}</div>
                <div>
                    <div class="vg-brand-title">VulnGuard NLP</div>
                    <div class="vg-brand-sub">CSE432 &middot; DIU &middot; NVD 2025</div>
                </div>
            </div>
            <div class="vg-nav-section-label">Workspace</div>
            """
        )
        selected_page = st.radio(
            "Navigation",
            options=list(NAV_PAGES),
            key="nav_page",
            label_visibility="collapsed",
        )

        st.markdown('<div class="vg-nav-section-label">Active Classification Model</div>', unsafe_allow_html=True)
        selected_model = st.selectbox(
            "Active Classification Model",
            options=available_models,
            key="selected_model",
            label_visibility="collapsed",
        )

        st.markdown('<div class="vg-nav-section-label">Appearance</div>', unsafe_allow_html=True)
        dark_mode = st.toggle("Dark Mode", key="ui_dark_mode")

        _render_html(
            f"""
            <div class="vg-nav-section-label">System Integrity</div>
            <div class="vg-side-card">
                <div class="vg-side-card-head">
                    <span class="vg-side-card-title">Corpus &amp; Models</span>
                    <span class="vg-status-pill"><span class="vg-dot"></span>VERIFIED</span>
                </div>
                <div class="vg-kv-row">
                    <span class="vg-kv-label">NVD 2025 Corpus</span>
                    <span class="vg-kv-val">11,720 CVEs</span>
                </div>
                <div class="vg-kv-row">
                    <span class="vg-kv-label">Benchmarked</span>
                    <span class="vg-kv-val">10 Models / 7 Fam.</span>
                </div>
                <div class="vg-kv-row">
                    <span class="vg-kv-label">Peak ROC-AUC</span>
                    <span class="vg-kv-val">0.9029</span>
                </div>
                <div class="vg-kv-row">
                    <span class="vg-kv-label">Avg Latency</span>
                    <span class="vg-kv-val">~51 ms</span>
                </div>
                <div class="vg-kv-row">
                    <span class="vg-kv-label">XAI Stack</span>
                    <span class="vg-kv-val">LIME / SHAP / Attn</span>
                </div>
            </div>
            <div class="vg-side-foot">
                <strong>CSE432 NLP Prototype:</strong> Automated CVSS v3.x triage benchmark built at
                Daffodil International University. Always validate critical advisories with SOC review.
            </div>
            """
        )

    _inject_styles(dark_mode)
    _render_top_navbar(selected_page, dark_mode)

    if selected_page == "Overview":
        _render_overview_page(bench, dark_mode)
    elif selected_page == "Analyze & Triage":
        _render_analyze_page(selected_model, cb, dl, bert, bench, dark_mode)
    elif selected_page == "Result & XAI":
        _render_result_page(selected_model, cb, dl, bert, dark_mode)
    elif selected_page == "Benchmarks":
        _render_benchmarks_page(bench, dark_mode)
    else:
        _render_team_page(bench, dark_mode)


if __name__ == "__main__":
    main()
