"""Phase 7: Explainable AI (XAI) & Model Interpretation.

Implements 4 complementary XAI techniques on our trained models & held-out Test CVEs:
  1. LIME (LimeTextExplainer)             -> 4 interactive HTMLs + xai_01_lime_case_studies.png
  2. LinearSHAP (Global TF-IDF N-Grams)   -> xai_02_shap_global_tfidf.png
  3. TreeSHAP (20 Domain Features, LGBM)  -> xai_03_shap_domain_features.png
  4. BiLSTM & Fine-Tuned BERT Attention   -> xai_04_attention_saliency.png
  5. Class-Wise Discriminative N-Grams    -> xai_05_top_discriminative_terms.png
"""

from __future__ import annotations

import json
import warnings

from src.config import (
    CPU_TORCH_THREADS,
    FIGURES_DIR,
    LABELS,
    MAX_SEQ_LEN,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    SEVERITY_COLORS,
    SPLITS_DIR,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    XAI_DIR,
    ensure_directories,
)
from src.dl_models import BiLSTMAttention, UNK_IDX, load_word2vec_embedding_matrix
from src.text_utils import (
    DOMAIN_FEATURE_NAMES,
    CyberDomainFeatureExtractor,
    preprocess_lemmatize,
)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
from lime.lime_text import LimeTextExplainer
from scipy.sparse import csr_matrix, hstack
from transformers import AutoModelForSequenceClassification, AutoTokenizer

warnings.filterwarnings("ignore")
torch.set_num_threads(CPU_TORCH_THREADS)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
})


def make_lr_predict_proba_fn(lr_model, lr_tfidf, dom_ext, dom_scaler):
    """End-to-end raw-text -> probability wrapper for LIME & Streamlit live XAI."""
    def predict_fn(raw_texts: list[str]) -> np.ndarray:
        lemmas = [preprocess_lemmatize(t) for t in raw_texts]
        X_txt = lr_tfidf.transform(lemmas)
        X_dom = dom_scaler.transform(dom_ext.transform(raw_texts)) * 0.25
        X_hyb = hstack([X_txt, csr_matrix(X_dom)]).tocsr()
        return lr_model.predict_proba(X_hyb)
    return predict_fn


def select_representative_cves(test_df: pd.DataFrame, probs: np.ndarray) -> dict[str, dict]:
    """Select one crisp, high-confidence, correctly classified, concise CVE per severity class."""
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    chosen: dict[str, dict] = {}

    for cls_idx, lbl in enumerate(LABELS):
        mask = (test_df["label"].to_numpy() == cls_idx) & (preds == cls_idx)
        cand = test_df[mask].copy()
        cand["conf"] = confs[mask]
        cand["wlen"] = cand["description"].astype(str).str.split().str.len()
        # Prefer informative, clean length (20-55 words) with high confidence so saliency maps read beautifully
        nice = cand[(cand["wlen"] >= 18) & (cand["wlen"] <= 55)].sort_values("conf", ascending=False)
        if len(nice) == 0:
            nice = cand.sort_values("conf", ascending=False)
        row = nice.iloc[0]
        chosen[lbl] = {
            "cve_id": str(row["cve_id"]),
            "cwe_id": str(row["cwe_id"]),
            "cvss_v3": float(row["cvss_v3"]),
            "true_severity": lbl,
            "confidence": round(float(row["conf"]), 4),
            "description": str(row["description"]),
            "lemma_text": str(row["lemma_text"]),
        }
    return chosen


def run_lime_explanations(chosen: dict[str, dict], predict_fn) -> dict:
    print("[Phase 7 - 1/5] Generating LIME local text explanations for all 4 severity tiers...", flush=True)
    explainer = LimeTextExplainer(class_names=LABELS, random_state=SEED)
    lime_summary = {}

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))
    for ax, lbl in zip(axes.ravel(), LABELS):
        cls_idx = LABELS.index(lbl)
        item = chosen[lbl]
        exp = explainer.explain_instance(
            item["description"],
            predict_fn,
            labels=(cls_idx,),
            num_features=10,
            num_samples=700,
        )
        html_path = XAI_DIR / f"lime_{lbl.lower()}.html"
        exp.save_to_file(str(html_path))

        weights = exp.as_list(label=cls_idx)
        lime_summary[lbl] = {
            "cve_id": item["cve_id"],
            "cwe_id": item["cwe_id"],
            "cvss_v3": item["cvss_v3"],
            "confidence": item["confidence"],
            "description": item["description"],
            "html_file": str(html_path.relative_to(XAI_DIR.parent.parent)),
            "top_features": [{"word": w, "weight": round(float(v), 4)} for w, v in weights],
        }

        words = [w for w, _ in weights][::-1]
        vals = [v for _, v in weights][::-1]
        colors = [SEVERITY_COLORS[lbl] if v >= 0 else "#95A5A6" for v in vals]
        ax.barh(words, vals, color=colors, edgecolor="#222222", linewidth=0.6)
        ax.axvline(0, color="#111827", linewidth=1.0)
        for idx, v in enumerate(vals):
            offset = 0.004 if v >= 0 else -0.004
            ha = "left" if v >= 0 else "right"
            ax.text(v + offset, idx, f"{v:+.3f}", va="center", ha=ha, fontsize=8.3, fontweight="bold")
        max_abs = max(abs(v) for v in vals) if vals else 0.1
        ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)
        ax.set_title(
            f"{lbl} Case: {item['cve_id']} (CVSS {item['cvss_v3']}, {item['cwe_id']}, Conf={item['confidence']:.1%})",
            fontsize=10.8,
            color="#111827",
        )
        ax.set_xlabel(f"LIME Local Attribution Weight (Positive -> Supports {lbl})")
        ax.grid(axis="y", visible=False)

    fig.suptitle("LIME Local Word-Level Explanations Across All Four CVSS Severity Classes", fontsize=14.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(FIGURES_DIR / "xai_01_lime_case_studies.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved -> outputs/figures/xai_01_lime_case_studies.png & outputs/xai/lime_*.html", flush=True)
    return lime_summary


def run_linear_shap_global(lr_model, lr_tfidf, X_tr_lr, X_te_lr) -> list[dict]:
    print("[Phase 7 - 2/5] Computing Global LinearSHAP across TF-IDF n-grams & domain features...", flush=True)
    rng = np.random.default_rng(SEED)
    bg_idx = rng.choice(X_tr_lr.shape[0], size=200, replace=False)
    eval_idx = rng.choice(X_te_lr.shape[0], size=400, replace=False)

    explainer = shap.LinearExplainer(lr_model, X_tr_lr[bg_idx], feature_perturbation="interventional")
    shap_vals = explainer.shap_values(X_te_lr[eval_idx])

    # Handle both [n_samples, n_features, n_classes] (SHAP >=0.45) and list of 4 arrays
    if isinstance(shap_vals, list):
        arr = np.stack(shap_vals, axis=-1)  # [N, F, 4]
    else:
        arr = np.asarray(shap_vals)  # [N, F, 4]

    mean_abs = np.mean(np.abs(arr), axis=0)  # [F, 4]
    total_imp = mean_abs.sum(axis=1)

    feat_names = list(lr_tfidf.get_feature_names_out()) + [f"[Domain] {f}" for f in DOMAIN_FEATURE_NAMES]
    top_idx = np.argsort(total_imp)[::-1][:18]

    top_names = [feat_names[i] for i in top_idx][::-1]
    top_mat = mean_abs[top_idx][::-1]  # [18, 4]

    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    left = np.zeros(len(top_names))
    for cls_i, lbl in enumerate(LABELS):
        vals = top_mat[:, cls_i]
        ax.barh(top_names, vals, left=left, color=SEVERITY_COLORS[lbl], label=lbl, edgecolor="white", linewidth=0.5)
        left += vals

    ax.set_title("Global SHAP Feature Importance (Top 18 N-Grams & Domain Cues — Tuned Logistic Regression)")
    ax.set_xlabel("Mean |SHAP Value| (Average Impact on Multi-Class Log-Odds)")
    ax.legend(title="Severity Class", frameon=True, loc="lower right")
    ax.grid(axis="y", visible=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "xai_02_shap_global_tfidf.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved -> outputs/figures/xai_02_shap_global_tfidf.png", flush=True)

    return [
        {
            "feature": feat_names[i],
            "total_mean_abs_shap": round(float(total_imp[i]), 4),
            "by_class": {lbl: round(float(mean_abs[i, c]), 4) for c, lbl in enumerate(LABELS)},
        }
        for i in top_idx[:15]
    ]


def run_tree_shap_domain(lgb_model, lgb_tfidf, X_te_lgb, X_te_dom_raw) -> list[dict]:
    print("[Phase 7 - 3/5] Computing TreeSHAP for 20 Cybersecurity Domain Features (Tuned LightGBM)...", flush=True)
    rng = np.random.default_rng(SEED)
    eval_idx = rng.choice(X_te_lgb.shape[0], size=500, replace=False)
    X_sub = X_te_lgb[eval_idx].toarray()  # 500 x 3020 (~6 MB)

    explainer = shap.TreeExplainer(lgb_model)
    sv = explainer.shap_values(X_sub)
    if isinstance(sv, list):
        arr = np.stack(sv, axis=-1)  # [500, F, 4]
    else:
        arr = np.asarray(sv)  # [500, F, 4]

    n_txt = len(lgb_tfidf.get_feature_names_out())
    dom_sv = arr[:, n_txt:, :]  # [500, 20, 4]
    dom_vals = X_te_dom_raw[eval_idx]  # [500, 20]

    mean_abs_dom = np.mean(np.abs(dom_sv), axis=0)  # [20, 4]
    total_dom = mean_abs_dom.sum(axis=1)
    top_d = np.argsort(total_dom)[::-1][:15]

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.2))

    # Left: Stacked Mean |TreeSHAP| across all 4 severity classes
    names_l = [DOMAIN_FEATURE_NAMES[i] for i in top_d][::-1]
    mat_l = mean_abs_dom[top_d][::-1]
    left = np.zeros(len(names_l))
    for c_i, lbl in enumerate(LABELS):
        axes[0].barh(names_l, mat_l[:, c_i], left=left, color=SEVERITY_COLORS[lbl], label=lbl, edgecolor="white", linewidth=0.5)
        left += mat_l[:, c_i]
    axes[0].set_title("TreeSHAP Importance of Top 15 Cybersecurity Domain Features")
    axes[0].set_xlabel("Mean |TreeSHAP Value| Across 4 Severity Classes")
    axes[0].legend(title="Severity", frameon=True, loc="lower right")
    axes[0].grid(axis="y", visible=False)

    # Right: Directional TreeSHAP shift on CRITICAL probability when binary indicator == 1
    binary_idxs = list(range(15))
    crit_shifts = []
    for i in binary_idxs:
        pos_mask = dom_vals[:, i] > 0.5
        if pos_mask.sum() >= 3:
            shift = float(dom_sv[pos_mask, i, 3].mean())
        else:
            shift = 0.0
        crit_shifts.append((DOMAIN_FEATURE_NAMES[i], shift, int(pos_mask.sum())))

    crit_shifts.sort(key=lambda x: x[1])
    b_names = [f"{n} (n={cnt})" for n, _, cnt in crit_shifts]
    b_vals = [v for _, v, _ in crit_shifts]
    b_cols = [SEVERITY_COLORS["CRITICAL"] if v >= 0 else "#2E86AB" for v in b_vals]

    axes[1].barh(b_names, b_vals, color=b_cols, edgecolor="#222222", linewidth=0.6)
    axes[1].axvline(0, color="#111827", linewidth=1.1)
    for idx, v in enumerate(b_vals):
        off = 0.015 if v >= 0 else -0.015
        ha = "left" if v >= 0 else "right"
        axes[1].text(v + off, idx, f"{v:+.3f}", va="center", ha=ha, fontsize=8.1, fontweight="bold")
    max_s = max(abs(v) for v in b_vals) if b_vals else 0.2
    axes[1].set_xlim(-max_s * 1.35, max_s * 1.35)
    axes[1].set_title("Directional TreeSHAP Shift on CRITICAL Class (When Security Cue = Present)")
    axes[1].set_xlabel("Mean TreeSHAP Impact on CRITICAL Log-Odds (+ Increases Risk, - Decreases)")
    axes[1].grid(axis="y", visible=False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "xai_03_shap_domain_features.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved -> outputs/figures/xai_03_shap_domain_features.png", flush=True)

    return [
        {
            "domain_feature": DOMAIN_FEATURE_NAMES[i],
            "total_mean_abs_shap": round(float(total_dom[i]), 4),
            "by_class": {lbl: round(float(mean_abs_dom[i, c]), 4) for c, lbl in enumerate(LABELS)},
        }
        for i in top_d
    ]


def get_bilstm_token_attention(bilstm_model, vocab: dict[str, int], lemma_text: str) -> list[tuple[str, float]]:
    toks = lemma_text.split()[:MAX_SEQ_LEN]
    ids = [vocab.get(t, UNK_IDX) for t in toks] or [UNK_IDX]
    inp = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        _, attn = bilstm_model(inp, return_attention=True)
    w = attn[0].cpu().numpy()[: len(toks)]
    if w.max() > 0:
        w = w / w.max()
    return [(tok, float(val)) for tok, val in zip(toks, w)]


def get_bert_token_attention(bert_model, bert_tokenizer, raw_text: str) -> list[tuple[str, float]]:
    enc = bert_tokenizer(raw_text, truncation=True, max_length=96, return_tensors="pt")
    with torch.inference_mode():
        out = bert_model(**enc, output_attentions=True)
    # Last layer [CLS] attention averaged across all 12 attention heads
    last_attn = out.attentions[-1][0]  # [12, L, L]
    cls_attn = last_attn.mean(dim=0)[0].cpu().numpy()  # [L]
    raw_toks = bert_tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())

    # Merge WordPiece subwords (##...) back into clean readable words and strip [CLS]/[SEP]
    words: list[str] = []
    weights: list[float] = []
    for tok, score in zip(raw_toks, cls_attn):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        if tok.startswith("##") and words:
            words[-1] += tok[2:]
            weights[-1] = max(weights[-1], float(score))
        else:
            words.append(tok)
            weights.append(float(score))

    arr = np.array(weights, dtype=np.float32)
    if len(arr) > 0 and arr.max() > 0:
        arr = (arr - arr.min()) / max(1e-6, arr.max() - arr.min())
    return [(w, float(s)) for w, s in zip(words, arr)]


def draw_token_saliency_panel(ax, token_weights: list[tuple[str, float]], base_hex: str, title: str, max_words: int = 34) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, fontsize=10.0, fontweight="bold", loc="left", pad=5, color="#111827")

    rgb = matplotlib.colors.to_rgb(base_hex)
    x, y = 0.01, 0.84
    line_h = 0.19

    for word, score in token_weights[:max_words]:
        w_est = min(0.28, max(0.048, len(word) * 0.0115 + 0.022))
        if x + w_est > 0.99:
            x = 0.01
            y -= line_h
            if y < 0.04:
                break
        alpha = 0.08 + 0.80 * (score ** 1.25)
        bg = tuple(1.0 - alpha * (1.0 - c) for c in rgb)
        rect = patches.FancyBboxPatch(
            (x, y - 0.03),
            w_est - 0.008,
            0.135,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor=bg,
            edgecolor="#D1D5DB" if score < 0.4 else base_hex,
            linewidth=0.6 if score < 0.4 else 1.2,
        )
        ax.add_patch(rect)
        text_col = "white" if (score > 0.72 and base_hex in ("#E74C3C", "#2E86AB")) else "#111827"
        ax.text(
            x + (w_est - 0.008) / 2,
            y + 0.036,
            word,
            ha="center",
            va="center",
            fontsize=8.3,
            fontweight="bold" if score >= 0.45 else "normal",
            color=text_col,
        )
        x += w_est + 0.005


def run_attention_saliency(chosen: dict[str, dict]) -> dict:
    print("[Phase 7 - 4/5] Extracting BiLSTM-Attention & Fine-Tuned BERT [CLS] Attention Saliency Maps...", flush=True)
    vocab, _ = load_word2vec_embedding_matrix(MODELS_DIR / "w2v_vocab.json", MODELS_DIR / "w2v_embeddings.npy")
    ckpt = torch.load(MODELS_DIR / "bilstm_attn_best.pt", map_location="cpu", weights_only=False)
    bilstm = BiLSTMAttention(**ckpt["config"])
    bilstm.load_state_dict(ckpt["state_dict"])
    bilstm.eval()

    bert_dir = MODELS_DIR / "bert_finetuned"
    bert_tok = AutoTokenizer.from_pretrained(str(bert_dir))
    bert_mod = AutoModelForSequenceClassification.from_pretrained(str(bert_dir), attn_implementation="eager")
    bert_mod.eval()

    fig, axes = plt.subplots(4, 2, figsize=(15.5, 10.8))
    attn_summary = {}

    for row_i, lbl in enumerate(LABELS):
        item = chosen[lbl]
        lstm_tw = get_bilstm_token_attention(bilstm, vocab, item["lemma_text"])
        bert_tw = get_bert_token_attention(bert_mod, bert_tok, item["description"])

        top_lstm = sorted(lstm_tw, key=lambda x: x[1], reverse=True)[:6]
        top_bert = sorted(bert_tw, key=lambda x: x[1], reverse=True)[:6]
        attn_summary[lbl] = {
            "cve_id": item["cve_id"],
            "bilstm_top_attended_tokens": [{"token": w, "norm_attn": round(s, 3)} for w, s in top_lstm],
            "bert_top_attended_tokens": [{"token": w, "norm_attn": round(s, 3)} for w, s in top_bert],
        }

        draw_token_saliency_panel(
            axes[row_i, 0],
            lstm_tw,
            SEVERITY_COLORS[lbl],
            f"[{lbl}] BiLSTM-Attention — {item['cve_id']} (CVSS {item['cvss_v3']})",
        )
        draw_token_saliency_panel(
            axes[row_i, 1],
            bert_tw,
            SEVERITY_COLORS[lbl],
            f"[{lbl}] Fine-Tuned BERT [CLS] Attention — {item['cve_id']} (12-Head Avg)",
        )

    fig.suptitle(
        "Neural Attention Saliency Heatmaps: Influential Vulnerability Tokens (Darker Highlight = Higher Attention)",
        fontsize=14.0,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.968])
    plt.savefig(FIGURES_DIR / "xai_04_attention_saliency.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved -> outputs/figures/xai_04_attention_saliency.png", flush=True)
    return attn_summary


def run_discriminative_terms(lr_model, lr_tfidf) -> dict:
    print("[Phase 7 - 5/5] Extracting class-wise top discriminative phrases from Tuned Logistic Regression...", flush=True)
    feat_names = list(lr_tfidf.get_feature_names_out()) + [f"[Domain] {f}" for f in DOMAIN_FEATURE_NAMES]
    coefs = lr_model.coef_  # [4, F]

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.2))
    disc_summary = {}

    for ax, (cls_i, lbl) in zip(axes.ravel(), enumerate(LABELS)):
        w = coefs[cls_i]
        top_pos = np.argsort(w)[::-1][:12]
        terms = [feat_names[i] for i in top_pos][::-1]
        vals = [float(w[i]) for i in top_pos][::-1]
        disc_summary[lbl] = [{"term": feat_names[i], "coef": round(float(w[i]), 4)} for i in top_pos]

        ax.barh(terms, vals, color=SEVERITY_COLORS[lbl], alpha=0.9, edgecolor="#222222", linewidth=0.6)
        for idx, v in enumerate(vals):
            ax.text(v + max(vals) * 0.02, idx, f"{v:+.2f}", va="center", fontsize=8.4, fontweight="bold")
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_title(f"Top 12 Positive Discriminative Features -> {lbl} Severity")
        ax.set_xlabel("Learned Log-Odds Weight (Tuned Logistic Regression)")
        ax.grid(axis="y", visible=False)

    fig.suptitle("Global Discriminative Feature Importance by CVSS v3 Severity Class", fontsize=14.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(FIGURES_DIR / "xai_05_top_discriminative_terms.png", bbox_inches="tight")
    plt.close(fig)
    print("  Saved -> outputs/figures/xai_05_top_discriminative_terms.png", flush=True)
    return disc_summary


def main() -> None:
    ensure_directories()
    train_df = pd.read_parquet(TRAIN_SPLIT_PATH)
    test_df = pd.read_parquet(TEST_SPLIT_PATH)

    lr_model = joblib.load(MODELS_DIR / "tuned_logistic_regression.joblib")
    lr_tfidf = joblib.load(MODELS_DIR / "tuned_lr_tfidf.joblib")
    lgb_model = joblib.load(MODELS_DIR / "tuned_lightgbm.joblib")
    lgb_tfidf = joblib.load(MODELS_DIR / "tuned_lgbm_tfidf.joblib")
    dom_scaler = joblib.load(MODELS_DIR / "domain_scaler.joblib")
    dom_ext = CyberDomainFeatureExtractor()

    X_tr_dom_raw = np.load(SPLITS_DIR / "domain_train.npy")
    X_te_dom_raw = np.load(SPLITS_DIR / "domain_test.npy")

    X_tr_lr = hstack([lr_tfidf.transform(train_df["lemma_text"]), csr_matrix(dom_scaler.transform(X_tr_dom_raw) * 0.25)]).tocsr()
    X_te_lr = hstack([lr_tfidf.transform(test_df["lemma_text"]), csr_matrix(dom_scaler.transform(X_te_dom_raw) * 0.25)]).tocsr()
    X_te_lgb = hstack([lgb_tfidf.transform(test_df["lemma_text"]), csr_matrix(X_te_dom_raw)]).tocsr().astype(np.float32)

    lr_test_probs = lr_model.predict_proba(X_te_lr)
    chosen = select_representative_cves(test_df, lr_test_probs)
    print("[Phase 7] Representative Test CVEs chosen for case studies:", flush=True)
    for lbl, info in chosen.items():
        print(f"  {lbl:8s} | {info['cve_id']} (CVSS {info['cvss_v3']}, {info['cwe_id']}, Conf={info['confidence']:.1%})", flush=True)

    predict_fn = make_lr_predict_proba_fn(lr_model, lr_tfidf, dom_ext, dom_scaler)
    lime_summary = run_lime_explanations(chosen, predict_fn)
    linear_shap_summary = run_linear_shap_global(lr_model, lr_tfidf, X_tr_lr, X_te_lr)
    tree_shap_summary = run_tree_shap_domain(lgb_model, lgb_tfidf, X_te_lgb, X_te_dom_raw)
    attn_summary = run_attention_saliency(chosen)
    disc_summary = run_discriminative_terms(lr_model, lr_tfidf)

    xai_payload = {
        "representative_cves": chosen,
        "lime_case_studies": lime_summary,
        "linear_shap_top_features": linear_shap_summary,
        "tree_shap_top_domain_features": tree_shap_summary,
        "neural_attention_saliency": attn_summary,
        "discriminative_terms_by_class": disc_summary,
    }
    out_path = RESULTS_DIR / "xai_summary.json"
    out_path.write_text(json.dumps(xai_payload, indent=2), encoding="utf-8")
    print(f"\n[Phase 7] All 4 XAI methods & 5 publication figures complete! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
