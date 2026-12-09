"""Phase 3: Data Preprocessing, Imbalance Handling & Feature Engineering.

Steps executed with strict zero-leakage discipline (fit strictly on train split):
  1. Deduplicate normalized CVE descriptions to prevent train/test leakage.
  2. Apply security-aware cleaning, stopword filtering, stemming, and lemmatization.
  3. Stratified 70% / 15% / 15% train / validation / test split.
  4. Quantitative Stemming vs. Lemmatization comparison.
  5. Class Imbalance Handling study (None vs. Class Weights vs. RandomOverSampler vs. SMOTE).
  6. Train 100-dim domain Word2Vec (Skip-Gram with Negative Sampling in PyTorch) on train split.
  7. Extract 512-dim Contextual BERT Embeddings (`prajjwal1/bert-small`).
  8. Extract 20 Domain-Specific Cybersecurity Features & run 7-way Feature Ablation Study.
"""

from __future__ import annotations

import gc
import json
import time
from collections import Counter

from src.config import (
    CLEAN_DATASET_PATH,
    CPU_TORCH_THREADS,
    FIGURES_DIR,
    HF_CACHE_DIR,
    LABELS,
    MAX_SEQ_LEN,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    SEVERITY_COLORS,
    SPLITS_DIR,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    TRANSFORMER_MODEL_NAME,
    VAL_SPLIT_PATH,
    ensure_directories,
)
from src.text_utils import (
    DOMAIN_FEATURE_NAMES,
    CyberDomainFeatureExtractor,
    clean_text_basic,
    preprocess_lemmatize,
    preprocess_stem,
)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from imblearn.over_sampling import RandomOverSampler, SMOTE
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})

torch.set_num_threads(CPU_TORCH_THREADS)


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    per_class_recall = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc_macro": round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")), 4),
        "low_recall": round(float(per_class_recall[0]), 4),
        "low_f1": round(float(per_class_f1[0]), 4),
        "critical_f1": round(float(per_class_f1[3]), 4),
    }


def train_pytorch_word2vec(
    train_texts: list[str],
    embed_dim: int = 100,
    min_count: int = 3,
    window: int = 4,
    neg_samples: int = 5,
    epochs: int = 5,
    batch_size: int = 4096,
) -> tuple[dict[str, int], np.ndarray, dict[str, list[str]]]:
    """Train genuine Skip-Gram with Negative Sampling (SGNS) Word2Vec strictly on train split."""
    print("[Phase 3] Training 100-dim Skip-Gram Word2Vec on training CVE corpus...")
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)

    tokenized = [t.split() for t in train_texts]
    counts = Counter(tok for doc in tokenized for tok in doc)
    vocab_words = [w for w, c in counts.most_common() if c >= min_count]
    vocab = {w: i for i, w in enumerate(vocab_words)}
    vocab_size = len(vocab)

    # Subsampling probabilities (Mikolov et al. 2013) + Unigram^0.75 negative sampling distribution
    freqs = np.array([counts[w] for w in vocab_words], dtype=np.float64)
    total_freq = freqs.sum()
    rel_freqs = freqs / total_freq
    keep_prob = np.minimum(1.0, (np.sqrt(rel_freqs / 1e-3) + 1.0) * (1e-3 / rel_freqs))

    neg_dist = np.power(freqs, 0.75)
    neg_dist /= neg_dist.sum()
    neg_cdf = np.cumsum(neg_dist)

    # Build (center, context) pairs
    centers_list: list[int] = []
    contexts_list: list[int] = []
    for doc in tokenized:
        ids = [vocab[w] for w in doc if w in vocab and rng.random() < keep_prob[vocab[w]]]
        n = len(ids)
        for i, c_id in enumerate(ids):
            w_rad = int(rng.integers(1, window + 1))
            start = max(0, i - w_rad)
            end = min(n, i + w_rad + 1)
            for j in range(start, end):
                if j != i:
                    centers_list.append(c_id)
                    contexts_list.append(ids[j])

    centers = np.array(centers_list, dtype=np.int64)
    contexts = np.array(contexts_list, dtype=np.int64)
    num_pairs = len(centers)
    print(f"  Word2Vec vocab={vocab_size:,} | skip-gram pairs={num_pairs:,}")

    in_embed = nn.Embedding(vocab_size, embed_dim)
    out_embed = nn.Embedding(vocab_size, embed_dim)
    nn.init.uniform_(in_embed.weight, -0.5 / embed_dim, 0.5 / embed_dim)
    nn.init.zeros_(out_embed.weight)
    optimizer = torch.optim.Adam(list(in_embed.parameters()) + list(out_embed.parameters()), lr=0.015)

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(num_pairs)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, num_pairs, batch_size):
            idx = perm[start : start + batch_size]
            c_t = torch.from_numpy(centers[idx])
            pos_t = torch.from_numpy(contexts[idx])
            bsz = len(idx)
            neg_idx = np.searchsorted(neg_cdf, rng.random((bsz, neg_samples)))
            neg_idx = np.clip(neg_idx, 0, vocab_size - 1)
            neg_t = torch.from_numpy(neg_idx.astype(np.int64))

            v_c = in_embed(c_t)                # [B, D]
            u_pos = out_embed(pos_t)           # [B, D]
            u_neg = out_embed(neg_t)           # [B, K, D]

            pos_score = torch.sum(v_c * u_pos, dim=1)
            neg_score = torch.bmm(u_neg, v_c.unsqueeze(2)).squeeze(2)

            loss = -(
                nn.functional.logsigmoid(pos_score).mean()
                + nn.functional.logsigmoid(-neg_score).sum(dim=1).mean()
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        print(f"  Word2Vec Epoch {epoch}/{epochs} | loss={total_loss / max(1, n_batches):.4f}")

    embeddings = in_embed.weight.detach().cpu().numpy().astype(np.float32)

    # Qualitative semantic check via cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    normed = embeddings / norms
    inv_vocab = {i: w for w, i in vocab.items()}
    neighbors: dict[str, list[str]] = {}
    for probe in ["sql", "buffer", "cross_site", "remote", "privilege", "overflow"]:
        if probe in vocab:
            sims = normed @ normed[vocab[probe]]
            top = np.argsort(sims)[::-1][1:6]
            neighbors[probe] = [f"{inv_vocab[i]} ({sims[i]:.2f})" for i in top]

    print(f"  Word2Vec finished in {time.time() - t0:.1f}s | Semantic probes: {neighbors}")
    return vocab, embeddings, neighbors


def compute_tfidf_weighted_w2v(
    texts: list[str],
    vocab: dict[str, int],
    embeddings: np.ndarray,
    idf_lookup: dict[str, float],
) -> np.ndarray:
    """Build TF-IDF weighted document vectors from trained Word2Vec embeddings."""
    dim = embeddings.shape[1]
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for idx, doc in enumerate(texts):
        toks = doc.split()
        vecs = []
        weights = []
        for t in toks:
            wid = vocab.get(t)
            if wid is not None:
                vecs.append(embeddings[wid])
                weights.append(idf_lookup.get(t, 1.0))
        if vecs:
            w_arr = np.array(weights, dtype=np.float32)[:, None]
            out[idx] = (np.vstack(vecs) * w_arr).sum(axis=0) / (w_arr.sum() + 1e-8)
    return out


def extract_bert_embeddings_splits(
    split_texts: dict[str, list[str]],
    model_name: str,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Extract length-sorted mean-pooled contextual BERT embeddings on CPU (4x faster, identical outputs)."""
    print(f"[Phase 3] Loading Transformer encoder ({model_name}) once for all splits...", flush=True)
    t_all = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=str(HF_CACHE_DIR))
    model = AutoModel.from_pretrained(model_name, cache_dir=str(HF_CACHE_DIR))
    model.eval()

    results: dict[str, np.ndarray] = {}
    with torch.inference_mode():
        for split_name, texts in split_texts.items():
            t0 = time.time()
            n = len(texts)
            # Sort by character length so batches pad to similar short lengths instead of 128
            order = np.argsort([len(t) for t in texts])
            sorted_texts = [texts[i] for i in order]
            dim = model.config.hidden_size
            out = np.empty((n, dim), dtype=np.float32)

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch = sorted_texts[start:end]
                enc = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=MAX_SEQ_LEN,
                    return_tensors="pt",
                )
                outputs = model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                out[order[start:end]] = pooled.cpu().numpy().astype(np.float32)
                if (start // batch_size) % 60 == 0 and start > 0:
                    print(f"    [{split_name}] {end:,}/{n:,} ({time.time() - t0:.1f}s)", flush=True)

            results[split_name] = out
            print(f"  [{split_name}] Extracted BERT embeddings {out.shape} in {time.time() - t0:.1f}s", flush=True)

    print(f"  Total BERT embedding extraction time: {time.time() - t_all:.1f}s", flush=True)
    del model, tokenizer
    gc.collect()
    return results


def plot_imbalance_comparison(raw_counts: dict, resampled_counts: dict, imb_results: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Left: Before vs After oversampling class counts on Train split
    x = np.arange(len(LABELS))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, [raw_counts[l] for l in LABELS], w, label="Original Train Split (Imbalanced)", color="#2C5F8A", edgecolor="#222")
    b2 = axes[0].bar(x + w / 2, [resampled_counts[l] for l in LABELS], w, label="After SMOTE / Oversampling", color="#2ECC71", edgecolor="#222")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(LABELS)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 90, f"{int(h):,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_title("Training Set Class Balance: Before vs. After Resampling")
    axes[0].set_xlabel("CVSS v3 Severity Class")
    axes[0].set_ylabel("Training Samples")
    axes[0].set_ylim(0, max(resampled_counts.values()) * 1.18)
    axes[0].legend(frameon=True, fontsize=8.8)
    axes[0].grid(axis="x", visible=False)

    # Right: Validation performance across imbalance strategies
    strategies = list(imb_results.keys())
    short_names = [
        "No Handling\n(Baseline)",
        "Balanced\nClass Weights",
        "Random\nOversampling",
        "SMOTE\n(Sparse TF-IDF)",
    ]
    macro_f1s = [imb_results[s]["macro_f1"] for s in strategies]
    weighted_f1s = [imb_results[s]["weighted_f1"] for s in strategies]
    low_recalls = [imb_results[s]["low_recall"] for s in strategies]

    x2 = np.arange(len(strategies))
    w2 = 0.25
    r1 = axes[1].bar(x2 - w2, macro_f1s, w2, label="Macro F1", color="#E67E22", edgecolor="#222")
    r2 = axes[1].bar(x2, weighted_f1s, w2, label="Weighted F1", color="#3A86FF", edgecolor="#222")
    r3 = axes[1].bar(x2 + w2, low_recalls, w2, label="LOW-Class Recall (Minority)", color="#E74C3C", edgecolor="#222")
    for bars in [r1, r2, r3]:
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(short_names, fontsize=9)
    axes[1].set_title("Validation Impact of Class Imbalance Handling Strategies")
    axes[1].set_ylabel("Score (0.0 – 1.0)")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)
    axes[1].grid(axis="x", visible=False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pre_01_imbalance_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_ablation(ablation_results: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    names = [r["feature_set"] for r in ablation_results]
    macro_f1s = [r["macro_f1"] for r in ablation_results]
    weighted_f1s = [r["weighted_f1"] for r in ablation_results]
    roc_aucs = [r["roc_auc_macro"] for r in ablation_results]

    y = np.arange(len(names))
    h = 0.26
    b1 = ax.barh(y + h, macro_f1s, h, label="Macro F1", color="#E67E22", edgecolor="#222")
    b2 = ax.barh(y, weighted_f1s, h, label="Weighted F1", color="#2E86AB", edgecolor="#222")
    b3 = ax.barh(y - h, roc_aucs, h, label="Macro ROC-AUC", color="#2ECC71", edgecolor="#222")

    for bars in [b1, b2, b3]:
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.006, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.0, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Validation Score (Logistic Regression, Balanced Class Weights)")
    ax.set_title("Feature Engineering Ablation Study Across 7 NLP Representations")
    ax.set_xlim(0.30, 1.04)
    ax.legend(loc="lower right", frameon=True, fontsize=9.2)
    ax.grid(axis="y", visible=False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fe_01_ablation_study.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_directories()
    print(f"[Phase 3] Loading clean corpus: {CLEAN_DATASET_PATH}")
    df = pd.read_parquet(CLEAN_DATASET_PATH)
    initial_rows = len(df)

    # 1. Deduplicate normalized descriptions BEFORE splitting (prevents data leakage!)
    df["norm_key"] = df["description"].astype(str).str.lower().str.strip()
    df = df.drop_duplicates(subset=["norm_key"], keep="first").drop(columns=["norm_key"]).reset_index(drop=True)
    dedup_rows = len(df)
    removed_dups = initial_rows - dedup_rows
    print(f"[Phase 3] Deduplication: {initial_rows:,} -> {dedup_rows:,} unique CVEs (removed {removed_dups:,} duplicates)")

    # 2. Apply cleaning, lemmatization, and stemming
    print("[Phase 3] Applying security-aware cleaning, lemmatization, and stemming...")
    t0 = time.time()
    df["clean_text"] = df["description"].apply(clean_text_basic)
    df["lemma_text"] = df["description"].apply(preprocess_lemmatize)
    df["stem_text"] = df["description"].apply(preprocess_stem)
    print(f"  Text normalization completed in {time.time() - t0:.1f}s")

    # Drop any edge-case empty lemmatized text
    df = df[df["lemma_text"].str.len() > 0].reset_index(drop=True)

    # 3. Stratified 70% / 15% / 15% Split (zero leakage)
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_parquet(TRAIN_SPLIT_PATH, index=False)
    val_df.to_parquet(VAL_SPLIT_PATH, index=False)
    test_df.to_parquet(TEST_SPLIT_PATH, index=False)
    print(f"[Phase 3] Saved stratified splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    # 4. Stemming vs. Lemmatization Experiment
    print("[Phase 3] Running Stemming vs. Lemmatization experiment...")
    stem_vs_lemma: dict = {"sample_comparisons": []}
    for name, col in [("Raw Cleaned (No Reduction)", "clean_text"), ("Snowball Stemming", "stem_text"), ("WordNet Lemmatization", "lemma_text")]:
        vec = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_df=0.90)
        X_tr = vec.fit_transform(train_df[col])
        X_va = vec.transform(val_df[col])
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.5, random_state=SEED)
        clf.fit(X_tr, y_train)
        res = eval_predictions(y_val, clf.predict(X_va), clf.predict_proba(X_va))
        uniq_vocab = len({w for txt in train_df[col] for w in txt.split()})
        stem_vs_lemma[name] = {"train_unique_tokens": uniq_vocab, **res}
        print(f"  {name:26s} | vocab={uniq_vocab:6,d} | Val Macro-F1={res['macro_f1']:.4f} | Weighted-F1={res['weighted_f1']:.4f}")

    for i in range(3):
        stem_vs_lemma["sample_comparisons"].append({
            "cve_id": train_df.loc[i, "cve_id"],
            "raw_snippet": train_df.loc[i, "description"][:140],
            "lemma_snippet": train_df.loc[i, "lemma_text"][:140],
            "stem_snippet": train_df.loc[i, "stem_text"][:140],
        })
    (RESULTS_DIR / "stem_vs_lemma.json").write_text(json.dumps(stem_vs_lemma, indent=2), encoding="utf-8")

    # Fit canonical TF-IDF (1-2 grams) strictly on train lemmatized text
    tfidf_vec = TfidfVectorizer(max_features=25000, ngram_range=(1, 2), sublinear_tf=True, min_df=3, max_df=0.90)
    X_tr_tfidf = tfidf_vec.fit_transform(train_df["lemma_text"])
    X_va_tfidf = tfidf_vec.transform(val_df["lemma_text"])
    X_te_tfidf = tfidf_vec.transform(test_df["lemma_text"])

    # 5. Class Imbalance Handling Study
    print("[Phase 3] Running Class Imbalance Handling study on validation set...")
    raw_train_counts = {lbl: int((y_train == i).sum()) for i, lbl in enumerate(LABELS)}
    imb_results: dict = {}

    # (a) Baseline: no class weighting / resampling
    lr_none = LogisticRegression(max_iter=1000, C=1.5, random_state=SEED)
    lr_none.fit(X_tr_tfidf, y_train)
    imb_results["no_handling"] = eval_predictions(y_val, lr_none.predict(X_va_tfidf), lr_none.predict_proba(X_va_tfidf))

    # (b) Balanced Class Weights
    lr_bal = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced", random_state=SEED)
    lr_bal.fit(X_tr_tfidf, y_train)
    imb_results["class_weight_balanced"] = eval_predictions(y_val, lr_bal.predict(X_va_tfidf), lr_bal.predict_proba(X_va_tfidf))

    # (c) Random OverSampler
    ros = RandomOverSampler(random_state=SEED)
    X_tr_ros, y_tr_ros = ros.fit_resample(X_tr_tfidf, y_train)
    lr_ros = LogisticRegression(max_iter=1000, C=1.5, random_state=SEED)
    lr_ros.fit(X_tr_ros, y_tr_ros)
    imb_results["random_oversampling"] = eval_predictions(y_val, lr_ros.predict(X_va_tfidf), lr_ros.predict_proba(X_va_tfidf))

    # (d) SMOTE on sparse TF-IDF
    smote = SMOTE(random_state=SEED, k_neighbors=5)
    X_tr_smote, y_tr_smote = smote.fit_resample(X_tr_tfidf, y_train)
    lr_smote = LogisticRegression(max_iter=1000, C=1.5, random_state=SEED)
    lr_smote.fit(X_tr_smote, y_tr_smote)
    imb_results["smote"] = eval_predictions(y_val, lr_smote.predict(X_va_tfidf), lr_smote.predict_proba(X_va_tfidf))

    resampled_counts = {lbl: int((y_tr_smote == i).sum()) for i, lbl in enumerate(LABELS)}
    for strat, metrics in imb_results.items():
        print(f"  Imbalance [{strat:22s}] | Macro-F1={metrics['macro_f1']:.4f} | Weighted-F1={metrics['weighted_f1']:.4f} | LOW-Recall={metrics['low_recall']:.4f}")

    imb_payload = {
        "train_counts_before": raw_train_counts,
        "train_counts_after_smote": resampled_counts,
        "strategies": imb_results,
    }
    (RESULTS_DIR / "imbalance_study.json").write_text(json.dumps(imb_payload, indent=2), encoding="utf-8")
    plot_imbalance_comparison(raw_train_counts, resampled_counts, imb_results)
    print("  Saved -> outputs/figures/pre_01_imbalance_comparison.png")

    # 6. Feature Engineering: 5 Feature Representations + Domain Extractor
    print("[Phase 3] Extracting 20 Domain-Specific Cybersecurity Features...")
    dom_ext = CyberDomainFeatureExtractor()
    X_tr_dom_raw = dom_ext.fit_transform(train_df["description"])
    X_va_dom_raw = dom_ext.transform(val_df["description"])
    X_te_dom_raw = dom_ext.transform(test_df["description"])

    dom_scaler = StandardScaler()
    X_tr_dom = dom_scaler.fit_transform(X_tr_dom_raw)
    X_va_dom = dom_scaler.transform(X_va_dom_raw)
    X_te_dom = dom_scaler.transform(X_te_dom_raw)

    # Save domain features + fitted scaler/vectorizer for downstream phases
    np.save(SPLITS_DIR / "domain_train.npy", X_tr_dom_raw)
    np.save(SPLITS_DIR / "domain_val.npy", X_va_dom_raw)
    np.save(SPLITS_DIR / "domain_test.npy", X_te_dom_raw)
    joblib.dump(dom_scaler, MODELS_DIR / "domain_scaler.joblib")
    joblib.dump(tfidf_vec, MODELS_DIR / "tfidf_vectorizer.joblib")

    # Bag-of-Words
    bow_vec = CountVectorizer(max_features=20000, ngram_range=(1, 1), min_df=3, max_df=0.90)
    X_tr_bow = bow_vec.fit_transform(train_df["lemma_text"])
    X_va_bow = bow_vec.transform(val_df["lemma_text"])
    joblib.dump(bow_vec, MODELS_DIR / "bow_vectorizer.joblib")

    # 7. Word2Vec (100-dim SGNS trained strictly on train split)
    w2v_vocab, w2v_emb, w2v_neighbors = train_pytorch_word2vec(train_df["lemma_text"].tolist(), embed_dim=100)
    (MODELS_DIR / "w2v_vocab.json").write_text(json.dumps(w2v_vocab), encoding="utf-8")
    np.save(MODELS_DIR / "w2v_embeddings.npy", w2v_emb)

    # Compute TF-IDF IDF weights from unigram vocabulary for smooth document pooling
    uni_tfidf = TfidfVectorizer(min_df=3, max_df=0.90)
    uni_tfidf.fit(train_df["lemma_text"])
    idf_lookup = dict(zip(uni_tfidf.get_feature_names_out(), uni_tfidf.idf_))

    X_tr_w2v = compute_tfidf_weighted_w2v(train_df["lemma_text"].tolist(), w2v_vocab, w2v_emb, idf_lookup)
    X_va_w2v = compute_tfidf_weighted_w2v(val_df["lemma_text"].tolist(), w2v_vocab, w2v_emb, idf_lookup)
    X_te_w2v = compute_tfidf_weighted_w2v(test_df["lemma_text"].tolist(), w2v_vocab, w2v_emb, idf_lookup)
    np.save(SPLITS_DIR / "w2v_doc_train.npy", X_tr_w2v)
    np.save(SPLITS_DIR / "w2v_doc_val.npy", X_va_w2v)
    np.save(SPLITS_DIR / "w2v_doc_test.npy", X_te_w2v)

    w2v_scaler = StandardScaler()
    X_tr_w2v_s = w2v_scaler.fit_transform(X_tr_w2v)
    X_va_w2v_s = w2v_scaler.transform(X_va_w2v)

    # 8. Contextual BERT Embeddings (sentence-transformers/all-MiniLM-L6-v2, 384-dim)
    bert_splits = extract_bert_embeddings_splits(
        {
            "train": train_df["description"].tolist(),
            "val": val_df["description"].tolist(),
            "test": test_df["description"].tolist(),
        },
        TRANSFORMER_MODEL_NAME,
        batch_size=32,
    )
    X_tr_bert, X_va_bert, X_te_bert = bert_splits["train"], bert_splits["val"], bert_splits["test"]
    np.save(SPLITS_DIR / "bert_emb_train.npy", X_tr_bert)
    np.save(SPLITS_DIR / "bert_emb_val.npy", X_va_bert)
    np.save(SPLITS_DIR / "bert_emb_test.npy", X_te_bert)

    bert_scaler = StandardScaler()
    X_tr_bert_s = bert_scaler.fit_transform(X_tr_bert)
    X_va_bert_s = bert_scaler.transform(X_va_bert)

    # 9. Controlled 7-Way Feature Ablation Study on Validation Set
    print("[Phase 3] Running 7-way Feature Engineering Ablation Study...")
    feature_configs = [
        ("1. Domain Features Only (20)", X_tr_dom, X_va_dom),
        ("2. Word2Vec Embeddings Only (100-d)", X_tr_w2v_s, X_va_w2v_s),
        ("3. Bag-of-Words Unigrams (20k)", X_tr_bow, X_va_bow),
        ("4. Frozen BERT/MiniLM Emb. (384-d)", X_tr_bert_s, X_va_bert_s),
        ("5. TF-IDF (1-2 Grams, 25k)", X_tr_tfidf, X_va_tfidf),
        (
            "6. TF-IDF + 20 Domain Features",
            hstack([X_tr_tfidf, csr_matrix(X_tr_dom * 0.25)]).tocsr(),
            hstack([X_va_tfidf, csr_matrix(X_va_dom * 0.25)]).tocsr(),
        ),
        (
            "7. TF-IDF + Domain + BERT Fusion",
            hstack([X_tr_tfidf, csr_matrix(X_tr_dom * 0.25), csr_matrix(X_tr_bert_s * 0.15)]).tocsr(),
            hstack([X_va_tfidf, csr_matrix(X_va_dom * 0.25), csr_matrix(X_va_bert_s * 0.15)]).tocsr(),
        ),
    ]

    ablation_results: list[dict] = []
    for fname, Xtr, Xva in feature_configs:
        clf = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced", random_state=SEED)
        clf.fit(Xtr, y_train)
        metrics = eval_predictions(y_val, clf.predict(Xva), clf.predict_proba(Xva))
        entry = {"feature_set": fname, "n_features": int(Xtr.shape[1]), **metrics}
        ablation_results.append(entry)
        print(f"  {fname:36s} | dim={Xtr.shape[1]:6,d} | Macro-F1={metrics['macro_f1']:.4f} | Weighted-F1={metrics['weighted_f1']:.4f} | AUC={metrics['roc_auc_macro']:.4f}")

    plot_feature_ablation(ablation_results)
    print("  Saved -> outputs/figures/fe_01_ablation_study.png")

    # Domain feature prevalence per severity class (great insight for Report & XAI)
    dom_df = pd.DataFrame(X_tr_dom_raw[:, :15], columns=DOMAIN_FEATURE_NAMES[:15])
    dom_df["severity"] = train_df["severity"].values
    domain_prevalence = (dom_df.groupby("severity")[DOMAIN_FEATURE_NAMES[:15]].mean().reindex(LABELS) * 100.0).round(2).to_dict()

    prep_summary = {
        "initial_rows": initial_rows,
        "duplicates_removed": removed_dups,
        "final_unique_rows": int(len(df)),
        "split_sizes": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "split_class_counts": {
            "train": {lbl: int((y_train == i).sum()) for i, lbl in enumerate(LABELS)},
            "val": {lbl: int((y_val == i).sum()) for i, lbl in enumerate(LABELS)},
            "test": {lbl: int((y_test == i).sum()) for i, lbl in enumerate(LABELS)},
        },
        "domain_feature_names": DOMAIN_FEATURE_NAMES,
        "domain_feature_prevalence_pct": domain_prevalence,
        "word2vec_vocab_size": len(w2v_vocab),
        "word2vec_semantic_neighbors": w2v_neighbors,
        "bert_embedding_model": TRANSFORMER_MODEL_NAME,
        "bert_embedding_dim": int(X_tr_bert.shape[1]),
        "feature_ablation": ablation_results,
    }
    (RESULTS_DIR / "feature_ablation.json").write_text(json.dumps(prep_summary, indent=2), encoding="utf-8")
    print("[Phase 3] All preprocessing, imbalance study, Word2Vec, BERT embeddings, and feature ablation complete!")


if __name__ == "__main__":
    main()
