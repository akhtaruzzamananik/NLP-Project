"""Phase 2: Data Understanding and Exploratory Data Analysis (EDA).

Generates comprehensive corpus statistics (`outputs/results/eda_stats.json`) and
7 publication-ready 300 DPI figures in `outputs/figures/`:
  1. eda_01_class_distribution.png      — Class distribution + CVSS v3 score histogram
  2. eda_02_text_length_distribution.png — Word length histogram + severity-wise boxplot
  3. eda_03_wordclouds_by_severity.png  — 2x2 Word Clouds for LOW, MEDIUM, HIGH, CRITICAL
  4. eda_04_top_ngrams.png              — Top 15 Unigrams, Bigrams, and Trigrams
  5. eda_05_stopwords_and_vocab.png     — Top stopwords & raw vs. cleaned vocabulary metrics
  6. eda_06_cooccurrence_network.png    — Word Co-occurrence Heatmap & Network Graph
  7. eda_07_cwe_severity_heatmap.png    — Top 15 CWE Categories vs. Severity Heatmap
"""

from __future__ import annotations

import json
import re
from collections import Counter
from itertools import combinations

from src.config import (
    CLEAN_DATASET_PATH,
    FIGURES_DIR,
    LABELS,
    MAX_SEQ_LEN,
    RESULTS_DIR,
    SEED,
    SEVERITY_COLORS,
    ensure_directories,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from wordcloud import WordCloud

# Publication styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
})

# Common human-readable CWE short names for clean axis labels
CWE_LABELS = {
    "CWE-79": "CWE-79 (XSS)",
    "CWE-89": "CWE-89 (SQL Injection)",
    "CWE-787": "CWE-787 (OOB Write)",
    "CWE-125": "CWE-125 (OOB Read)",
    "CWE-20": "CWE-20 (Improper Input)",
    "CWE-22": "CWE-22 (Path Traversal)",
    "CWE-78": "CWE-78 (OS Cmd Inject)",
    "CWE-352": "CWE-352 (CSRF)",
    "CWE-416": "CWE-416 (Use After Free)",
    "CWE-862": "CWE-862 (Missing Authz)",
    "CWE-476": "CWE-476 (NULL Deref)",
    "CWE-287": "CWE-287 (Improper Auth)",
    "CWE-434": "CWE-434 (File Upload)",
    "CWE-190": "CWE-190 (Int Overflow)",
    "CWE-94": "CWE-94 (Code Injection)",
    "CWE-200": "CWE-200 (Info Exposure)",
    "CWE-120": "CWE-120 (Buffer Copy)",
    "CWE-121": "CWE-121 (Stack Overflow)",
    "CWE-122": "CWE-122 (Heap Overflow)",
    "CWE-269": "CWE-269 (Priv Mgmt)",
    "CWE-918": "CWE-918 (SSRF)",
    "CWE-502": "CWE-502 (Deserialization)",
    "CWE-863": "CWE-863 (Incorrect Authz)",
    "CWE-306": "CWE-306 (Missing Auth)",
    "CWE-77": "CWE-77 (Cmd Injection)",
    "CWE-74": "CWE-74 (Injection)",
    "CWE-400": "CWE-400 (Resource Exhaust)",
    "CWE-639": "CWE-639 (IDOR)",
    "CWE-284": "CWE-284 (Access Control)",
    "CWE-276": "CWE-276 (Default Perms)",
    "CWE-362": "CWE-362 (Race Condition)",
    "CWE-119": "CWE-119 (Mem Buffer)",
    "CWE-601": "CWE-601 (Open Redirect)",
    "CWE-798": "CWE-798 (Hardcoded Creds)",
    "CWE-98": "CWE-98 (PHP File Inclusion)",
    "CWE-285": "CWE-285 (Improper Authz)",
    "CWE-770": "CWE-770 (No Resource Limit)",
    "NVD-CWE-noinfo": "NVD-CWE-noinfo",
    "NVD-CWE-Other": "NVD-CWE-Other",
}

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{1,}")


def tokenize_simple(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(str(text))]


def plot_class_and_cvss(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    # Left: Class distribution bar chart
    counts = [int((df["severity"] == lbl).sum()) for lbl in LABELS]
    pcts = [c / len(df) * 100 for c in counts]
    colors = [SEVERITY_COLORS[lbl] for lbl in LABELS]

    bars = axes[0].bar(LABELS, counts, color=colors, edgecolor="#222222", linewidth=0.8, width=0.62)
    for bar, cnt, pct in zip(bars, counts, pcts):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.018,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_title("CVE Severity Class Distribution (N = 12,137)")
    axes[0].set_xlabel("CVSS v3 Qualitative Severity")
    axes[0].set_ylabel("Number of Vulnerabilities")
    axes[0].set_ylim(0, max(counts) * 1.18)
    axes[0].grid(axis="x", visible=False)

    # Right: CVSS v3 numeric score histogram with official thresholds
    axes[1].hist(df["cvss_v3"], bins=36, color="#2C5F8A", edgecolor="white", alpha=0.85)
    for thresh, lbl, col in [
        (4.0, "LOW | MED (4.0)", SEVERITY_COLORS["MEDIUM"]),
        (7.0, "MED | HIGH (7.0)", SEVERITY_COLORS["HIGH"]),
        (9.0, "HIGH | CRIT (9.0)", SEVERITY_COLORS["CRITICAL"]),
    ]:
        axes[1].axvline(thresh, color=col, linestyle="--", linewidth=2.0, label=lbl)
    axes[1].set_title("CVSS v3.x Base Score Distribution & Severity Cutoffs")
    axes[1].set_xlabel("CVSS v3.x Base Score (0.1 – 10.0)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_01_class_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_text_lengths(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    p95 = float(np.percentile(df["word_count"], 95))
    median_w = float(df["word_count"].median())
    clip_max = int(np.percentile(df["word_count"], 99))

    # Left: Word length histogram (clipped at 99th percentile for clarity)
    clipped = df["word_count"].clip(upper=clip_max)
    sns.histplot(clipped, bins=45, kde=True, color="#3B7A9E", ax=axes[0], edgecolor="white")
    axes[0].axvline(median_w, color="#1B4F72", linestyle="-", linewidth=1.8, label=f"Median ({median_w:.0f} words)")
    axes[0].axvline(p95, color="#D35400", linestyle="--", linewidth=1.8, label=f"95th Pct ({p95:.0f} words)")
    axes[0].axvline(MAX_SEQ_LEN, color="#C0392B", linestyle=":", linewidth=2.0, label=f"Max Seq Len ({MAX_SEQ_LEN})")
    axes[0].set_title(f"CVE Description Word Count Distribution (Clipped at 99th Pct = {clip_max})")
    axes[0].set_xlabel("Word Count per CVE Description")
    axes[0].set_ylabel("Number of CVEs")
    axes[0].legend(frameon=True, fontsize=8.8)

    # Right: Boxplot by severity class
    palette = [SEVERITY_COLORS[lbl] for lbl in LABELS]
    sns.boxplot(
        data=df,
        x="severity",
        y="word_count",
        order=LABELS,
        hue="severity",
        hue_order=LABELS,
        palette=palette,
        legend=False,
        showfliers=False,
        ax=axes[1],
        width=0.55,
    )
    axes[1].set_title("Description Word Count Across Severity Classes (Outliers Hidden)")
    axes[1].set_xlabel("CVSS v3 Severity Class")
    axes[1].set_ylabel("Word Count")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_02_text_length_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_wordclouds(df: pd.DataFrame, stop_words: set[str]) -> None:
    # Remove ultra-generic boilerplate only for visual word clouds so severity-specific cues pop
    extra_wc_stops = stop_words | {
        "vulnerability", "version", "versions", "affected", "affect", "affects",
        "found", "via", "using", "used", "issue", "may", "could", "classified", "n",
    }
    # Use high-contrast dark-tone colormaps (truncated away from pale white end) so every word is crisp
    from matplotlib.colors import LinearSegmentedColormap
    cmaps = {
        "LOW": LinearSegmentedColormap.from_list("low_dark", ["#0B5345", "#148F77", "#1E8449"]),
        "MEDIUM": LinearSegmentedColormap.from_list("med_dark", ["#7E5109", "#B7791F", "#D68910"]),
        "HIGH": LinearSegmentedColormap.from_list("high_dark", ["#7E2F0B", "#BA4A00", "#D35400"]),
        "CRITICAL": LinearSegmentedColormap.from_list("crit_dark", ["#641E16", "#922B21", "#C0392B"]),
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6))
    for ax, lbl in zip(axes.ravel(), LABELS):
        raw_texts = df.loc[df["severity"] == lbl, "description"].astype(str).tolist()
        text = " ".join(re.sub(r"\\n|\s+", " ", t) for t in raw_texts)
        wc = WordCloud(
            width=760,
            height=410,
            background_color="#FAFAFA",
            stopwords=extra_wc_stops,
            max_words=85,
            colormap=cmaps[lbl],
            collocations=True,
            random_state=SEED,
            margin=4,
        ).generate(text)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(
            f"{lbl} Severity Vulnerabilities (n = {(df['severity'] == lbl).sum():,})",
            fontsize=12.5,
            fontweight="bold",
            color="#111827",
            pad=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(SEVERITY_COLORS[lbl])
            spine.set_linewidth(2.2)

    fig.suptitle("Severity-Specific Word Clouds of 2025 NVD CVE Descriptions", fontsize=15, fontweight="bold", y=0.985)
    plt.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.02, hspace=0.22, wspace=0.08)
    plt.savefig(FIGURES_DIR / "eda_03_wordclouds_by_severity.png", bbox_inches="tight")
    plt.close(fig)


def get_top_ngrams(texts: pd.Series, ngram_range: tuple[int, int], stop_words: list[str], top_k: int = 15) -> list[tuple[str, int]]:
    vec = CountVectorizer(
        ngram_range=ngram_range,
        stop_words=stop_words,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]{1,}\b",
        max_features=10000,
    )
    mat = vec.fit_transform(texts)
    freqs = np.asarray(mat.sum(axis=0)).ravel()
    vocab = vec.get_feature_names_out()
    top_idx = np.argsort(freqs)[::-1][:top_k]
    return [(str(vocab[i]), int(freqs[i])) for i in top_idx]


def plot_ngrams(unigrams: list[tuple[str, int]], bigrams: list[tuple[str, int]], trigrams: list[tuple[str, int]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2))
    configs = [
        ("Top 15 Unigrams", unigrams, "#2E86AB"),
        ("Top 15 Bigrams", bigrams, "#A23B72"),
        ("Top 15 Trigrams", trigrams, "#F18F01"),
    ]
    for ax, (title, items, color) in zip(axes, configs):
        terms = [x[0] for x in items][::-1]
        vals = [x[1] for x in items][::-1]
        bars = ax.barh(terms, vals, color=color, alpha=0.88, edgecolor="#222222", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.015, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=8.5)
        ax.set_title(title)
        ax.set_xlabel("Document Frequency / Count")
        ax.set_xlim(0, max(vals) * 1.18)
        ax.grid(axis="y", visible=False)

    fig.suptitle("Most Frequent N-Grams in 2025 NVD CVE Corpus (Stopwords Removed)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_04_top_ngrams.png", bbox_inches="tight")
    plt.close(fig)


def plot_stopwords_and_vocab(top_stops: list[tuple[str, int]], vocab_stats: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Top 15 stopwords
    words = [w for w, _ in top_stops][::-1]
    counts = [c for _, c in top_stops][::-1]
    bars = axes[0].barh(words, counts, color="#5C6B73", alpha=0.9, edgecolor="#222222", linewidth=0.6)
    for b, v in zip(bars, counts):
        axes[0].text(v + max(counts) * 0.015, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=8.5)
    axes[0].set_title("Top 15 Most Frequent Stopwords in Raw CVE Text")
    axes[0].set_xlabel("Total Occurrences")
    axes[0].set_xlim(0, max(counts) * 1.18)
    axes[0].grid(axis="y", visible=False)

    # Right: Vocabulary & Token comparison
    metrics = ["Total Tokens\n(Thousands)", "Unique Vocabulary\n(Raw vs. No-Stop)", "Stopword Share\n(% of All Tokens)"]
    raw_vals = [
        vocab_stats["raw_total_tokens"] / 1000.0,
        vocab_stats["raw_vocab_size"] / 1000.0,
        vocab_stats["stopword_pct"],
    ]
    clean_vals = [
        vocab_stats["nonstop_total_tokens"] / 1000.0,
        vocab_stats["nonstop_vocab_size"] / 1000.0,
        100.0 - vocab_stats["stopword_pct"],
    ]
    x = np.arange(2)
    width = 0.34
    b1 = axes[1].bar(x - width / 2, raw_vals[:2], width, label="Raw Corpus", color="#3A86FF", edgecolor="#222222")
    b2 = axes[1].bar(x + width / 2, clean_vals[:2], width, label="Stopwords Removed", color="#FF006E", edgecolor="#222222")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Total Tokens\n(Thousands)", "Unique Vocabulary\n(Thousands)"])
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + max(raw_vals[:2]) * 0.02, f"{h:,.1f}k", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_title(
        f"Corpus Size & Vocabulary Reduction (Stopwords = {vocab_stats['stopword_pct']:.1f}% of Tokens)"
    )
    axes[1].set_ylabel("Count (Thousands)")
    axes[1].set_ylim(0, max(raw_vals[:2]) * 1.18)
    axes[1].legend(frameon=True)
    axes[1].grid(axis="x", visible=False)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_05_stopwords_and_vocab.png", bbox_inches="tight")
    plt.close(fig)


def plot_cooccurrence(df: pd.DataFrame, stop_words: set[str]) -> dict:
    """Compute window-5 word co-occurrence for key cybersecurity terms & plot Heatmap + Network."""
    # Curated + data-driven top security terms appearing in CVEs
    generic_ignore = stop_words | {
        "vulnerability", "version", "versions", "allows", "allow", "via", "using", "found",
        "affected", "affects", "affect", "classified", "prior", "before", "through", "lead", "leads",
        "cause", "causes", "issue", "flaw", "used", "use", "user", "users", "plugin", "wordpress",
        "parameter", "function", "file", "component", "page", "application", "server", "system",
        "data", "web", "due", "improper", "missing", "crafted", "may", "could", "also", "possible",
        "attacker", "attackers", "attack", "unknown", "part",
    }

    token_lists: list[list[str]] = []
    word_counts: Counter = Counter()
    for text in df["description"].astype(str):
        toks = [t for t in tokenize_simple(text) if t not in generic_ignore and len(t) >= 3]
        token_lists.append(toks)
        word_counts.update(set(toks))  # document frequency

    top_terms = [w for w, _ in word_counts.most_common(16)]
    term_set = set(top_terms)
    term_idx = {w: i for i, w in enumerate(top_terms)}
    co_mat = np.zeros((len(top_terms), len(top_terms)), dtype=int)
    pair_counts: Counter = Counter()

    window = 5
    for toks in token_lists:
        n = len(toks)
        for i, w1 in enumerate(toks):
            if w1 not in term_set:
                continue
            for j in range(i + 1, min(n, i + window + 1)):
                w2 = toks[j]
                if w2 in term_set and w2 != w1:
                    a, b = sorted((w1, w2))
                    pair_counts[(a, b)] += 1
                    co_mat[term_idx[w1], term_idx[w2]] += 1
                    co_mat[term_idx[w2], term_idx[w1]] += 1

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: Co-occurrence Heatmap
    co_df = pd.DataFrame(co_mat, index=top_terms, columns=top_terms)
    sns.heatmap(
        co_df,
        cmap="YlGnBu",
        annot=False,
        linewidths=0.4,
        linecolor="white",
        ax=axes[0],
        cbar_kws={"label": "Window-5 Co-occurrence Count"},
    )
    axes[0].set_title("Cybersecurity Term Co-occurrence Heatmap (Window = 5)")
    axes[0].tick_params(axis="x", rotation=45, labelsize=9)
    axes[0].tick_params(axis="y", rotation=0, labelsize=9)

    # Right: Co-occurrence Network Graph
    G = nx.Graph()
    for term in top_terms:
        G.add_node(term, freq=word_counts[term])
    top_edges = pair_counts.most_common(38)
    max_w = max((w for _, w in top_edges), default=1)
    for (u, v), w in top_edges:
        G.add_edge(u, v, weight=w)

    pos = nx.spring_layout(G, k=1.45, seed=SEED, weight="weight")
    node_sizes = [350 + (word_counts[n] / max(word_counts[t] for t in top_terms)) * 1650 for n in G.nodes()]
    edge_widths = [0.6 + (G[u][v]["weight"] / max_w) * 5.2 for u, v in G.edges()]
    edge_alphas = [0.22 + (G[u][v]["weight"] / max_w) * 0.65 for u, v in G.edges()]

    for (u, v), ew, ea in zip(G.edges(), edge_widths, edge_alphas):
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], width=ew, alpha=ea, edge_color="#2C5F8A", ax=axes[1])
    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=node_sizes,
        node_color="#FF6B35",
        alpha=0.88,
        edgecolors="#1F2937",
        linewidths=1.2,
        ax=axes[1],
    )
    nx.draw_networkx_labels(G, pos, font_size=9.2, font_weight="bold", font_color="#111827", ax=axes[1])
    axes[1].margins(0.16)
    axes[1].set_title("Security Term Co-occurrence Network (Top 38 Co-occurring Pairs)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_06_cooccurrence_network.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "top_security_terms": top_terms,
        "top_15_cooccurring_pairs": [
            {"pair": f"{u} + {v}", "count": int(c)} for (u, v), c in pair_counts.most_common(15)
        ],
    }


def plot_cwe_severity_heatmap(df: pd.DataFrame) -> list[dict]:
    valid_cwe = df[~df["cwe_id"].isin(["UNKNOWN", "NVD-CWE-noinfo", "NVD-CWE-Other", ""])]
    top_cwes = valid_cwe["cwe_id"].value_counts().head(15).index.tolist()
    sub = valid_cwe[valid_cwe["cwe_id"].isin(top_cwes)]

    ct = pd.crosstab(sub["cwe_id"], sub["severity"]).reindex(index=top_cwes, columns=LABELS, fill_value=0)
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100.0

    pretty_index = [CWE_LABELS.get(c, c) + f" (n={ct.loc[c].sum():,})" for c in ct.index]
    ct_pct.index = pretty_index

    annot = ct_pct.copy().astype(object)
    for r_idx, raw_cwe in enumerate(top_cwes):
        for c_idx, lbl in enumerate(LABELS):
            annot.iloc[r_idx, c_idx] = f"{ct_pct.iloc[r_idx, c_idx]:.1f}%\n({ct.loc[raw_cwe, lbl]})"

    fig, ax = plt.subplots(figsize=(10.5, 7.6))
    sns.heatmap(
        ct_pct,
        annot=annot,
        fmt="",
        cmap="YlOrRd",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Row Percentage (%)"},
        ax=ax,
        annot_kws={"size": 8.5},
    )
    ax.set_title("Top 15 CWE Weakness Categories vs. CVSS v3 Severity Distribution")
    ax.set_xlabel("CVSS v3 Severity Class")
    ax.set_ylabel("CWE Weakness Category")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "eda_07_cwe_severity_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    return [
        {
            "cwe_id": c,
            "label": CWE_LABELS.get(c, c),
            "total": int(ct.loc[c].sum()),
            "counts": {lbl: int(ct.loc[c, lbl]) for lbl in LABELS},
        }
        for c in top_cwes
    ]


def main() -> None:
    ensure_directories()
    print(f"[Phase 2] Loading clean corpus: {CLEAN_DATASET_PATH}")
    df = pd.read_parquet(CLEAN_DATASET_PATH)

    # Text length statistics
    df["char_count"] = df["description"].astype(str).str.len()
    df["word_count"] = df["description"].astype(str).str.split().str.len()
    df["sent_count"] = df["description"].astype(str).apply(lambda s: max(1, len(re.findall(r"[.!?]+", s))))

    en_stops = set(stopwords.words("english"))

    # Token & stopword statistics
    raw_token_counts: Counter = Counter()
    stop_token_counts: Counter = Counter()
    nonstop_token_counts: Counter = Counter()

    for desc in df["description"].astype(str):
        toks = tokenize_simple(desc)
        raw_token_counts.update(toks)
        for t in toks:
            if t in en_stops:
                stop_token_counts[t] += 1
            else:
                nonstop_token_counts[t] += 1

    raw_total_tokens = int(sum(raw_token_counts.values()))
    stop_total_tokens = int(sum(stop_token_counts.values()))
    nonstop_total_tokens = int(sum(nonstop_token_counts.values()))
    vocab_stats = {
        "raw_total_tokens": raw_total_tokens,
        "raw_vocab_size": len(raw_token_counts),
        "raw_ttr": round(len(raw_token_counts) / max(1, raw_total_tokens), 4),
        "stopword_total_tokens": stop_total_tokens,
        "stopword_pct": round(stop_total_tokens / max(1, raw_total_tokens) * 100.0, 2),
        "nonstop_total_tokens": nonstop_total_tokens,
        "nonstop_vocab_size": len(nonstop_token_counts),
        "nonstop_ttr": round(len(nonstop_token_counts) / max(1, nonstop_total_tokens), 4),
    }

    # N-grams
    stop_list = sorted(en_stops)
    top_unigrams = get_top_ngrams(df["description"], (1, 1), stop_list, top_k=15)
    top_bigrams = get_top_ngrams(df["description"], (2, 2), stop_list, top_k=15)
    top_trigrams = get_top_ngrams(df["description"], (3, 3), stop_list, top_k=15)
    top_stops = stop_token_counts.most_common(15)

    # Per-class length stats
    class_length_stats = {}
    for lbl in LABELS:
        sub = df[df["severity"] == lbl]
        class_length_stats[lbl] = {
            "count": int(len(sub)),
            "pct": round(len(sub) / len(df) * 100.0, 2),
            "cvss_mean": round(float(sub["cvss_v3"].mean()), 2),
            "word_mean": round(float(sub["word_count"].mean()), 2),
            "word_median": round(float(sub["word_count"].median()), 2),
            "word_std": round(float(sub["word_count"].std()), 2),
            "char_mean": round(float(sub["char_count"].mean()), 2),
        }

    # Generate all 7 figures
    print("[Phase 2] Generating 7 publication-ready 300 DPI EDA figures...")
    plot_class_and_cvss(df)
    print("  1/7 eda_01_class_distribution.png")
    plot_text_lengths(df)
    print("  2/7 eda_02_text_length_distribution.png")
    plot_wordclouds(df, en_stops)
    print("  3/7 eda_03_wordclouds_by_severity.png")
    plot_ngrams(top_unigrams, top_bigrams, top_trigrams)
    print("  4/7 eda_04_top_ngrams.png")
    plot_stopwords_and_vocab(top_stops, vocab_stats)
    print("  5/7 eda_05_stopwords_and_vocab.png")
    cooccur_stats = plot_cooccurrence(df, en_stops)
    print("  6/7 eda_06_cooccurrence_network.png")
    cwe_stats = plot_cwe_severity_heatmap(df)
    print("  7/7 eda_07_cwe_severity_heatmap.png")

    norm_dups = int(df["description"].str.lower().str.strip().duplicated().sum())
    exact_dups = int(df["description"].duplicated().sum())
    pct_under_128 = round(float((df["word_count"] <= MAX_SEQ_LEN).mean() * 100.0), 2)

    eda_summary = {
        "total_samples": int(len(df)),
        "exact_duplicate_descriptions": exact_dups,
        "normalized_duplicate_descriptions": norm_dups,
        "missing_values": {c: int(df[c].isna().sum()) for c in ["cve_id", "description", "cvss_v3", "severity", "cwe_id"]},
        "overall_text_length": {
            "word_mean": round(float(df["word_count"].mean()), 2),
            "word_median": round(float(df["word_count"].median()), 2),
            "word_std": round(float(df["word_count"].std()), 2),
            "word_min": int(df["word_count"].min()),
            "word_p95": round(float(np.percentile(df["word_count"], 95)), 1),
            "word_p99": round(float(np.percentile(df["word_count"], 99)), 1),
            "word_max": int(df["word_count"].max()),
            "char_mean": round(float(df["char_count"].mean()), 2),
            "char_median": round(float(df["char_count"].median()), 2),
            "sent_mean": round(float(df["sent_count"].mean()), 2),
            "pct_within_max_seq_len_128": pct_under_128,
        },
        "class_breakdown": class_length_stats,
        "vocabulary": vocab_stats,
        "top_15_stopwords": [{"word": w, "count": int(c)} for w, c in top_stops],
        "top_15_unigrams": [{"term": w, "count": int(c)} for w, c in top_unigrams],
        "top_15_bigrams": [{"term": w, "count": int(c)} for w, c in top_bigrams],
        "top_15_trigrams": [{"term": w, "count": int(c)} for w, c in top_trigrams],
        "cooccurrence": cooccur_stats,
        "top_15_cwes": cwe_stats,
    }

    out_json = RESULTS_DIR / "eda_stats.json"
    out_json.write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    print(f"[Phase 2] Saved EDA stats -> {out_json}")
    print(f"[Phase 2] Summary: mean words={eda_summary['overall_text_length']['word_mean']}, "
          f"median={eda_summary['overall_text_length']['word_median']}, "
          f"95th pct={eda_summary['overall_text_length']['word_p95']}, "
          f"<=128 words={pct_under_128}%")
    print(f"[Phase 2] Vocab: raw={vocab_stats['raw_vocab_size']:,}, "
          f"non-stop={vocab_stats['nonstop_vocab_size']:,}, "
          f"stopwords={vocab_stats['stopword_pct']}%")
    print(f"[Phase 2] Top 5 bigrams: {[x['term'] for x in eda_summary['top_15_bigrams'][:5]]}")
    print(f"[Phase 2] Top 5 co-occurring pairs: {[x['pair'] for x in cooccur_stats['top_15_cooccurring_pairs'][:5]]}")


if __name__ == "__main__":
    main()
