"""Phase 5A: Train & evaluate PyTorch Deep Learning models (TextCNN & BiLSTM-Attention).

Families covered:
  Family 5 — CNN for Text:       Multi-Kernel 1D-CNN (TextCNN, Word2Vec-initialized)
  Family 6 — RNN / LSTM / GRU:   2-Layer BiLSTM with Additive Self-Attention
"""

from __future__ import annotations

import copy
import json
import time

from src.config import (
    CPU_TORCH_THREADS,
    FIGURES_DIR,
    LABELS,
    MAX_SEQ_LEN,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
    ensure_directories,
)
from src.dl_models import (
    BiLSTMAttention,
    SequenceDataset,
    TextCNN,
    compute_smoothed_class_weights,
    dynamic_pad_collate,
    encode_texts,
    load_word2vec_embedding_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})

torch.set_num_threads(CPU_TORCH_THREADS)


def set_all_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    y_pred = np.argmax(y_prob, axis=1)
    per_p = precision_score(y_true, y_pred, average=None, zero_division=0)
    per_r = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_precision": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "weighted_recall": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc_macro": round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")), 4),
        "roc_auc_weighted": round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")), 4),
        "per_class_f1": {lbl: round(float(per_f1[i]), 4) for i, lbl in enumerate(LABELS)},
        "per_class_precision": {lbl: round(float(per_p[i]), 4) for i, lbl in enumerate(LABELS)},
        "per_class_recall": {lbl: round(float(per_r[i]), 4) for i, lbl in enumerate(LABELS)},
    }


@torch.inference_mode()
def predict_proba_dl(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, float]:
    model.eval()
    probs_all = []
    t0 = time.perf_counter()
    n_samples = 0
    for ids, lengths, _ in loader:
        logits = model(ids, lengths)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        probs_all.append(probs)
        n_samples += len(ids)
    ms_per_sample = round(((time.perf_counter() - t0) / max(1, n_samples)) * 1000.0, 4)
    return np.vstack(probs_all).astype(np.float32), ms_per_sample


def train_neural_model(
    model: nn.Module,
    name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_val: np.ndarray,
    class_weights: torch.Tensor,
    lr: float = 1.5e-3,
    max_epochs: int = 12,
    patience: int = 3,
) -> tuple[nn.Module, list[dict], float]:
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict] = []
    t0 = time.time()

    print(f"\n[Phase 5A] Training {name} (params={sum(p.numel() for p in model.parameters()):,})...", flush=True)
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for ids, lengths, labels in train_loader:
            optimizer.zero_grad()
            logits = model(ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        train_loss = total_loss / max(1, n_batches)
        val_prob, _ = predict_proba_dl(model, val_loader)
        val_pred = np.argmax(val_prob, axis=1)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        val_acc = float(accuracy_score(y_val, val_pred))

        # Validation loss
        model.eval()
        val_loss_sum = 0.0
        v_batches = 0
        with torch.inference_mode():
            for ids, lengths, labels in val_loader:
                val_loss_sum += float(criterion(model(ids, lengths), labels).item())
                v_batches += 1
        val_loss = val_loss_sum / max(1, v_batches)

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_macro_f1": round(val_f1, 4),
            "val_acc": round(val_acc, 4),
        })
        print(
            f"  [{name}] Epoch {epoch:2d}/{max_epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_macro_f1={val_f1:.4f} | val_acc={val_acc:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [{name}] Early stopping triggered at epoch {epoch} (best Val Macro-F1={best_val_f1:.4f})", flush=True)
                break

    model.load_state_dict(best_state)
    return model, history, round(time.time() - t0, 2)


def plot_dl_learning_curves(cnn_hist: list[dict], lstm_hist: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # Left: Train & Val Loss
    e_cnn = [h["epoch"] for h in cnn_hist]
    e_lstm = [h["epoch"] for h in lstm_hist]
    axes[0].plot(e_cnn, [h["train_loss"] for h in cnn_hist], "o-", color="#2E86AB", label="TextCNN Train Loss")
    axes[0].plot(e_cnn, [h["val_loss"] for h in cnn_hist], "o--", color="#2E86AB", alpha=0.75, label="TextCNN Val Loss")
    axes[0].plot(e_lstm, [h["train_loss"] for h in lstm_hist], "s-", color="#E67E22", label="BiLSTM-Attn Train Loss")
    axes[0].plot(e_lstm, [h["val_loss"] for h in lstm_hist], "s--", color="#E67E22", alpha=0.75, label="BiLSTM-Attn Val Loss")
    axes[0].set_title("Deep Learning Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].legend(frameon=True, fontsize=8.8)

    # Right: Validation Macro-F1 & Accuracy
    axes[1].plot(e_cnn, [h["val_macro_f1"] for h in cnn_hist], "o-", color="#2E86AB", linewidth=2.2, label="TextCNN Val Macro-F1")
    axes[1].plot(e_lstm, [h["val_macro_f1"] for h in lstm_hist], "s-", color="#E67E22", linewidth=2.2, label="BiLSTM-Attn Val Macro-F1")
    axes[1].plot(e_cnn, [h["val_acc"] for h in cnn_hist], "o:", color="#2E86AB", alpha=0.7, label="TextCNN Val Accuracy")
    axes[1].plot(e_lstm, [h["val_acc"] for h in lstm_hist], "s:", color="#E67E22", alpha=0.7, label="BiLSTM-Attn Val Accuracy")
    axes[1].set_title("Validation Macro-F1 & Accuracy Convergence")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.40, 0.85)
    axes[1].legend(frameon=True, fontsize=8.8)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "dl_01_learning_curves.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_directories()
    set_all_seeds(SEED)

    train_df = pd.read_parquet(TRAIN_SPLIT_PATH)
    val_df = pd.read_parquet(VAL_SPLIT_PATH)
    test_df = pd.read_parquet(TEST_SPLIT_PATH)

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    vocab, emb_matrix = load_word2vec_embedding_matrix(
        MODELS_DIR / "w2v_vocab.json", MODELS_DIR / "w2v_embeddings.npy"
    )
    print(f"[Phase 5A] Loaded CVE Word2Vec embedding matrix: {emb_matrix.shape}", flush=True)

    tr_seqs = encode_texts(train_df["lemma_text"].tolist(), vocab, MAX_SEQ_LEN)
    va_seqs = encode_texts(val_df["lemma_text"].tolist(), vocab, MAX_SEQ_LEN)
    te_seqs = encode_texts(test_df["lemma_text"].tolist(), vocab, MAX_SEQ_LEN)

    train_loader = DataLoader(SequenceDataset(tr_seqs, y_train), batch_size=64, shuffle=True, collate_fn=dynamic_pad_collate)
    val_loader = DataLoader(SequenceDataset(va_seqs, y_val), batch_size=128, shuffle=False, collate_fn=dynamic_pad_collate)
    test_loader = DataLoader(SequenceDataset(te_seqs, y_test), batch_size=128, shuffle=False, collate_fn=dynamic_pad_collate)

    class_weights = compute_smoothed_class_weights(y_train, num_classes=len(LABELS), power=0.60)
    print(f"[Phase 5A] Smoothed class weights (power=0.60): {np.round(class_weights.numpy(), 3).tolist()}", flush=True)

    # 1. TextCNN (Family 5: CNN for Text)
    set_all_seeds(SEED)
    cnn = TextCNN(
        vocab_size=len(vocab),
        embed_dim=emb_matrix.shape[1],
        num_classes=len(LABELS),
        kernel_sizes=(3, 4, 5),
        num_filters=96,
        dropout=0.45,
        pretrained_embeddings=emb_matrix,
    )
    cnn, cnn_hist, cnn_train_sec = train_neural_model(
        cnn, "TextCNN (1D-CNN)", train_loader, val_loader, y_val, class_weights, lr=2e-3, max_epochs=12, patience=3
    )
    cnn_val_prob, _ = predict_proba_dl(cnn, val_loader)
    cnn_test_prob, cnn_inf_ms = predict_proba_dl(cnn, test_loader)
    cnn_val_m = compute_metrics(y_val, cnn_val_prob)
    cnn_test_m = compute_metrics(y_test, cnn_test_prob)
    torch.save(
        {
            "state_dict": cnn.state_dict(),
            "config": {"vocab_size": len(vocab), "embed_dim": emb_matrix.shape[1], "num_classes": len(LABELS), "kernel_sizes": (3, 4, 5), "num_filters": 96, "dropout": 0.45},
        },
        MODELS_DIR / "textcnn_best.pt",
    )
    print(f"  [TextCNN TEST] Acc={cnn_test_m['accuracy']:.4f} | Macro-F1={cnn_test_m['macro_f1']:.4f} | Wt-F1={cnn_test_m['weighted_f1']:.4f} | AUC={cnn_test_m['roc_auc_macro']:.4f}", flush=True)

    # 2. BiLSTM-Attention (Family 6: RNN / LSTM / GRU)
    set_all_seeds(SEED)
    bilstm = BiLSTMAttention(
        vocab_size=len(vocab),
        embed_dim=emb_matrix.shape[1],
        hidden_dim=96,
        num_layers=2,
        num_classes=len(LABELS),
        dropout=0.40,
        pretrained_embeddings=emb_matrix,
    )
    bilstm, lstm_hist, lstm_train_sec = train_neural_model(
        bilstm, "BiLSTM-Attention", train_loader, val_loader, y_val, class_weights, lr=1.5e-3, max_epochs=12, patience=3
    )
    lstm_val_prob, _ = predict_proba_dl(bilstm, val_loader)
    lstm_test_prob, lstm_inf_ms = predict_proba_dl(bilstm, test_loader)
    lstm_val_m = compute_metrics(y_val, lstm_val_prob)
    lstm_test_m = compute_metrics(y_test, lstm_test_prob)
    torch.save(
        {
            "state_dict": bilstm.state_dict(),
            "config": {"vocab_size": len(vocab), "embed_dim": emb_matrix.shape[1], "hidden_dim": 96, "num_layers": 2, "num_classes": len(LABELS), "dropout": 0.40},
        },
        MODELS_DIR / "bilstm_attn_best.pt",
    )
    print(f"  [BiLSTM-Attention TEST] Acc={lstm_test_m['accuracy']:.4f} | Macro-F1={lstm_test_m['macro_f1']:.4f} | Wt-F1={lstm_test_m['weighted_f1']:.4f} | AUC={lstm_test_m['roc_auc_macro']:.4f}", flush=True)

    plot_dl_learning_curves(cnn_hist, lstm_hist)
    print("  Saved -> outputs/figures/dl_01_learning_curves.png", flush=True)

    dl_results = [
        {
            "key": "textcnn",
            "model_name": "TextCNN (1D-CNN)",
            "family": "CNN for Text (Deep Learning)",
            "features": "Word2Vec-Initialized Seq (100-d)",
            "stage": "baseline",
            "train_time_sec": cnn_train_sec,
            "inference_ms_per_sample": cnn_inf_ms,
            "val": cnn_val_m,
            "test": cnn_test_m,
            "history": cnn_hist,
        },
        {
            "key": "bilstm_attention",
            "model_name": "BiLSTM-Attention",
            "family": "RNN / LSTM (Deep Learning)",
            "features": "Word2Vec-Initialized Seq (100-d)",
            "stage": "baseline",
            "train_time_sec": lstm_train_sec,
            "inference_ms_per_sample": lstm_inf_ms,
            "val": lstm_val_m,
            "test": lstm_test_m,
            "history": lstm_hist,
        },
    ]

    (RESULTS_DIR / "dl_models_results.json").write_text(json.dumps(dl_results, indent=2), encoding="utf-8")
    np.savez_compressed(
        RESULTS_DIR / "preds_dl.npz",
        textcnn_val_prob=cnn_val_prob,
        textcnn_test_prob=cnn_test_prob,
        bilstm_attention_val_prob=lstm_val_prob,
        bilstm_attention_test_prob=lstm_test_prob,
    )
    print("[Phase 5A] Saved TextCNN & BiLSTM-Attention results and predictions!", flush=True)


if __name__ == "__main__":
    main()
