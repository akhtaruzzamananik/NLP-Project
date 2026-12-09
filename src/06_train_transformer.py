"""Phase 5B: Fine-Tune BERT Transformer (`sentence-transformers/all-MiniLM-L6-v2`) on CVE corpus.

Family 7 — Transformer-Based Models (BERT Architecture, 6 Layers, 12 Attention Heads, 22.7M params):
  - CPU & 8 GB RAM optimized: length-bucketed dynamic batching (`max_length=112`),
    layer-wise fine-tuning (top 4 transformer encoder layers + pooler + classifier head),
    AdamW with differential learning rates & linear warmup, smoothed class-weighted loss.
  - Saves fine-tuned weights locally to `models/bert_finetuned/` (for Phase 7 Attention XAI & Phase 8 App).
  - Merges results into `outputs/results/dl_transformer_results.json` and `preds_dl_transformer.npz`.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import time

from src.config import (
    CPU_TORCH_THREADS,
    FIGURES_DIR,
    HF_CACHE_DIR,
    ID2LABEL,
    LABEL2ID,
    LABELS,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    TRANSFORMER_MODEL_NAME,
    VAL_SPLIT_PATH,
    ensure_directories,
)
from src.dl_models import compute_smoothed_class_weights

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})

torch.set_num_threads(CPU_TORCH_THREADS)
BERT_MAX_LEN = 96  # Covers ~94% of 2025 CVE tokens (median=34 words) while keeping CPU attention brisk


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


def make_length_bucketed_batches(texts: list[str], batch_size: int, rng: np.random.Generator, shuffle: bool = True) -> list[np.ndarray]:
    """Group similar-length texts into batches (minimizes padding overhead 3x on CPU) and shuffle batch order."""
    lengths = np.array([len(t) for t in texts])
    if shuffle:
        # Add small noise so batches vary slightly across epochs while staying length-coherent
        noisy_order = np.argsort(lengths + rng.integers(-25, 26, size=len(lengths)))
    else:
        noisy_order = np.argsort(lengths)
    batches = [noisy_order[i : i + batch_size] for i in range(0, len(noisy_order), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches


@torch.inference_mode()
def predict_proba_bert(
    model: nn.Module,
    tokenizer,
    texts: list[str],
    batch_size: int = 32,
) -> tuple[np.ndarray, float]:
    model.eval()
    n = len(texts)
    order = np.argsort([len(t) for t in texts])
    sorted_texts = [texts[i] for i in order]
    probs_out = np.empty((n, len(LABELS)), dtype=np.float32)

    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        enc = tokenizer(
            sorted_texts[start:end],
            padding=True,
            truncation=True,
            max_length=BERT_MAX_LEN,
            return_tensors="pt",
        )
        logits = model(**enc).logits
        probs_out[order[start:end]] = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float32)

    ms_per_sample = round(((time.perf_counter() - t0) / max(1, n)) * 1000.0, 4)
    return probs_out, ms_per_sample


def plot_bert_curve(history: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    epochs = [h["epoch"] for h in history]

    axes[0].plot(epochs, [h["train_loss"] for h in history], "o-", color="#8E44AD", linewidth=2.2, label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], "s--", color="#E74C3C", linewidth=2.2, label="Validation Loss")
    axes[0].set_title("Fine-Tuned BERT (MiniLM-L6-v2) Loss Convergence")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].set_xticks(epochs)
    axes[0].legend(frameon=True)

    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], "o-", color="#2E86AB", linewidth=2.2, label="Val Macro-F1")
    axes[1].plot(epochs, [h["val_weighted_f1"] for h in history], "s-", color="#2ECC71", linewidth=2.2, label="Val Weighted-F1")
    axes[1].plot(epochs, [h["val_roc_auc"] for h in history], "^--", color="#F39C12", linewidth=2.0, label="Val Macro ROC-AUC")
    axes[1].set_title("Fine-Tuned BERT Validation Metrics per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(0.50, 0.96)
    axes[1].legend(frameon=True, loc="lower right")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "dl_02_bert_training_curve.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_directories()
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    train_df = pd.read_parquet(TRAIN_SPLIT_PATH)
    val_df = pd.read_parquet(VAL_SPLIT_PATH)
    test_df = pd.read_parquet(TEST_SPLIT_PATH)

    tr_texts = train_df["description"].astype(str).tolist()
    va_texts = val_df["description"].astype(str).tolist()
    te_texts = test_df["description"].astype(str).tolist()

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    print(f"[Phase 5B] Loading BERT Transformer ({TRANSFORMER_MODEL_NAME}) for 4-class fine-tuning...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(TRANSFORMER_MODEL_NAME, cache_dir=str(HF_CACHE_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(
        TRANSFORMER_MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        cache_dir=str(HF_CACHE_DIR),
    )

    # Freeze word embeddings + bottom 2 layers; fine-tune top 4 Transformer layers + pooler + classifier
    # (Reduces CPU backward cost ~40% while preventing overfitting on 8.2k domain samples)
    for name, param in model.named_parameters():
        if name.startswith("bert.embeddings.") or name.startswith("bert.encoder.layer.0.") or name.startswith("bert.encoder.layer.1."):
            param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total params: {total_params:,} | Trainable (top 4 layers + head): {trainable_params:,} ({trainable_params/total_params*100:.1f}%)", flush=True)

    # Differential learning rates: 5e-5 for pretrained BERT blocks, 3e-4 for classifier head
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and "classifier" not in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "classifier" in n]

    epochs = 3
    batch_size = 32
    steps_per_epoch = math.ceil(len(tr_texts) / batch_size)
    total_steps = steps_per_epoch * epochs

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 6e-5, "weight_decay": 0.01},
            {"params": head_params, "lr": 4e-4, "weight_decay": 0.01},
        ]
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    class_weights = compute_smoothed_class_weights(y_train, num_classes=len(LABELS), power=0.60)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_val_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict] = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.time()
        batches = make_length_bucketed_batches(tr_texts, batch_size=batch_size, rng=rng, shuffle=True)
        running_loss = 0.0

        for step_idx, b_idx in enumerate(batches, start=1):
            b_texts = [tr_texts[i] for i in b_idx]
            b_labels = torch.tensor(y_train[b_idx], dtype=torch.long)
            enc = tokenizer(
                b_texts,
                padding=True,
                truncation=True,
                max_length=BERT_MAX_LEN,
                return_tensors="pt",
            )
            optimizer.zero_grad()
            logits = model(**enc).logits
            loss = criterion(logits, b_labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

            if step_idx % 80 == 0 or step_idx == len(batches):
                print(
                    f"  [BERT] Epoch {epoch}/{epochs} | step {step_idx:3d}/{len(batches)} | "
                    f"loss={running_loss / step_idx:.4f} | elapsed={time.time() - ep_t0:.1f}s",
                    flush=True,
                )

        train_loss = running_loss / len(batches)
        val_prob, _ = predict_proba_bert(model, tokenizer, va_texts, batch_size=32)
        val_m = compute_metrics(y_val, val_prob)

        # Validation weighted CE loss
        val_probs_t = torch.from_numpy(np.clip(val_prob, 1e-7, 1.0))
        val_loss = float(nn.functional.nll_loss(torch.log(val_probs_t), torch.from_numpy(y_val), weight=class_weights).item())

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_macro_f1": val_m["macro_f1"],
            "val_weighted_f1": val_m["weighted_f1"],
            "val_acc": val_m["accuracy"],
            "val_roc_auc": val_m["roc_auc_macro"],
        })
        print(
            f"  --> [BERT Epoch {epoch} DONE] val_loss={val_loss:.4f} | Val Acc={val_m['accuracy']:.4f} | "
            f"Val Macro-F1={val_m['macro_f1']:.4f} | Val Wt-F1={val_m['weighted_f1']:.4f} | Val AUC={val_m['roc_auc_macro']:.4f}",
            flush=True,
        )

        if val_m["macro_f1"] > best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())

    train_sec = round(time.time() - t0, 2)
    model.load_state_dict(best_state)

    # Save fine-tuned model locally (gitignored due to ~90MB weight size) for Phase 7 & Phase 8
    bert_save_dir = MODELS_DIR / "bert_finetuned"
    bert_save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(bert_save_dir)
    tokenizer.save_pretrained(bert_save_dir)
    print(f"[Phase 5B] Saved fine-tuned BERT model locally -> {bert_save_dir}", flush=True)

    # Final Val & Test evaluation
    bert_val_prob, _ = predict_proba_bert(model, tokenizer, va_texts, batch_size=32)
    bert_test_prob, bert_inf_ms = predict_proba_bert(model, tokenizer, te_texts, batch_size=32)
    bert_val_m = compute_metrics(y_val, bert_val_prob)
    bert_test_m = compute_metrics(y_test, bert_test_prob)

    print(
        f"\n[BERT TEST] Acc={bert_test_m['accuracy']:.4f} | Macro-F1={bert_test_m['macro_f1']:.4f} | "
        f"Wt-F1={bert_test_m['weighted_f1']:.4f} | Macro ROC-AUC={bert_test_m['roc_auc_macro']:.4f} | "
        f"Train={train_sec:.1f}s | Inf={bert_inf_ms:.2f}ms/sample",
        flush=True,
    )

    plot_bert_curve(history)
    print("  Saved -> outputs/figures/dl_02_bert_training_curve.png", flush=True)

    bert_entry = {
        "key": "bert_finetuned",
        "model_name": "Fine-Tuned BERT (MiniLM-L6)",
        "family": "Transformer-Based (BERT)",
        "features": "End-to-End Subword Tokens (max_len=96)",
        "stage": "baseline",
        "backbone": TRANSFORMER_MODEL_NAME,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_time_sec": train_sec,
        "inference_ms_per_sample": bert_inf_ms,
        "val": bert_val_m,
        "test": bert_test_m,
        "history": history,
    }

    # Combine Phase 5A (TextCNN, BiLSTM-Attention) + Phase 5B (Fine-Tuned BERT)
    dl_list = json.loads((RESULTS_DIR / "dl_models_results.json").read_text(encoding="utf-8"))
    combined = dl_list + [bert_entry]
    (RESULTS_DIR / "dl_transformer_results.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    dl_npz = np.load(RESULTS_DIR / "preds_dl.npz")
    np.savez_compressed(
        RESULTS_DIR / "preds_dl_transformer.npz",
        textcnn_val_prob=dl_npz["textcnn_val_prob"],
        textcnn_test_prob=dl_npz["textcnn_test_prob"],
        bilstm_attention_val_prob=dl_npz["bilstm_attention_val_prob"],
        bilstm_attention_test_prob=dl_npz["bilstm_attention_test_prob"],
        bert_finetuned_val_prob=bert_val_prob,
        bert_finetuned_test_prob=bert_test_prob,
    )
    print("[Phase 5B] Merged all 3 DL & Transformer results -> outputs/results/dl_transformer_results.json", flush=True)
    del model
    gc.collect()


if __name__ == "__main__":
    main()
