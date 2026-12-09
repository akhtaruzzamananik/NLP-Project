"""Reusable PyTorch Deep Learning architectures for CVE Severity Classification.

Contains:
  - TextCNN (Multi-Kernel 1D-CNN, Kim 2014 style)
  - BiLSTMAttention (2-Layer Bidirectional LSTM + Additive Self-Attention pooling)
  - Sequence encoding & dynamic-padding collation utilities
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

PAD_IDX = 0
UNK_IDX = 1


def load_word2vec_embedding_matrix(vocab_path: Path, emb_path: Path) -> tuple[dict[str, int], np.ndarray]:
    """Load Phase 3 CVE Word2Vec vocab & embeddings with <PAD>=0 and <UNK>=1 prepended."""
    raw_vocab: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
    raw_emb: np.ndarray = np.load(emb_path).astype(np.float32)
    dim = raw_emb.shape[1]

    vocab = {"<PAD>": PAD_IDX, "<UNK>": UNK_IDX}
    for word, old_idx in raw_vocab.items():
        vocab[word] = old_idx + 2

    matrix = np.zeros((len(vocab), dim), dtype=np.float32)
    matrix[UNK_IDX] = raw_emb.mean(axis=0)
    matrix[2:] = raw_emb
    return vocab, matrix


def encode_texts(texts: list[str], vocab: dict[str, int], max_len: int = 128) -> list[list[int]]:
    encoded: list[list[int]] = []
    for text in texts:
        ids = [vocab.get(tok, UNK_IDX) for tok in str(text).split()[:max_len]]
        if not ids:
            ids = [UNK_IDX]
        encoded.append(ids)
    return encoded


class SequenceDataset(Dataset):
    def __init__(self, sequences: list[list[int]], labels: np.ndarray | None = None):
        self.sequences = sequences
        self.labels = labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        if self.labels is None:
            return self.sequences[idx], 0
        return self.sequences[idx], int(self.labels[idx])


def dynamic_pad_collate(batch: list[tuple[list[int], int]]):
    seqs, labels = zip(*batch)
    lengths = [len(s) for s in seqs]
    max_l = max(max(lengths), 5)  # minimum 5 so conv kernel size 5 never fails
    padded = torch.full((len(seqs), max_l), PAD_IDX, dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return padded, torch.tensor(lengths, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class TextCNN(nn.Module):
    """Multi-Kernel 1D Convolutional Neural Network for Text Classification (Kim, 2014)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        num_classes: int = 4,
        kernel_sizes: tuple[int, ...] = (3, 4, 5),
        num_filters: int = 96,
        dropout: float = 0.45,
        pretrained_embeddings: np.ndarray | None = None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
        self.embed_drop = nn.Dropout(0.20)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, kernel_size=k, padding=k // 2) for k in kernel_sizes]
        )
        self.norm = nn.LayerNorm(num_filters * len(kernel_sizes))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embed_drop(self.embedding(input_ids))  # [B, L, D]
        x = x.transpose(1, 2)  # [B, D, L]
        pooled = [torch.relu(conv(x)).max(dim=2).values for conv in self.convs]
        cat = self.norm(torch.cat(pooled, dim=1))
        return self.fc(self.dropout(cat))


class BiLSTMAttention(nn.Module):
    """2-Layer Bidirectional LSTM with Masked Additive Self-Attention for Interpretable NLP."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_dim: int = 96,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.40,
        pretrained_embeddings: np.ndarray | None = None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
        self.embed_drop = nn.Dropout(0.25)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        attn_dim = hidden_dim * 2
        self.attn_proj = nn.Linear(attn_dim, hidden_dim)
        self.attn_score = nn.Linear(hidden_dim, 1, bias=False)
        self.norm = nn.LayerNorm(attn_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(attn_dim, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor | None = None,
        return_attention: bool = False,
    ):
        mask = input_ids != PAD_IDX  # [B, L]
        x = self.embed_drop(self.embedding(input_ids))
        h, _ = self.lstm(x)  # [B, L, 2H]

        energy = self.attn_score(torch.tanh(self.attn_proj(h))).squeeze(-1)  # [B, L]
        energy = energy.masked_fill(~mask, -1e9)
        attn_weights = torch.softmax(energy, dim=1)  # [B, L]

        context = torch.bmm(attn_weights.unsqueeze(1), h).squeeze(1)  # [B, 2H]
        logits = self.fc(self.dropout(self.norm(context)))
        if return_attention:
            return logits, attn_weights
        return logits


def compute_smoothed_class_weights(y_train: np.ndarray, num_classes: int = 4, power: float = 0.60) -> torch.Tensor:
    """Compute power-smoothed inverse-frequency class weights for balanced neural optimization."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    raw_w = len(y_train) / (num_classes * np.maximum(counts, 1.0))
    smooth_w = np.power(raw_w, power)
    smooth_w = smooth_w / smooth_w.mean()
    return torch.tensor(smooth_w, dtype=torch.float32)
