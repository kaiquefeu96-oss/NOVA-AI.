"""Experimental, self-hosted NOVA Core character language model.

This module is deliberately separate from the production chat provider.
It becomes usable only after a checkpoint has been trained and supplied.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(n_embd, n_head, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        mask = torch.triu(torch.ones(length, length, device=x.device, dtype=torch.bool), diagonal=1)
        out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        return self.dropout(out)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))


class NovaCore(nn.Module):
    """Small decoder-only Transformer trained at character level."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        n_embd: int = 64,
        n_head: int = 4,
        n_layer: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*(Block(n_embd, n_head, dropout) for _ in range(n_layer)))
        self.final_norm = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        _, length = idx.shape
        if length > self.block_size:
            idx = idx[:, -self.block_size :]
            if targets is not None:
                targets = targets[:, -self.block_size :]
            length = idx.shape[1]
        positions = torch.arange(length, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        logits = self.lm_head(self.final_norm(self.blocks(x)))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 400, temperature: float = 0.8):
        for _ in range(max_new_tokens):
            context = idx[:, -self.block_size :]
            logits, _ = self(context)
            logits = logits[:, -1, :] / max(temperature, 0.05)
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


def load_nova_core(checkpoint_path: str | Path, device: str | None = None):
    """Load a trained checkpoint. Returns (model, vocabulary, device)."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"NOVA Core checkpoint not found: {path}")
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint: dict[str, Any] = torch.load(path, map_location=target_device, weights_only=False)
    config = checkpoint["config"]
    vocabulary = checkpoint["vocabulary"]
    model = NovaCore(vocab_size=len(vocabulary), **config).to(target_device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, vocabulary, target_device


def generate_text(model: NovaCore, vocabulary: dict[str, int], prompt: str, device: str, max_new_tokens: int = 300) -> str:
    reverse = {index: char for char, index in vocabulary.items()}
    unknown = vocabulary.get(" ", 0)
    encoded = [vocabulary.get(char, unknown) for char in prompt]
    if not encoded:
        encoded = [unknown]
    tokens = torch.tensor([encoded], dtype=torch.long, device=device)
    output = model.generate(tokens, max_new_tokens=max_new_tokens)
    return "".join(reverse[int(token)] for token in output[0].tolist())
