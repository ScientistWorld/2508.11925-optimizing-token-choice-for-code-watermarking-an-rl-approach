from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer


@dataclass
class CodeTracerConfig:
    vocab_size: int
    context_size: int = 2
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    ff_dim: int = 2048
    dropout: float = 0.2
    gamma: float = 0.5
    delta: float = 2.0
    switch_threshold: float = 0.5
    z_threshold: float = 4.0


class WatermarkPolicy(nn.Module):
    """Evaluator-side copy of the detector network.

    This intentionally lives in eval/ instead of importing method/ so scoring
    remains independent from the submitted generation implementation.
    """

    def __init__(self, cfg: CodeTracerConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_size, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.ff_dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.ln = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size + 1)

    def forward(self, ctx_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if ctx_ids.ndim == 1:
            ctx_ids = ctx_ids.unsqueeze(0)
        bsz, seq_len = ctx_ids.shape
        pos = torch.arange(seq_len, device=ctx_ids.device).unsqueeze(0).expand(bsz, -1)
        hidden = self.token_emb(ctx_ids) + self.pos_emb(pos)
        hidden = self.encoder(hidden)
        pooled = self.ln(hidden[:, -1])
        out = self.head(pooled)
        return out[:, 0], out[:, 1:]


def pad_context(ids: list[int], context_size: int, pad_id: int) -> list[int]:
    ctx = ids[-context_size:]
    if len(ctx) < context_size:
        ctx = [pad_id] * (context_size - len(ctx)) + ctx
    return ctx


def green_mask_from_logits(green_logits: torch.Tensor, gamma: float) -> torch.Tensor:
    k = max(1, int(math.floor(gamma * green_logits.shape[-1])))
    top = torch.topk(green_logits, k=k, dim=-1).indices
    mask = torch.zeros_like(green_logits, dtype=torch.bool)
    mask.scatter_(dim=-1, index=top, value=True)
    return mask


def z_score(green_count: int, total: int, gamma: float) -> float:
    if total <= 0:
        return 0.0
    denom = math.sqrt(total * gamma * (1.0 - gamma))
    return float((green_count - total * gamma) / denom) if denom else 0.0


class CodeTracerDetector:
    def __init__(self, policy_path: str | Path, tokenizer_path: str | Path, device: str = "cpu"):
        self.device = torch.device(device)
        data = torch.load(policy_path, map_location=self.device)
        cfg = CodeTracerConfig(**data["config"])
        self.policy = WatermarkPolicy(cfg).to(self.device)
        self.policy.load_state_dict(data["state_dict"])
        self.policy.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @torch.no_grad()
    def score_text(self, text: str) -> float:
        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        return self.score_token_ids(token_ids)

    @torch.no_grad()
    def score_token_ids(self, token_ids: list[int]) -> float:
        cfg = self.policy.cfg
        pad_id = self.tokenizer.pad_token_id
        green_count = 0
        wm_positions = 0
        for idx, token_id in enumerate(token_ids):
            ctx = pad_context(token_ids[:idx], cfg.context_size, pad_id)
            ctx_tensor = torch.tensor([ctx], device=self.device)
            switch_logit, green_logits = self.policy(ctx_tensor)
            if torch.sigmoid(switch_logit).item() <= cfg.switch_threshold:
                continue
            mask = green_mask_from_logits(green_logits, cfg.gamma)[0]
            wm_positions += 1
            if 0 <= token_id < mask.shape[0]:
                green_count += int(mask[token_id].item())
        return z_score(green_count, wm_positions, cfg.gamma)
