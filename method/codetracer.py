from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    """Transformer watermark policy pi_phi: context -> switch logit and green logits."""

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


def green_mask_st_from_logits(
    green_logits: torch.Tensor,
    gamma: float,
    temperature: float = 1.0,
    add_gumbel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Straight-through differentiable green-list selection.

    CodeTracer optimizes token-set choices, not just the watermark switch.  The
    forward pass uses a hard top-k green list while the backward pass follows a
    temperature-controlled soft relaxation, optionally perturbed by Gumbel noise
    as in the paper's Gumbel-Top-k training path.
    """
    k = max(1, int(math.floor(gamma * green_logits.shape[-1])))
    scores = green_logits
    if add_gumbel:
        eps = torch.finfo(green_logits.dtype).eps if green_logits.is_floating_point() else 1e-6
        uniform = torch.rand_like(green_logits).clamp_(float(eps), 1.0 - float(eps))
        scores = green_logits - torch.log(-torch.log(uniform))

    top = torch.topk(scores, k=k, dim=-1).indices
    hard = torch.zeros_like(green_logits)
    hard.scatter_(dim=-1, index=top, value=1.0)

    temp = max(float(temperature), 1e-6)
    soft = F.softmax(scores / temp, dim=-1) * float(k)
    straight_through = hard + soft - soft.detach()
    return straight_through, hard.bool()


def align_mask_to_vocab(mask: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Match a policy mask to the model logit dimension.

    Some HuggingFace causal LMs pad their output embeddings beyond the tokenizer
    vocabulary. CodeTracer's learned policy only covers tokenizer ids; padded
    model-only rows should remain ungreen.
    """
    current = mask.shape[-1]
    if current == vocab_size:
        return mask
    if current > vocab_size:
        return mask[..., :vocab_size]
    pad_shape = (*mask.shape[:-1], vocab_size - current)
    padding = torch.zeros(pad_shape, dtype=mask.dtype, device=mask.device)
    return torch.cat([mask, padding], dim=-1)


def z_score(green_count: int, total: int, gamma: float) -> float:
    if total <= 0:
        return 0.0
    denom = math.sqrt(total * gamma * (1.0 - gamma))
    return float((green_count - total * gamma) / denom) if denom else 0.0


@torch.no_grad()
def detect_ids(policy: WatermarkPolicy, token_ids: list[int], pad_id: int, device: torch.device) -> dict:
    cfg = policy.cfg
    green_count = 0
    wm_positions = 0
    for idx, token_id in enumerate(token_ids):
        ctx = pad_context(token_ids[:idx], cfg.context_size, pad_id)
        ctx_tensor = torch.tensor([ctx], device=device)
        switch_logit, green_logits = policy(ctx_tensor)
        switch = torch.sigmoid(switch_logit).item() > cfg.switch_threshold
        if not switch:
            continue
        mask = green_mask_from_logits(green_logits, cfg.gamma)[0]
        wm_positions += 1
        if 0 <= token_id < mask.shape[0]:
            green_count += int(mask[token_id].item())
    z = z_score(green_count, wm_positions, cfg.gamma)
    return {
        "z_score": z,
        "watermarked_positions": wm_positions,
        "green_count": green_count,
        "green_fraction": green_count / wm_positions if wm_positions else 0.0,
        "detected": bool(z > cfg.z_threshold),
    }


def save_policy(path: str | Path, policy: WatermarkPolicy):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(policy.cfg), "state_dict": policy.state_dict()}, path)


def load_policy(path: str | Path, map_location="cpu") -> WatermarkPolicy:
    data = torch.load(path, map_location=map_location)
    cfg = CodeTracerConfig(**data["config"])
    policy = WatermarkPolicy(cfg)
    policy.load_state_dict(data["state_dict"])
    return policy


def write_jsonl(path: str | Path, rows: list[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
