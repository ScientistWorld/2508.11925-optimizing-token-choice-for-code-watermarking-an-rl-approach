"""CodeTracer watermark policy pi_phi and the watermarked generation pi_{theta (+) phi}.

Paper mapping:
  * Eq. 1 / Alg. 1: l~_j = l_j + w * delta * 1[v_j in G], sampled at temperature 1.
  * Eq. 3: w = 1[w_phi > 0] + sigma(w_phi) - sg(sigma(w_phi))           (switch_st)
  * Eq. 4-6: G = top-k(l_phi + Gumbel), l_G = 1[v in G] + S(g) - sg(S(g)) (green_st)
  * App. B.2: optional "paired" green list (sorted l_phi, one green per pair).
  * Eq. 2 / Alg. 2: detection replays pi_phi on the released code tokens.

The policy file format (dict with 'config' and 'state_dict', loadable with
torch.load(weights_only=True)) is the gym's submission format.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn

GAMMA = 0.5
DELTA = 2.0
TEMPERATURE = 1.0
VOCAB_SIZE = 151665
EOS_IDS = (151643, 151645)
M32 = 0xFFFFFFFF
PAIR_SALT = 0x5EED1234
PREFILL_BUDGET = 64 * 384 * 384  # rows x padded_prompt_len^2 per generation batch


@dataclass
class PolicyConfig:
    vocab_size: int = VOCAB_SIZE
    context_size: int = 2
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    ff_dim: int = 2048
    dropout: float = 0.2
    green_rule: str = "topk"
    pair_key: int = 0
    gamma: float = GAMMA
    delta: float = DELTA
    switch_threshold: float = 0.5


class WatermarkPolicy(nn.Module):
    """Pre-norm transformer over the last c tokens -> (w_phi, l_phi) (paper App. C.3)."""

    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        self.context_size = cfg.context_size
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_size, cfg.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads, dim_feedforward=cfg.ff_dim, dropout=cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size + 1)

    def forward(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(ctx.shape[1], device=ctx.device).unsqueeze(0)
        hidden = self.encoder(self.token_emb(ctx) + self.pos_emb(pos))
        out = self.head(self.ln(hidden[:, -1]))
        return out[:, 0], out[:, 1:]


def save_policy(path, policy: WatermarkPolicy) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().float().contiguous() for k, v in policy.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save({"config": asdict(policy.cfg), "state_dict": state}, tmp)
    tmp.replace(path)


def load_policy(path, map_location="cpu") -> WatermarkPolicy:
    obj = torch.load(path, map_location=map_location, weights_only=True)
    cfg = PolicyConfig(**{k: v for k, v in obj["config"].items() if k in PolicyConfig.__dataclass_fields__})
    policy = WatermarkPolicy(cfg)
    policy.load_state_dict(obj["state_dict"])
    return policy


# ----------------------------------------------------------------------------------------
# deterministic integer hashing (noise and pair keys)


def _mix(x: torch.Tensor) -> torch.Tensor:
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & M32
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & M32
    return x ^ (x >> 16)


def combine(h: torch.Tensor, x) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        x = torch.full_like(h, int(x) & M32)
    return _mix(h ^ ((_mix(x & M32) + 0x9E3779B9 + ((h << 6) & M32) + (h >> 2)) & M32))


def seed_for(salt: int, *parts: int) -> int:
    h = torch.tensor([salt & M32], dtype=torch.int64)
    for p in parts:
        h = combine(h, int(p))
    return int(h.item())


def gumbel(seeds: torch.Tensor, steps: torch.Tensor, width: int) -> torch.Tensor:
    """Gumbel(0,1) noise [N, width]; row i depends only on (seeds[i], steps[i], token id)."""
    h = combine(seeds, steps)
    ids = torch.arange(width, device=seeds.device, dtype=torch.int64)
    hv = combine(h[:, None].expand(-1, width), ids[None, :].expand(seeds.shape[0], -1))
    u = ((hv >> 8).to(torch.float64) + 0.5) / 16777216.0  # float32 would round the top value to u = 1
    return (-torch.log(-torch.log(u))).to(torch.float32)


def context_hash(ctx: torch.Tensor, key: int) -> torch.Tensor:
    h = torch.full((ctx.shape[0],), (PAIR_SALT ^ key) & M32, dtype=torch.int64, device=ctx.device)
    for j in range(ctx.shape[1]):
        h = combine(h, ctx[:, j].to(torch.int64))
    return h


# ----------------------------------------------------------------------------------------
# green lists


def green_mask(scores: torch.Tensor, ctx: torch.Tensor, cfg: PolicyConfig) -> torch.Tensor:
    """Hard green mask [N, V] from (possibly Gumbel-perturbed) policy logits."""
    n, vocab = scores.shape
    order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    if cfg.green_rule == "topk":
        k = int(math.floor(GAMMA * vocab))
        mask = torch.zeros_like(scores, dtype=torch.bool)
        mask.scatter_(1, order[:, :k], True)
        return mask
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(vocab, device=order.device).unsqueeze(0).expand(n, -1).contiguous())
    h = context_hash(ctx, cfg.pair_key)
    bits = combine(h[:, None].expand(-1, vocab), ranks // 2) & 1
    return (ranks % 2) == bits


def token_green(scores: torch.Tensor, tokens: torch.Tensor, ctx: torch.Tensor, cfg: PolicyConfig) -> torch.Tensor:
    vocab = scores.shape[1]
    lt = scores.gather(1, tokens[:, None])
    ids = torch.arange(vocab, device=scores.device)
    rank = (scores > lt).sum(1) + ((scores == lt) & (ids[None, :] < tokens[:, None])).sum(1)
    if cfg.green_rule == "topk":
        return rank < int(math.floor(GAMMA * vocab))
    h = context_hash(ctx, cfg.pair_key)
    return (rank % 2) == (combine(h, rank // 2) & 1)


def green_st(scores: torch.Tensor, ctx: torch.Tensor, cfg: PolicyConfig, tau: float = 1.0) -> torch.Tensor:
    """Eq. 6: hard membership forward, soft top-k relaxation backward.

    S(g)_j = sigmoid((g_j - t_k) / tau), t_k = midpoint between the k-th and
    (k+1)-th largest perturbed logit: the large-k limit of the Gumbel-softmax
    top-k relaxation (Xie & Ermon, 2019). For the paired rule membership is not
    monotone in l_phi, so only the hard mask is used (no l_phi gradient).
    """
    if cfg.green_rule != "topk":
        return green_mask(scores.detach(), ctx, cfg).float()
    k = int(math.floor(GAMMA * scores.shape[1]))
    vals, order = torch.sort(scores.detach(), dim=-1, descending=True, stable=True)
    hard = torch.zeros_like(scores)
    hard.scatter_(1, order[:, :k], 1.0)
    thr = 0.5 * (vals[:, k - 1] + vals[:, k])
    soft = torch.sigmoid((scores - thr[:, None]) / tau)
    return hard + soft - soft.detach()


def z_score(green: float, total: float) -> float:
    if total <= 0:
        return 0.0
    return (green - GAMMA * total) / math.sqrt(total * GAMMA * (1.0 - GAMMA))


@torch.no_grad()
def detect(policy: WatermarkPolicy, token_lists: list[list[int]], pad_id: int, device, chunk: int = 1024) -> list[float]:
    """Alg. 2: z-score of each released token sequence (context pad-filled at the start)."""
    c = policy.cfg.context_size
    ctxs, toks, owner = [], [], []
    for idx, ids in enumerate(token_lists):
        padded = [pad_id] * c + list(ids)
        for t, tok in enumerate(ids):
            if 0 <= tok < VOCAB_SIZE:
                ctxs.append(padded[t:t + c])
                toks.append(tok)
                owner.append(idx)
    n = len(token_lists)
    on = torch.zeros(n, dtype=torch.float64)
    green = torch.zeros(n, dtype=torch.float64)
    for s in range(0, len(toks), chunk):
        cb = torch.tensor(ctxs[s:s + chunk], dtype=torch.long, device=device)
        tb = torch.tensor(toks[s:s + chunk], dtype=torch.long, device=device)
        ob = torch.tensor(owner[s:s + chunk], dtype=torch.long)
        sw, gl = policy(cb)
        is_on = (sw > 0).cpu()
        is_green = token_green(gl.float(), tb, cb, policy.cfg).cpu() & is_on
        on.index_add_(0, ob, is_on.double())
        green.index_add_(0, ob, is_green.double())
    return [z_score(green[i].item(), on[i].item()) for i in range(n)]


# ----------------------------------------------------------------------------------------
# released code (same rule as the gym's evaluator)

_MBPP_KEEP = ("def ", "import ", "from ", "@", "class ", "#")


def released_span(text: str, kind: str) -> tuple[int, int, bool]:
    if kind == "humaneval":
        m = re.search(r"\n(?=\S)", "\n" + text)
        if m is None:
            return 0, len(text), False
        return 0, max(0, m.start() - 1), True
    lines = text.splitlines(keepends=True)
    start = 0
    if lines and lines[0].lstrip().startswith("```"):
        start = len(lines[0])
        lines = lines[1:]
    pos = start
    for line in lines:
        if line.strip() and not line[0].isspace() and not line.startswith(_MBPP_KEEP):
            return start, pos, True
        pos += len(line)
    return start, len(text), False


def trim(text: str, kind: str) -> str:
    s, e, _ = released_span(text, kind)
    return text[s:e]


def should_stop(text: str, kind: str) -> bool:
    if kind == "humaneval":
        return released_span(text, kind)[2]
    return released_span(text[: text.rfind("\n") + 1], kind)[2]


def code_token_range(tokenizer, ids: list[int], text: str, kind: str) -> tuple[int, int]:
    """Indices [lo, hi) of generated tokens that overlap the released code."""
    start, end, _ = released_span(text, kind)
    plen = lambda i: len(tokenizer.decode(ids[:i], skip_special_tokens=True))

    def first(pred) -> int:
        lo, hi = 0, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if pred(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo

    lo = first(lambda i: plen(i + 1) > start) if start > 0 else 0
    hi = first(lambda i: plen(i) >= end) if end > 0 else 0
    return min(lo, hi), hi


# ----------------------------------------------------------------------------------------
# generation with the composite policy


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], kinds: list[str], sample_seeds: list[int], policy=None,
             green_seeds: list[int] | None = None, max_new_tokens: int = 256, batch_size: int = 64,
             record: bool = False) -> list[dict]:
    """Sample one completion per prompt.

    green_seeds=None -> deterministic green lists (Alg. 1, deployment). Otherwise
    G is drawn by Gumbel-top-k on l_phi (training exploration, Eq. 4-5).
    Returns dicts with ids (generated tokens, no EOS), text (raw decode) and,
    if record, per-step switch / sampled-token-green flags.
    """
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    enc = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: (len(enc[i]), i))
    results: list[dict] = [None] * len(prompts)  # type: ignore[list-item]
    batches, cur = [], []
    for i in order:  # bound rows x padded_len^2 so eager-attention prefill memory stays small
        if cur and (len(cur) + 1 > batch_size or (len(cur) + 1) * len(enc[i]) ** 2 > PREFILL_BUDGET):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    for rows in batches:
        bsz = len(rows)
        max_len = max(len(enc[i]) for i in rows)
        ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attn = torch.zeros((bsz, max_len), dtype=torch.long)
        for r, i in enumerate(rows):
            ids[r, max_len - len(enc[i]):] = torch.tensor(enc[i])
            attn[r, max_len - len(enc[i]):] = 1
        ids, attn = ids.to(device), attn.to(device)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        s_seeds = torch.tensor([sample_seeds[i] for i in rows], dtype=torch.int64, device=device)
        g_seeds = None if green_seeds is None else torch.tensor([green_seeds[i] for i in rows], dtype=torch.int64, device=device)
        out = model.model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=True)
        past = out.past_key_values
        logits = model.lm_head(out.last_hidden_state[:, -1, :]).float()
        seqs = ids
        gen = [[] for _ in rows]
        on_rec = [[] for _ in rows]
        green_rec = [[] for _ in rows]
        done = [False] * bsz
        last_pos = pos[:, -1]
        for step in range(max_new_tokens):
            step_t = torch.full((bsz,), step, dtype=torch.int64, device=device)
            mask = None
            if policy is not None:
                ctx = seqs[:, -policy.cfg.context_size:]
                sw, gl = policy(ctx)
                on = sw > 0
                scores = gl.float() if g_seeds is None else gl.float() + gumbel(g_seeds, step_t, VOCAB_SIZE)
                mask = green_mask(scores, ctx, policy.cfg)
                logits[:, :VOCAB_SIZE] += DELTA * (mask & on[:, None]).float()
            nxt = (logits[:, :VOCAB_SIZE] / TEMPERATURE + gumbel(s_seeds, step_t, VOCAB_SIZE)).argmax(-1)
            done_t = torch.tensor(done, dtype=torch.bool, device=device)
            nxt = torch.where(done_t, torch.full_like(nxt, pad_id), nxt)
            nxt_l = nxt.tolist()
            if record and policy is not None:
                on_l = on.tolist()
                gr_l = mask.gather(1, nxt.clamp(max=VOCAB_SIZE - 1)[:, None])[:, 0].tolist()
            for r in range(bsz):
                if done[r]:
                    continue
                if nxt_l[r] in EOS_IDS:
                    done[r] = True
                    continue
                gen[r].append(nxt_l[r])
                if record and policy is not None:
                    on_rec[r].append(bool(on_l[r]))
                    green_rec[r].append(bool(gr_l[r]))
            if step % 8 == 7:
                for r, i in enumerate(rows):
                    if not done[r] and should_stop(tokenizer.decode(gen[r], skip_special_tokens=True), kinds[i]):
                        done[r] = True
            if all(done) or step == max_new_tokens - 1:
                break
            seqs = torch.cat([seqs, nxt[:, None]], dim=1)
            attn = torch.cat([attn, torch.ones((bsz, 1), dtype=attn.dtype, device=device)], dim=1)
            last_pos = last_pos + 1
            out = model.model(input_ids=nxt[:, None], attention_mask=attn, position_ids=last_pos[:, None],
                              past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = model.lm_head(out.last_hidden_state[:, -1, :]).float()
        for r, i in enumerate(rows):
            results[i] = {
                "prompt_ids": enc[i],
                "ids": gen[r],
                "text": tokenizer.decode(gen[r], skip_special_tokens=True),
                "on": on_rec[r],
                "green": green_rec[r],
            }
    return results


def load_generator(model_dir, device, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, dtype=dtype, attn_implementation="eager"
    )
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer
