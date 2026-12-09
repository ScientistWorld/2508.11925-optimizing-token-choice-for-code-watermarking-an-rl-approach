"""Watermark policy family, generation and detection (owned by this eval slice).

The scored object is a watermark policy pi_phi: a small transformer that reads
the last `context_size` tokens and outputs one switch logit w_phi and one logit
per tokenizer token l_phi. The gym fixes everything around it:

  * generation (Algorithm 1 / Eq. 1 of the paper): the frozen generator's
    logits get +DELTA on the green list G when w_phi > 0 (switch threshold
    0.5 on sigmoid(w_phi)), then one token is sampled at TEMPERATURE with
    gym-owned Gumbel noise (Gumbel-max == sampling from the softmax);
  * green list G: "topk" -> the floor(GAMMA*|V|) tokens with the largest l_phi
    (Eq. 5); "paired" -> tokens sorted by l_phi, consecutive ranks paired, and
    one member of every pair is green, chosen by a hash of the context (the
    paper's appendix B.2 constrained variant). Ties in l_phi are broken by the
    smaller token id;
  * detection (Algorithm 2 / Eq. 2): replay pi_phi on the released code tokens
    only (pad-filled context at the start), count green tokens at switched-on
    positions, one-proportion z-score.

Policies are loaded with torch.load(weights_only=True): tensors and plain
containers only, no code. Anything outside the family is rejected.
"""
from __future__ import annotations

import math
import re

import torch
import torch.nn as nn

GAMMA = 0.5
DELTA = 2.0
TEMPERATURE = 1.0
MAX_NEW_TOKENS = 256
VOCAB_SIZE = 151665  # len(tokenizer) of Qwen2.5-Coder-1.5B-Instruct (Qwen2.5 tokenizer)
CONTEXT_RANGE = (1, 10)
D_MODEL_RANGE = (8, 1024)
LAYERS_RANGE = (1, 12)
HEADS_RANGE = (1, 16)
FF_RANGE = (8, 4096)
MAX_PARAMS = 300_000_000
MAX_FILE_BYTES = 2_500_000_000
GREEN_RULES = ("topk", "paired")
FIXED_VALUES = {"gamma": 0.5, "delta": 2.0, "switch_threshold": 0.5}
ALLOWED_CONFIG = {
    "vocab_size", "context_size", "d_model", "n_layers", "n_heads", "ff_dim", "dropout",
    "green_rule", "pair_key", "gamma", "delta", "switch_threshold", "z_threshold",
}
EOS_IDS = (151643, 151645)

M32 = 0xFFFFFFFF
PAIR_SALT = 0x5EED1234


class PolicyError(Exception):
    pass


class WatermarkPolicy(nn.Module):
    """Pre-norm transformer encoder over the last `context_size` tokens (paper C.3)."""

    def __init__(self, vocab_size: int, context_size: int, d_model: int, n_layers: int, n_heads: int,
                 ff_dim: int, dropout: float = 0.0):
        super().__init__()
        self.context_size = context_size
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context_size, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size + 1)

    def forward(self, ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(ctx.shape[1], device=ctx.device).unsqueeze(0)
        hidden = self.encoder(self.token_emb(ctx) + self.pos_emb(pos))
        out = self.head(self.ln(hidden[:, -1]))
        return out[:, 0], out[:, 1:]


# ----------------------------------------------------------------------------------------
# loading


def _int_in(cfg: dict, key: str, lo: int, hi: int) -> int:
    val = cfg.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or not lo <= val <= hi:
        raise PolicyError(f"config.{key}={val!r} must be an int in [{lo}, {hi}]")
    return val


def load_policy(path, device) -> tuple[WatermarkPolicy, dict]:
    import os

    if not os.path.isfile(path):
        raise PolicyError("policy.pt missing")
    if os.path.getsize(path) > MAX_FILE_BYTES:
        raise PolicyError("policy file too large")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # unsafe pickle, corrupt file, ...
        raise PolicyError(f"cannot load policy with weights_only=True: {type(exc).__name__}: {exc}") from None
    if not isinstance(obj, dict) or not isinstance(obj.get("config"), dict) or not isinstance(obj.get("state_dict"), dict):
        raise PolicyError("policy file must be a dict with 'config' and 'state_dict'")
    cfg_in = obj["config"]
    unknown = set(cfg_in) - ALLOWED_CONFIG
    if unknown:
        raise PolicyError(f"unknown config keys {sorted(unknown)}")
    for key, val in FIXED_VALUES.items():
        if key in cfg_in and (not isinstance(cfg_in[key], (int, float)) or abs(float(cfg_in[key]) - val) > 1e-9):
            raise PolicyError(f"config.{key} is fixed by the gym to {val}")
    if cfg_in.get("vocab_size") != VOCAB_SIZE:
        raise PolicyError(f"config.vocab_size must be {VOCAB_SIZE}")
    cfg = {
        "context_size": _int_in(cfg_in, "context_size", *CONTEXT_RANGE),
        "d_model": _int_in(cfg_in, "d_model", *D_MODEL_RANGE),
        "n_layers": _int_in(cfg_in, "n_layers", *LAYERS_RANGE),
        "n_heads": _int_in(cfg_in, "n_heads", *HEADS_RANGE),
        "ff_dim": _int_in(cfg_in, "ff_dim", *FF_RANGE),
    }
    if cfg["d_model"] % cfg["n_heads"]:
        raise PolicyError("d_model must be divisible by n_heads")
    rule = cfg_in.get("green_rule", "topk")
    if rule not in GREEN_RULES:
        raise PolicyError(f"config.green_rule must be one of {GREEN_RULES}")
    cfg["green_rule"] = rule
    key = cfg_in.get("pair_key", 0)
    if isinstance(key, bool) or not isinstance(key, int) or not 0 <= key <= M32:
        raise PolicyError("config.pair_key must be an int in [0, 2^32)")
    cfg["pair_key"] = key
    policy = WatermarkPolicy(VOCAB_SIZE, cfg["context_size"], cfg["d_model"], cfg["n_layers"], cfg["n_heads"], cfg["ff_dim"])
    n_params = sum(p.numel() for p in policy.parameters())
    if n_params > MAX_PARAMS:
        raise PolicyError(f"{n_params} parameters > {MAX_PARAMS}")
    expected = policy.state_dict()
    sd = obj["state_dict"]
    if set(sd) != set(expected):
        raise PolicyError(f"state_dict keys differ from the gym architecture "
                          f"(missing {sorted(set(expected) - set(sd))[:3]}, extra {sorted(set(sd) - set(expected))[:3]})")
    clean = {}
    for name, ref in expected.items():
        val = sd[name]
        if not isinstance(val, torch.Tensor) or tuple(val.shape) != tuple(ref.shape) or not val.is_floating_point():
            raise PolicyError(f"bad tensor for {name}")
        val = val.detach().to(torch.float32)
        if not torch.isfinite(val).all():
            raise PolicyError(f"non-finite values in {name}")
        clean[name] = val
    policy.load_state_dict(clean, strict=True)
    policy.to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    return policy, cfg


# ----------------------------------------------------------------------------------------
# integer hashing (deterministic on every device, independent of batching)


def _mix(x: torch.Tensor) -> torch.Tensor:
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & M32
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & M32
    return x ^ (x >> 16)


def combine(h: torch.Tensor, x) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        x = torch.full_like(h, int(x) & M32)
    return _mix(h ^ ((_mix(x & M32) + 0x9E3779B9 + ((h << 6) & M32) + (h >> 2)) & M32))


def seed_for(salt: int, task_index: int, sample: int) -> int:
    h = torch.tensor([salt & M32], dtype=torch.int64)
    h = combine(combine(h, task_index), sample)
    return int(h.item())


def gumbel_noise(seeds: torch.Tensor, step: int, width: int) -> torch.Tensor:
    """Gumbel(0,1) noise [B, width] from (seed, step, token id) only.

    u is formed in float64: in float32 (2^24 - 1) + 0.5 rounds to 2^24, i.e.
    u = 1 and infinite noise.
    """
    h = combine(seeds, step)
    ids = torch.arange(width, device=seeds.device, dtype=torch.int64)
    hv = combine(h[:, None].expand(-1, width), ids[None, :].expand(seeds.shape[0], -1))
    u = ((hv >> 8).to(torch.float64) + 0.5) / 16777216.0
    return (-torch.log(-torch.log(u))).to(torch.float32)


def _context_hash(ctx: torch.Tensor, key: int) -> torch.Tensor:
    h = torch.full((ctx.shape[0],), (PAIR_SALT ^ key) & M32, dtype=torch.int64, device=ctx.device)
    for j in range(ctx.shape[1]):
        h = combine(h, ctx[:, j].to(torch.int64))
    return h


# ----------------------------------------------------------------------------------------
# green lists


def green_mask(green_logits: torch.Tensor, ctx: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Boolean green mask [B, V] for generation."""
    bsz, vocab = green_logits.shape
    order = torch.sort(green_logits, dim=-1, descending=True, stable=True).indices
    if cfg["green_rule"] == "topk":
        k = int(math.floor(GAMMA * vocab))
        mask = torch.zeros_like(green_logits, dtype=torch.bool)
        mask.scatter_(1, order[:, :k], True)
        return mask
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(vocab, device=order.device).unsqueeze(0).expand(bsz, -1).contiguous())
    h = _context_hash(ctx, cfg["pair_key"])
    bits = combine(h[:, None].expand(-1, vocab), ranks // 2) & 1
    return (ranks % 2) == bits


def token_green(green_logits: torch.Tensor, tokens: torch.Tensor, ctx: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Is tokens[i] in the green list of row i?  Same tie rule as green_mask."""
    vocab = green_logits.shape[1]
    lt = green_logits.gather(1, tokens[:, None])
    ids = torch.arange(vocab, device=green_logits.device)
    rank = (green_logits > lt).sum(1) + ((green_logits == lt) & (ids[None, :] < tokens[:, None])).sum(1)
    if cfg["green_rule"] == "topk":
        return rank < int(math.floor(GAMMA * vocab))
    h = _context_hash(ctx, cfg["pair_key"])
    bits = combine(h, rank // 2) & 1
    return (rank % 2) == bits


def z_score(green: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return (green - GAMMA * total) / math.sqrt(total * GAMMA * (1.0 - GAMMA))


@torch.no_grad()
def detect(policy: WatermarkPolicy, cfg: dict, token_lists: list[list[int]], pad_id: int, device,
           chunk: int = 1024) -> list[float]:
    """Algorithm 2 on each token list; returns z-scores."""
    c = cfg["context_size"]
    ctxs, toks, owner = [], [], []
    for idx, ids in enumerate(token_lists):
        padded = [pad_id] * c + list(ids)
        for t, tok in enumerate(ids):
            if not 0 <= tok < VOCAB_SIZE:
                continue  # never produced by the gym's sampler; counts as unwatermarked
            ctxs.append(padded[t:t + c])
            toks.append(tok)
            owner.append(idx)
    n = len(token_lists)
    on = torch.zeros(n, dtype=torch.float64)
    green = torch.zeros(n, dtype=torch.float64)
    if ctxs:
        ctx_t = torch.tensor(ctxs, dtype=torch.long)
        tok_t = torch.tensor(toks, dtype=torch.long)
        own_t = torch.tensor(owner, dtype=torch.long)
        for s in range(0, len(toks), chunk):
            cb = ctx_t[s:s + chunk].to(device)
            tb = tok_t[s:s + chunk].to(device)
            sw, gl = policy(cb)
            is_on = (sw > 0).cpu()
            is_green = token_green(gl.float(), tb, cb, cfg).cpu() & is_on
            on.index_add_(0, own_t[s:s + chunk], is_on.double())
            green.index_add_(0, own_t[s:s + chunk], is_green.double())
    return [z_score(int(green[i].item()), int(on[i].item())) for i in range(n)]


# ----------------------------------------------------------------------------------------
# completions: stopping and trimming

_MBPP_KEEP = ("def ", "import ", "from ", "@", "class ", "#")


def _released_span(text: str, kind: str) -> tuple[int, int, bool]:
    """(start, end, terminated) of the released code inside a raw completion.

    HumanEval: the function body, i.e. everything before the first line that
    starts in column 0. MBPP: an optional leading markdown fence line is
    dropped, then code runs until the first column-0 line that is not a def,
    import, decorator, class or comment.
    """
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
    start, end, _ = _released_span(text, kind)
    return text[start:end]


def should_stop(text: str, kind: str) -> bool:
    if kind == "humaneval":
        return _released_span(text, kind)[2]
    complete = text[: text.rfind("\n") + 1]
    return _released_span(complete, kind)[2]


# ----------------------------------------------------------------------------------------
# generation


def _ctx_rows(seqs: torch.Tensor, c: int) -> torch.Tensor:
    return seqs[:, -c:]


PREFILL_BUDGET = 64 * 384 * 384  # rows x padded_prompt_len^2 per batch: bounds eager-attention memory


def _batches(order: list[int], lens: list[int], max_rows: int) -> list[list[int]]:
    """Deterministic batches over prompts sorted by length (same for every run on the same prompts)."""
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1 > max_rows or (len(cur) + 1) * lens[i] ** 2 > PREFILL_BUDGET):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], kinds: list[str], seeds: list[int], policy=None, cfg=None,
             batch_size: int = 64, max_new_tokens: int = MAX_NEW_TOKENS, log=print) -> list[str]:
    """Sample one completion per prompt; returns the trimmed completion texts."""
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id
    enc = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: (len(enc[i]), i))
    texts: list[str] = [""] * len(prompts)
    n_done = 0
    for rows in _batches(order, [len(e) for e in enc], batch_size):
        bsz = len(rows)
        max_len = max(len(enc[i]) for i in rows)
        ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attn = torch.zeros((bsz, max_len), dtype=torch.long)
        for r, i in enumerate(rows):
            ids[r, max_len - len(enc[i]):] = torch.tensor(enc[i])
            attn[r, max_len - len(enc[i]):] = 1
        ids, attn = ids.to(device), attn.to(device)
        pos = (attn.cumsum(-1) - 1).clamp(min=0)
        seeds_t = torch.tensor([seeds[i] for i in rows], dtype=torch.int64, device=device)
        out = model.model(input_ids=ids, attention_mask=attn, position_ids=pos, use_cache=True)
        past = out.past_key_values
        logits = model.lm_head(out.last_hidden_state[:, -1, :]).float()
        seqs = ids
        gen = [[] for _ in rows]
        done = [False] * bsz
        last_pos = pos[:, -1]
        for step in range(max_new_tokens):
            if policy is not None:
                ctx = _ctx_rows(seqs, cfg["context_size"])
                sw, gl = policy(ctx)
                on = sw > 0
                mask = green_mask(gl.float(), ctx, cfg) & on[:, None]
                logits[:, :VOCAB_SIZE] += DELTA * mask.float()
            # only real tokenizer ids can be sampled (the lm_head rows beyond len(tokenizer) are padding)
            scores = logits[:, :VOCAB_SIZE] / TEMPERATURE + gumbel_noise(seeds_t, step, VOCAB_SIZE)
            nxt = scores.argmax(-1)
            done_t = torch.tensor(done, dtype=torch.bool, device=device)
            nxt = torch.where(done_t, torch.full_like(nxt, pad_id), nxt)
            nxt_cpu = nxt.tolist()
            for r in range(bsz):
                if not done[r]:
                    tok = nxt_cpu[r]
                    if tok in EOS_IDS:
                        done[r] = True
                    else:
                        gen[r].append(tok)
            if step % 8 == 7 or step == max_new_tokens - 1:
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
            texts[i] = trim(tokenizer.decode(gen[r], skip_special_tokens=True), kinds[i])
        n_done += bsz
        if log is not None:
            log(f"  generated {n_done}/{len(order)}")
    return texts


def load_generator(model_dir, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    )
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if len(tokenizer) != VOCAB_SIZE:
        raise RuntimeError(f"tokenizer size {len(tokenizer)} != {VOCAB_SIZE}")
    return model, tokenizer
