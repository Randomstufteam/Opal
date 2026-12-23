"""Opal: a mixture-of-experts transformer over text and image tokens, written from scratch.

Built to reach ~3B parameters on an 8 GB GPU by progressive training:
  stage 0      trains the shared backbone (embeddings, attention, norms) together with expert group 0
  stage 1..N   freeze the backbone and train one new expert group at a time
  select       freeze everything and train the per-layer group selector that mixes all groups
Each expert group is 8 SwiGLU experts per layer with its own router (top-2 inside the group);
the selector picks the top-2 groups per token. Only a few experts run per token, so it stays fast."""
from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import tokenizer as tk


@dataclass
class Config:
    vocab: int = tk.VOCAB_SIZE
    dim: int = 640
    n_layers: int = 10
    n_heads: int = 10
    n_experts: int = 8           # per group
    top_k: int = 2               # experts per token inside a group
    hidden: int = 1792
    n_groups: int = 11           # 11 groups x 275M + 29M backbone = ~3.06B parameters
    group_k: int = 2             # groups per token once the selector is trained
    ctx: int = 4096              # room for long thinking (measured on the 4060: see README)
    n_kv_heads: int = 0          # 0 = one per head; fewer: heads share keys/values (GQA), a smaller cache per token
    rope_ctx: int = 4096         # window RoPE was trained at; ctx > rope_ctx stretches it with YaRN
    groups: list = field(default_factory=lambda: [0])   # which groups this instance holds


def rope_freqs(c, device):
    """RoPE frequencies, stretched with YaRN when ctx > rope_ctx: slow dimensions (wavelength longer than the trained
    window) are divided by the stretch, fast ones kept, a ramp between; attention is sharpened by 0.1*ln(s)+1.
    Returns (frequencies, scale for cos/sin)."""
    import math
    hd = c.dim // c.n_heads
    f = 1.0 / 10000 ** (torch.arange(0, hd, 2, device=device).float() / hd)
    s = c.ctx / c.rope_ctx
    if s <= 1:
        return f, 1.0
    turns = c.rope_ctx * f / (2 * math.pi)                # how many full turns each dimension makes in the trained window
    keep = ((turns - 1) / (32 - 1)).clamp(0, 1)           # 0 = interpolate fully (< 1 turn), 1 = keep as is (> 32 turns)
    return f / s * (1 - keep) + f * keep, 0.1 * math.log(s) + 1


def rope(x, cos, sin):               # x: (B,H,T,hd)
    a, b = x.chunk(2, dim=-1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.kv = c.n_heads, c.n_kv_heads or c.n_heads
        self.qkv = nn.Linear(c.dim, c.dim + 2 * self.kv * (c.dim // c.n_heads), bias=False)
        self.out = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x, cos, sin, cache):
        B, T, D = x.shape
        hd = D // self.h
        q, k, v = self.qkv(x).split([D, self.kv * hd, self.kv * hd], -1)
        q, k, v = (t.view(B, T, -1, hd).transpose(1, 2) for t in (q, k, v))
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        mask = None
        if cache is not None:
            if cache:                # a later chunk of the prompt, or one new token: sees everything cached
                P = cache[0].shape[2]
                k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
                if T > 1:
                    mask = torch.arange(P + T, device=x.device) <= P + torch.arange(T, device=x.device)[:, None]
            cache[:] = [k, v]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=T > 1 and mask is None,
                                           enable_gqa=self.kv != self.h)
        return self.out(y.transpose(1, 2).reshape(B, T, D))


class Group(nn.Module):
    """8 SwiGLU experts stored as stacked weights, plus their router."""
    def __init__(self, c):
        super().__init__()
        self.k, E = c.top_k, c.n_experts
        self.router = nn.Linear(c.dim, E, bias=False)
        self.w1 = nn.Parameter(torch.randn(E, c.dim, c.hidden) * 0.02)
        self.w3 = nn.Parameter(torch.randn(E, c.dim, c.hidden) * 0.02)
        self.w2 = nn.Parameter(torch.randn(E, c.hidden, c.dim) * 0.02)

    def weight(self, name, i=slice(None)):
        """Expert weight(s) (all, or expert i), expanded back from 8 bits if to_q8() stored them that way."""
        w = getattr(self, name)[i]
        return w if w.dtype != torch.int8 else w.to(getattr(self, name + "_s").dtype) * getattr(self, name + "_s")[i]

    def forward(self, x):            # x: (N, D)
        probs = self.router(x).float().softmax(-1)
        w, sel = probs.topk(self.k, -1)
        w = w / w.sum(-1, keepdim=True)
        e = sel.flatten()
        order = e.argsort()
        tok = order // self.k
        xs = x[tok]
        if x.is_cuda:                # one grouped GEMM for all experts: ~1.7x faster than a loop (measured)
            offs = torch.bincount(e, minlength=len(self.w1)).cumsum(0).to(torch.int32)
            dt = torch.bfloat16
            xs = xs.to(dt)
            w1, w3, w2 = (self.weight(n) for n in ("w1", "w3", "w2"))
            h = F.silu(torch._grouped_mm(xs, w1.to(dt), offs=offs)) * torch._grouped_mm(xs, w3.to(dt), offs=offs)
            y = torch._grouped_mm(h, w2.to(dt), offs=offs)
        else:                        # CPU: one expert at a time, and only the experts these tokens use
            es = e[order]
            y = torch.cat([F.silu(xs[es == i] @ self.weight("w1", i)) * (xs[es == i] @ self.weight("w3", i)) @ self.weight("w2", i)
                           for i in es.unique().tolist()])
        out = torch.zeros_like(x).index_add(0, tok, (y * w.flatten()[order, None]).to(x.dtype))
        # load-balancing loss: keeps every expert in use
        frac = torch.bincount(e, minlength=len(self.w1)).float() / e.numel()
        return out, len(self.w1) * (frac * probs.mean(0)).sum()


class MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.groups = nn.ModuleDict({str(g): Group(c) for g in c.groups})
        self.selector = nn.Linear(c.dim, c.n_groups, bias=False)

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        if len(self.groups) == 1:    # training one group: no selector involved
            out, aux = next(iter(self.groups.values()))(x)
            return out.reshape(shape), aux
        have = torch.zeros(self.c.n_groups, dtype=torch.bool, device=x.device)
        have[[int(g) for g in self.groups]] = True
        probs = self.selector(x).float().masked_fill(~have, -float("inf")).softmax(-1)
        k = min(self.c.group_k, len(self.groups))
        w, sel = probs.topk(k, -1)
        w = w / w.sum(-1, keepdim=True)
        out, aux = torch.zeros_like(x), 0.0
        for g, group in self.groups.items():
            rows, slot = (sel == int(g)).nonzero(as_tuple=True)
            if len(rows):
                y, a = group(x[rows])
                out = out.index_add(0, rows, (w[rows, slot, None] * y).to(x.dtype))
                aux = aux + a / len(self.groups)
        frac = torch.bincount(sel.flatten(), minlength=self.c.n_groups).float() / sel.numel()
        aux = aux + len(self.groups) * (frac * probs.mean(0)).sum()   # keeps every group in use
        return out.reshape(shape), aux


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(c.dim), nn.RMSNorm(c.dim)
        self.attn, self.moe = Attention(c), MoE(c)

    def forward(self, x, cos, sin, cache):
        x = x + self.attn(self.n1(x), cos, sin, cache)
        y, aux = self.moe(self.n2(x))
        return x + y, aux


class Opal(nn.Module):
    def __init__(self, c=Config()):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.norm = nn.RMSNorm(c.dim)
        self.apply(lambda m: nn.init.normal_(m.weight, std=0.02) if isinstance(m, (nn.Linear, nn.Embedding)) else None)

    def forward(self, idx, targets=None, caches=None, pos=0):
        T = idx.shape[1]
        f, scale = rope_freqs(self.c, idx.device)
        ang = torch.outer(torch.arange(pos, pos + T, device=idx.device).float(), f)   # RoPE angles, computed on the fly
        cos, sin = (ang.cos() * scale).to(self.emb.weight.dtype), (ang.sin() * scale).to(self.emb.weight.dtype)
        x, aux = self.emb(idx), 0.0
        for i, b in enumerate(self.blocks):
            if getattr(self, "checkpointing", False) and self.training and caches is None:
                # recompute this layer in the backward pass instead of storing it: much less VRAM
                x, a = torch.utils.checkpoint.checkpoint(b, x, cos, sin, None, use_reentrant=False)
            else:
                x, a = b(x, cos, sin, None if caches is None else caches[i])
            aux = aux + a
        logits = self.norm(x) @ self.emb.weight.T          # tied input/output embeddings
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        return logits, loss + 0.01 * aux / len(self.blocks), loss

    # ---- checkpoints are split so groups can be trained and stored one at a time ----
    def part(self, name):
        """name: "backbone", "selector" or a group number. Returns that part's weights."""
        sd = self.state_dict()
        if name == "backbone":
            return {k: v for k, v in sd.items() if ".moe." not in k}
        if name == "selector":
            return {k: v for k, v in sd.items() if ".moe.selector." in k}
        return {k: v for k, v in sd.items() if f".moe.groups.{name}." in k}

    @torch.no_grad()
    def generate(self, ids, n=1, think_budget=0, max_new=4096, temperature=0.8, top_k=50, repeat=1.0):
        """Runs n Opals side by side on the same prompt. Each step yields n token ids (-1 = that one has finished).
        Keeps output well-formed: text only (Opal 1 doesn't draw; Opal Image will), and thinking stops after
        think_budget tokens. repeat > 1 makes words it already wrote this turn less likely (not words in the prompt).
        Pass think_budget > 0 only if the prompt ends with an open THINK (encode_chat(..., think=True))."""
        dev = self.emb.weight.device
        ids = ids[-(self.c.ctx - 1):]
        caches = [[] for _ in self.blocks]
        for s in range(0, len(ids), 1024):                # long prompts go in chunks, so memory stays flat
            logits = self(torch.tensor([ids[s:s + 1024]] * n, device=dev), caches=caches, pos=s)[:, -1]
        pos = len(ids)
        thinking, thought, done = [think_budget > 0] * n, [0] * n, [False] * n
        base = torch.zeros(self.c.vocab, dtype=torch.bool, device=dev)
        base[tk.IMG0:] = True
        base[[tk.BOS, tk.USER, tk.ASSISTANT, tk.THINK, tk.IMAGE, tk.END_IMAGE]] = True
        seen = torch.zeros(n, self.c.vocab, dtype=torch.bool, device=dev)
        for _ in range(max_new):
            if pos >= self.c.ctx or all(done):
                return
            ban, forced = base.repeat(n, 1), [None] * n
            for b in range(n):
                if done[b]:
                    forced[b] = tk.EOS
                elif thinking[b] and thought[b] >= think_budget:
                    forced[b] = tk.END_THINK
                elif not thinking[b]:
                    ban[b, tk.END_THINK] = True
            l = logits.float()
            l = torch.where(seen, torch.where(l > 0, l / repeat, l * repeat), l)
            v, i = (l.masked_fill(ban, -float("inf")) / temperature).topk(top_k)
            toks = i.gather(1, torch.multinomial(v.softmax(-1), 1)).squeeze(1).tolist()
            seen[torch.arange(n), toks] = True
            out = []
            for b in range(n):
                t = toks[b] = forced[b] if forced[b] is not None else toks[b]
                out.append(-1 if done[b] else t)
                if done[b]:
                    continue
                if t == tk.END_THINK:
                    thinking[b] = False
                elif thinking[b]:
                    thought[b] += 1
                done[b] = t == tk.EOS
            yield out
            logits = self(torch.tensor(toks, device=dev)[:, None], caches=caches, pos=pos)[:, -1]
            pos += 1


@torch.no_grad()
def q8_group(g):
    """Stores one expert group's weights as 8-bit integers with one scale per output column (about half the memory)."""
    for name in ("w1", "w3", "w2"):
        w = getattr(g, name)
        s = w.float().abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
        q = (w.float() / s).round().to(torch.int8)
        delattr(g, name)
        g.register_buffer(name, q)
        g.register_buffer(name + "_s", s.to(w.dtype))


def to_q8(m):
    """For running, not training: every expert weight (3.0B of Opal's 3.06B parameters) in 8 bits.
    Attention, norms, routers and embeddings stay full precision."""
    for b in m.blocks:
        for g in b.moe.groups.values():
            q8_group(g)
    return m


def load(groups, path="checkpoints", device="cuda", dtype=torch.bfloat16, q8=False):
    """Builds Opal holding `groups` straight on `device` in `dtype` (never a full fp32 copy in system RAM),
    fills in whichever saved parts exist, and randomly initializes the rest. Returns (model, parts_loaded).
    q8: expert weights in 8 bits (to_q8), each group shrunk as soon as it's loaded, so memory never holds
    the full-precision model."""
    import json, os
    cfg = os.path.join(path, "config.json")
    c = Config(**{**(json.load(open(cfg)) if os.path.exists(cfg) else {}), "groups": list(groups)})
    with torch.device("meta"):
        m = Opal(c)
    m = m.to(dtype)
    held = [b.moe.groups for b in m.blocks]
    if q8:
        for b in m.blocks:
            b.moe.groups = nn.ModuleDict()           # added back below, one group at a time
    m = m.to_empty(device=device)                    # allocate once, directly in the target dtype and device
    loaded, found = set(), []
    for name in ["backbone", "selector"] + list(groups):
        f = os.path.join(path, "group_%d.pt" % name if isinstance(name, int) else name + ".pt")
        if q8 and isinstance(name, int):
            for b, h in zip(m.blocks, held):          # saved groups stay on meta: their weights come straight from the file below
                b.moe.groups[str(name)] = h[str(name)] if os.path.exists(f) else h[str(name)].to_empty(device=device)
        if os.path.exists(f):
            sd = torch.load(f, map_location=device, weights_only=True, mmap=True)   # read from disk as needed, not copied into RAM first
            # q8: use the file's weights in place (assign), so the full-size group never sits in RAM before shrinking to 8 bits
            m.load_state_dict(sd, strict=False, assign=q8 and isinstance(name, int))
            loaded |= set(sd)
            found.append(name)
            del sd
        if q8 and isinstance(name, int):
            fill(m, loaded)
            for b in m.blocks:
                g = b.moe.groups[str(name)]
                q8_group(g)
                for p in g.parameters():              # the small rest (routers): own copies, so nothing keeps the file mapped
                    p.data = p.data.clone()
    fill(m, loaded)
    return m, found


@torch.no_grad()
def fill(m, loaded):
    for k, p in m.named_parameters():
        if k not in loaded:                          # parts not trained yet start from random weights
            p.fill_(1.0) if k.endswith(("n1.weight", "n2.weight")) or k == "norm.weight" else p.normal_(0, 0.02)
            loaded.add(k)
