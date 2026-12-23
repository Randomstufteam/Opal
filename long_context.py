"""After the attention conversion (gqa.py --live): teaches Opal to read up to 256K tokens.
  1. YaRN: RoPE is stretched 64x (Config.ctx 262,144 over rope_ctx 4,096), so far-apart words get positions Opal knows.
  2. Practice on long windows of real text (--seq tokens) with recall drills mixed in: a few "the code for the X is N"
     facts hidden anywhere in the window and asked for at the end. Each step also holds a short window to the
     original Opal's next-word odds, so short chats stay as good. Only the backbone trains; expert groups stay frozen.
  3. Recall test: one fact hidden at 10% / 50% / 90% of 32K, 64K, 128K and 256K tokens of text, then asked for.
  Writes backbone.pt + config.json (ctx 262,144) into --out; the previous ones are kept in checkpoints/before_long.
  Pauses training while it runs (when not a train_all step).
Usage: python long_context.py [--hours 8] [--seq 16384] [--out checkpoints]"""
import argparse, json, math, os, random, shutil, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from opal import tokenizer as tk
from opal.model import load, rope_freqs
from opal.progress import Progress, borrow_gpu

p = argparse.ArgumentParser()
p.add_argument("--hours", type=float, default=8, help="hours of practice")
p.add_argument("--seq", type=int, default=16384, help="tokens per long practice window")
p.add_argument("--src", default="checkpoints", help="the Opal to start from")
p.add_argument("--out", default="checkpoints", help="where the result goes (checkpoints = the real Opal)")
a = p.parse_args()

LONG, SHORT = 262_144, 4096
MIX = {"web": 0.35, "chat": 0.2, "think": 0.15, "code": 0.1, "stories": 0.1, "talk": 0.1}
SRC = {d: np.memmap(f"data/{d}.bin", dtype=np.uint16, mode="r") for d in MIX}
WORDS = ("river lantern violin harbor meadow comet falcon garnet orchard pepper quartz saddle tunnel walnut willow "
         "anchor beacon cedar dragon ember glacier hammer island jasmine kettle ladder magnet nickel oyster pebble").split()


def text(rng, n):
    """n tokens of real text in a row, from one source."""
    d = rng.choices(list(MIX), list(MIX.values()))[0]
    i = rng.randrange(len(SRC[d]) - n - 1)
    return SRC[d][i:i + n].astype(np.int64).tolist()


def drill(rng, n, facts, depth=None):
    """About n tokens: real text with `facts` codes hidden at random depths (or one at `depth`, 0-1), then each asked for.
    Returns (tokens, answer spans [(start, end)])."""
    names = rng.sample(WORDS, facts)
    codes = {w: str(rng.randrange(10_000, 100_000)) for w in names}
    hide = [tk.encode_text(f" Remember: the code for the {w} is {codes[w]}. ") for w in names]
    asks = [(tk.encode_text(f"\nThe code for the {w} is"), tk.encode_text(f" {codes[w]}.")) for w in rng.sample(names, facts)]
    room = n - sum(map(len, hide)) - sum(len(q) + len(r) for q, r in asks)
    body = text(rng, room)
    cuts = sorted(rng.randrange(room) for _ in hide) if depth is None else [int(depth * room)]
    toks, last = [], 0
    for c, h in zip(cuts, hide):
        toks += body[last:c] + h
        last = c
    toks += body[last:]
    spans = []
    for q, r in asks:
        toks += q
        spans.append((len(toks), len(toks) + len(r)))
        toks += r
    return toks, spans


def ce(h, emb, y):
    """Next-word loss over a long window in 2,048-token chunks, so its 20K-wide odds never all exist at once."""
    part = lambda hh, yy: F.cross_entropy((hh @ emb.T).float().flatten(0, 1), yy.flatten(), ignore_index=-1, reduction="sum")
    return sum(checkpoint(part, h[:, s:s + 2048], y[:, s:s + 2048], use_reentrant=False) for s in range(0, h.shape[1], 2048))


def hidden(m, idx):
    """Opal's last hidden states (before the output layer), each layer recomputed in the backward pass."""
    f, scale = rope_freqs(m.c, idx.device)
    ang = torch.outer(torch.arange(idx.shape[1], device=idx.device).float(), f)
    cos, sin = (ang.cos() * scale).to(torch.bfloat16), (ang.sin() * scale).to(torch.bfloat16)
    x = m.emb(idx)
    for b in m.blocks:
        x = checkpoint(b, x, cos, sin, None, use_reentrant=False)[0]
    return m.norm(x)


@torch.no_grad()
def short_loss(m, wins):
    return sum(m(w[None, :-1].cuda(), w[None, 1:].cuda())[2].item() for w in wins) / len(wins)


@torch.no_grad()
def recall(m, n, depth, rng):
    """Hides one code at `depth` (0-1) of n tokens, asks for it, and checks Opal's greedy answer."""
    toks, [(s, e)] = drill(rng, n, 1, depth)
    ids = torch.tensor([toks[:s]], device="cuda")
    caches = [[] for _ in m.blocks]
    for i in range(0, s, 1024):                           # read in chunks, as server.py does
        logits = m(ids[:, i:i + 1024], caches=caches, pos=i)[:, -1]
    got = []
    for i in range(e - s):
        got.append(logits.argmax(-1).item())
        logits = m(torch.tensor([got[-1:]], device="cuda"), caches=caches, pos=s + i)[:, -1]
    return got == toks[s:e]


if __name__ == "__main__":
    groups = [g for g in range(11) if os.path.exists(f"{a.src}/group_{g}.pt")]
    rng = random.Random(4)
    test = [torch.tensor(text(random.Random(100 + i), SHORT + 1)) for i in range(8)]
    with borrow_gpu():
        t0 = time.time()
        prog = Progress("long" if a.out == "checkpoints" else "Long-context test", 100)
        say = lambda pct, msg, **kw: prog.update(round(pct), task=msg, **kw)
        say(0, "Step 1 of 3: checking how smart Opal is on short text first")
        m, found = load(groups, path=a.src, q8=True)                  # groups in 8 bits, as Opal runs: leaves VRAM for long windows
        m.eval()
        c = m.c
        assert c.ctx == SHORT, f"expects a {SHORT}-token Opal (config says {c.ctx})"
        before = short_loss(m, test)
        print(f"loaded {found}; short-text loss {before:.4f}", flush=True)

        # fp32 master copies of the backbone; the teacher is the backbone as it was, with the original 4K window
        for p_ in m.parameters():
            p_.requires_grad_(False)
        bb = {k: p_ for k, p_ in m.named_parameters() if ".moe." not in k}
        orig = {k: p_.detach().clone() for k, p_ in bb.items()}
        trained = list(bb.values())
        master = [p_.detach().float().requires_grad_() for p_ in trained]
        is_attn = [".attn." in k for k in bb]
        opt = torch.optim.AdamW([{"params": [q for q, t in zip(master, is_attn) if t], "lr": 1e-4},
                                 {"params": [q for q, t in zip(master, is_attn) if not t], "lr": 3e-5}], weight_decay=0)
        base = [g["lr"] for g in opt.param_groups]
        for p_ in trained:
            p_.requires_grad_(True)
        m.checkpointing = True
        say(2, f"Step 2 of 3: practicing reading {a.seq:,}-token stretches and finding facts hidden in them")

        start, s, avg = time.time(), 0, None
        while (frac := (time.time() - start) / (a.hours * 3600)) < 1:
            for g, lr in zip(opt.param_groups, base):
                g["lr"] = lr * min(1, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * frac))
            # a long window with 4 hidden facts: next-word loss everywhere, plus the answers counted on their own
            toks, spans = drill(rng, a.seq + 1, 4)
            x = torch.tensor([toks[:-1]], device="cuda")
            y = torch.tensor([toks[1:]], device="cuda")
            c.ctx = LONG
            m.train()
            h = hidden(m, x)
            lm = ce(h, m.emb.weight, y) / y.numel()
            pos = torch.tensor([i - 1 for st, en in spans for i in range(st, en)], device="cuda")
            ans = F.cross_entropy((h[0, pos] @ m.emb.weight.T).float(), y[0, pos])
            # a short window held to the original Opal (4K window, backbone as it was)
            w = torch.tensor([text(rng, 1025)], device="cuda")
            with torch.no_grad():
                c.ctx = SHORT
                m.eval()
                teacher = torch.func.functional_call(m, orig, (w[:, :-1],)).float().log_softmax(-1)
                c.ctx = LONG
                m.train()
            student = m(w[:, :-1]).float().log_softmax(-1)
            kl = F.kl_div(student.flatten(0, 1), teacher.flatten(0, 1), log_target=True, reduction="batchmean")
            (lm + ans + kl).backward()
            for q, p_ in zip(master, trained):
                q.grad, p_.grad = p_.grad.float(), None
            opt.step(); opt.zero_grad()
            with torch.no_grad():
                for q, p_ in zip(master, trained):
                    p_.copy_(q)
            avg = lm.item() if avg is None else 0.98 * avg + 0.02 * lm.item()
            if s % 20 == 0:
                print(f"step {s}, {frac * a.hours * 60:.0f}/{a.hours * 60:.0f} min: long-text loss {lm.item():.3f}, "
                      f"answer loss {ans.item():.3f}, drift from the original {kl.item():.4f}", flush=True)
                say(2 + 83 * frac, f"Step 2 of 3: practicing on {a.seq:,}-token stretches, {frac * a.hours:.1f} of "
                    f"{a.hours:g} h. Finding hidden facts: {math.exp(-ans.item()):.0%} sure of the right digits", loss=avg)
            s += 1

        for p_ in trained:
            p_.requires_grad_(False)
        del opt, master, orig, h, student, teacher
        torch.cuda.empty_cache()                          # the 256K test needs the room: near 8 GB the GPU spills to RAM and crawls
        m.eval()
        c.ctx = LONG
        after = short_loss(m, test)
        print(f"short-text loss: {after:.4f} (before {before:.4f})", flush=True)
        if a.out == "checkpoints" and after > before + 0.25:
            say(100, f"Stopped: short-text score got too much worse ({after:.2f} vs {before:.2f}), so Opal was left as it was")
            raise SystemExit(f"long-context practice hurt short text ({after:.4f} vs {before:.4f}); checkpoints/ unchanged")
        results, trng = {}, random.Random(7)
        for i, n in enumerate([32_768, 65_536, 131_072, LONG - 64]):
            say(85 + 3.5 * i, f"Step 3 of 3: recall test. Hiding a code in {n // 1024}K tokens of text and asking for it")
            results[n] = [recall(m, n, d, trng) for d in (0.1, 0.5, 0.9)]
            print(f"recall at {n // 1024}K tokens (fact at 10/50/90%): {results[n]}", flush=True)

        os.makedirs(a.out, exist_ok=True)
        if a.out == "checkpoints":
            os.makedirs("checkpoints/before_long", exist_ok=True)
            for f in ("backbone.pt", "config.json"):
                shutil.copy2(f"{a.src}/{f}", "checkpoints/before_long")
        torch.save(m.part("backbone"), f"{a.out}/backbone.pt.tmp")
        json.dump({k: v for k, v in c.__dict__.items() if k != "groups"}, open(f"{a.out}/config.json.tmp", "w"))
        os.replace(f"{a.out}/backbone.pt.tmp", f"{a.out}/backbone.pt")
        os.replace(f"{a.out}/config.json.tmp", f"{a.out}/config.json")
        right = sum(map(sum, results.values()))
        json.dump({"short_before": before, "short_after": after, "recall": results}, open(f"{a.out}/long_result.json", "w"))
        print(f"wrote {a.out}/backbone.pt (ctx {c.ctx:,}); {(time.time() - t0) / 3600:.1f} h", flush=True)
        say(100, f"Done: Opal reads up to 256K tokens. Found the hidden code {right} of 12 times; short-text score "
                 f"{after:.2f} (was {before:.2f}, lower = smarter)")
        prog.update(100, done=True)
