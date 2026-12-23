"""Converts Opal's attention to shared keys/values (GQA) without retraining any expert group.
  1. Each layer's 10 key/value heads are averaged into --kv shared ones (the GQA paper's starting point).
  2. Each layer's new attention is then fitted to give the same output as the old one on real text. Expert groups only
     ever see attention's output, so every trained group keeps working.
  Reports Opal's loss with the original attention, right after averaging, and after fitting.
  Writes checkpoints/gqa/ (backbone.pt + config.json); the live checkpoints are not touched unless --live.
  --live: the real conversion after Opal Full (a step of train_all): writes checkpoints/backbone.pt + config.json,
  unless Opal got clearly worse (then it stops and changes nothing). checkpoints/versions/full keeps the original.
  Pauses training while it runs (training saves first).
Usage: python gqa.py [--kv 2] [--minutes 90] [--steps 1000] [--unfreeze] [--live]"""
import argparse, copy, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from opal.model import Attention, load
from opal.progress import Progress, borrow_gpu

p = argparse.ArgumentParser()
p.add_argument("--kv", type=int, default=2)
p.add_argument("--train", type=int, default=24, help="4,096-token windows to fit on")
p.add_argument("--eval", type=int, default=8, help="separate windows to measure loss on")
p.add_argument("--steps", type=int, default=1000, help="fitting steps per layer")
p.add_argument("--minutes", type=float, default=90, help="minutes of whole-model fitting after that")
p.add_argument("--seq", type=int, default=1024, help="tokens per whole-model fitting step")
p.add_argument("--unfreeze", action="store_true", help="the whole-model fit also trains embeddings and norms, not just attention")
p.add_argument("--live", action="store_true", help="write the result into checkpoints/ (the real conversion)")
a = p.parse_args()

OUT, T = "checkpoints/gqa", 4096
MIX = {"web": 0.35, "chat": 0.2, "think": 0.15, "code": 0.1, "stories": 0.1, "talk": 0.1}


def windows(n, seed):
    rng = random.Random(seed)
    src = {d: np.memmap(f"data/{d}.bin", dtype=np.uint16, mode="r") for d in MIX}
    out = []
    for _ in range(n):
        d = rng.choices(list(MIX), list(MIX.values()))[0]
        i = rng.randrange(len(src[d]) - T - 1)
        out.append(torch.from_numpy(src[d][i:i + T + 1].astype(np.int64)))
    return out


def averaged(old, c, kv):
    """New shared-key/value attention whose keys and values are the mean of the heads they replace."""
    new = Attention(c).to(old.qkv.weight.device, torch.float32)
    D, h, hd = c.dim, c.n_heads, c.dim // c.n_heads
    w = old.qkv.weight.float()
    q, k, v = w[:D], w[D:2 * D], w[2 * D:]
    pool = lambda t: t.view(kv, h // kv, hd, D).mean(1).reshape(kv * hd, D)
    with torch.no_grad():
        new.qkv.weight.copy_(torch.cat([q, pool(k), pool(v)]))
        new.out.weight.copy_(old.out.weight.float())
    return new


@torch.no_grad()
def loss(m, wins):
    return sum(m(w[None, :-1].cuda(), w[None, 1:].cuda())[2].item() for w in wins) / len(wins)


if __name__ == "__main__":
    groups = [g for g in range(11) if os.path.exists(f"checkpoints/group_{g}.pt")]
    assert os.path.exists("checkpoints/selector.pt"), "needs a trained selector (Opal Fast or later)"
    train, test = windows(a.train, 1), windows(a.eval, 2)
    with borrow_gpu():
        t0 = time.time()
        prog = Progress("convert" if a.live else "Long-context upgrade test", 100)
        say = lambda pct, text: prog.update(round(pct), task=text)      # plain-English status for the monitor
        say(0, "Step 1 of 3: checking how smart Opal is right now")
        m, found = load(groups, q8=True)                   # expert groups in 8 bits, as Opal runs: leaves VRAM to train with
        m.eval()
        c = m.c
        assert c.n_heads % a.kv == 0 and (c.n_kv_heads or c.n_heads) == c.n_heads, "expects the original attention"
        before = loss(m, test)
        print(f"loaded {found}; loss with original attention: {before:.4f}", flush=True)
        say(3, f"Step 1 of 3: Opal's score now is {before:.2f} (lower = smarter). Merging its 10 sets of notes into {a.kv}")

        # what each layer's attention receives and returns, on real text (kept in system RAM, bf16)
        seen = [[] for _ in m.blocks]
        rot = {}
        def grab(i):
            def hook(mod, args, out):
                rot.setdefault("cs", (args[1], args[2]))
                seen[i].append((args[0][0].cpu(), out[0].cpu()))
            return hook
        hooks = [b.attn.register_forward_hook(grab(i)) for i, b in enumerate(m.blocks)]
        with torch.no_grad():
            for w in train:
                m(w[None, :-1].cuda())
        for h in hooks:
            h.remove()
        cos, sin = (t.float() for t in rot["cs"])

        c.n_kv_heads = a.kv
        olds = [b.attn for b in m.blocks]
        news = [averaged(o, c, a.kv) for o in olds]
        for b, n in zip(m.blocks, news):
            b.attn = copy.deepcopy(n).to(torch.bfloat16)      # a bf16 copy to measure; n stays fp32 for fitting
        avg = loss(m, test)
        print(f"loss right after averaging heads into {a.kv}: {avg:.4f}", flush=True)
        say(5, f"Step 2 of 3: merged notes made Opal confused (score {avg:.2f} vs {before:.2f}). Coaching each layer to cope")

        for i, n in enumerate(news):                          # fit each layer to its original attention's output
            opt = torch.optim.AdamW(n.parameters(), lr=3e-4, weight_decay=0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
            for s in range(a.steps):
                x, y = (t.cuda().float()[None] for t in random.choice(seen[i]))
                err = F.mse_loss(n(x, cos, sin, None), y) / y.pow(2).mean()
                opt.zero_grad(); err.backward(); opt.step(); sched.step()
            with torch.no_grad():
                errs = [(F.mse_loss(n(x.cuda().float()[None], cos, sin, None), y.cuda().float()[None]) / y.cuda().float().pow(2).mean()).item()
                        for x, y in seen[i][:4]]
            print(f"layer {i}: output error {100 * sum(errs) / len(errs):.2f}% of its size", flush=True)
            say(5 + 1.5 * (i + 1), f"Step 2 of 3: coached layer {i + 1} of 10; it's {100 * sum(errs) / len(errs):.0f}% off from before (0% = perfect)")
            m.blocks[i].attn = n.to(torch.bfloat16)
            seen[i] = None                                    # free the RAM as we go
        layerwise = loss(m, test)
        print(f"loss after fitting layer by layer: {layerwise:.4f}", flush=True)
        say(20, f"Step 3 of 3: score is back to {layerwise:.2f} (goal: near {before:.2f}). Now practicing as a whole")

        # then all layers together, against the original Opal's next-word probabilities: a later layer can now make up
        # for an earlier one's error. The new attention trains (with --unfreeze also embeddings and norms); groups and
        # selector stay frozen. Updates go to fp32 master copies, so small steps don't round away in bf16.
        for p_ in m.parameters():
            p_.requires_grad_(False)
        news = [b.attn for b in m.blocks]
        rest = {k: p_ for k, p_ in m.named_parameters() if ".moe." not in k and ".attn." not in k}
        orig = {k: p_.detach().clone() for k, p_ in rest.items()}          # the original Opal's, for the teacher
        attn_p = [p_ for n in news for p_ in n.parameters()]
        trained = attn_p + (list(rest.values()) if a.unfreeze else [])
        master = [p_.detach().float().requires_grad_() for p_ in trained]
        for p_ in trained:
            p_.requires_grad_(True)
        opt = torch.optim.AdamW([{"params": master[:len(attn_p)], "lr": 2e-4}, {"params": master[len(attn_p):], "lr": 5e-5}],
                                weight_decay=0)
        base = [g["lr"] for g in opt.param_groups]
        m.checkpointing = True
        rng = random.Random(3)
        start, s = time.time(), 0
        while (frac := (time.time() - start) / (a.minutes * 60)) < 1:       # learning rate eases off as time runs out
            for g, lr in zip(opt.param_groups, base):
                g["lr"] = lr * min(1, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * frac))
            w = windows(1, rng.random())[0][:a.seq + 1].cuda()[None]
            with torch.no_grad():
                for b, o in zip(m.blocks, olds):
                    b.attn = o
                m.eval()
                teacher = torch.func.functional_call(m, orig, (w[:, :-1],)).float().log_softmax(-1)
            for b, n in zip(m.blocks, news):
                b.attn = n
            m.train()
            student = m(w[:, :-1]).float().log_softmax(-1)
            kl = F.kl_div(student.view(-1, student.size(-1)), teacher.view(-1, teacher.size(-1)), log_target=True, reduction="batchmean")
            kl.backward()
            for mp, p_ in zip(master, trained):
                mp.grad, p_.grad = p_.grad.float(), None
            opt.step(); opt.zero_grad()
            with torch.no_grad():
                for mp, p_ in zip(master, trained):
                    p_.copy_(mp)
            if s % 100 == 0:
                print(f"whole-model fit step {s}, {frac * a.minutes:.0f}/{a.minutes} min: difference from original {kl.item():.4f}", flush=True)
                say(20 + 78 * frac, f"Step 3 of 3: practicing as a whole, {frac * a.minutes:.0f} of {a.minutes:.0f} min. How different it still answers from the original: {kl.item():.3f} (shrinking toward 0 is good)")
            s += 1
        m.eval()
        for p_ in trained:
            p_.requires_grad_(False)
        after = loss(m, test)
        print(f"loss after whole-model fit: {after:.4f} (original {before:.4f}, averaged {avg:.4f}, layer by layer {layerwise:.4f}); "
              f"{(time.time() - t0) / 60:.0f} min", flush=True)

        os.makedirs(OUT, exist_ok=True)
        if a.live and after > before + 0.25:
            say(100, f"Stopped: score {after:.2f} vs {before:.2f} is too far off, so Opal Full was left as it was")
            sys.exit(f"conversion too lossy ({after:.4f} vs {before:.4f}); checkpoints/ unchanged")
        out = "checkpoints" if a.live else OUT
        torch.save(m.part("backbone"), f"{out}/backbone.pt.tmp")
        json.dump({k: v for k, v in c.__dict__.items() if k != "groups"}, open(f"{out}/config.json.tmp", "w"))
        os.replace(f"{out}/backbone.pt.tmp", f"{out}/backbone.pt")       # the two only ever change together
        os.replace(f"{out}/config.json.tmp", f"{out}/config.json")
        json.dump({"kv": a.kv, "original": before, "averaged": avg, "layerwise": layerwise, "fitted": after}, open(f"{OUT}/result.json", "w"))
        print(f"wrote {out}/backbone.pt; cache per token: {c.n_layers * 2 * a.kv * c.dim // c.n_heads * 2 / 1024:.1f} KB "
              f"(was {c.n_layers * 2 * c.dim * 2 / 1024:.1f} KB)")
        say(100, f"Done: score {after:.2f} vs the original {before:.2f} (lower = smarter). "
                 + ("Close enough: the upgrade works." if after < before + 0.1 else "Not close enough yet.")
                 + (" Next: learning to read 256K tokens" if a.live else " Training resumes now"))
        prog.update(100, done=True)
