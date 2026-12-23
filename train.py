"""Step 3: train Opal toward ~3B parameters, one stage at a time (python train_all.py runs them all in order).
  --stage 0        backbone + expert group 0 on a mix of everything        -> backbone.pt, group_0.pt
  --stage 1..10    backbone frozen; train one new expert group, specialized -> group_<g>.pt
  --stage select   everything frozen; train the selector that mixes groups  -> selector.pt
--steps is the total to reach: running again with a bigger number continues an already-trained group
(that is how the Balanced and Full passes upgrade Fast). Stops and saves when the chat server asks for the GPU."""
import argparse, json, math, os, random, subprocess, sys, time
import numpy as np
import torch
from opal import tokenizer as tk
from opal.checkpoint import save as save_checkpoint
from opal.model import Opal, Config, load
from opal.progress import Progress, keep_version, pause_requested

p = argparse.ArgumentParser()
p.add_argument("--stage", required=True)
p.add_argument("--steps", type=int, required=True)
p.add_argument("--key", help="name shown in the monitor (default: the stage name)")
p.add_argument("--batch", type=int, default=1)
p.add_argument("--accum", type=int, default=16)
a = p.parse_args()
dev, ctx = "cuda", Config().ctx
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows console + half-trained output
torch.backends.cuda.matmul.allow_tf32 = True
os.makedirs("checkpoints", exist_ok=True)
stage = a.stage if a.stage == "select" else int(a.stage)
name = "select" if stage == "select" else f"stage{stage}" if stage == 0 else f"group{stage}"
total = a.steps
TRAINED = "checkpoints/trained.json"                      # steps each part has been trained so far
trained = json.load(open(TRAINED)) if os.path.exists(TRAINED) else {}
start = trained.get(name, 0)
if start >= total:
    print(f"{name} already trained to {start} steps"); raise SystemExit
if stage == 0 and start:
    sys.exit("the backbone can't be trained further once groups depend on it")

# ---- data: token streams per domain; picture conversations are built once from the image codes ----
def build_images():
    codes, caps = np.load("data/image_codes.npy"), json.load(open("data/captions.json"))
    with open("data/draw.bin", "wb") as fd, open("data/see.bin", "wb") as fs:
        for i in range(len(codes)):
            cap = random.choice(caps[i]).strip().rstrip(".")
            cap = cap[0].lower() + cap[1:]
            fd.write(np.array(tk.encode_chat([{"role": "user", "content": random.choice(tk.DRAW).format(cap)},
                                              {"role": "assistant", "image": codes[i].tolist(), "content": ""}]), np.uint16).tobytes())
            if random.random() < 0.1:                         # drawing a picture rates as a mid-difficulty task
                fd.write(np.array(tk.encode_chat([{"role": "user", "content": tk.RATE.format(cap)},
                                                  {"role": "assistant", "content": "4"}]), np.uint16).tobytes())
            cap = random.choice(caps[i]).strip().rstrip(".")
            fs.write(np.array(tk.encode_chat([{"role": "user", "image": codes[i].tolist(), "content": random.choice(tk.SEE)},
                                              {"role": "assistant", "content": cap[0].upper() + cap[1:] + "."}]), np.uint16).tobytes())

if not os.path.exists("data/see.bin"):
    build_images()
if not os.path.exists("data/talk.bin"):
    subprocess.run([sys.executable, "talk_data.py"], check=True)
src = {d: np.memmap(f"data/{d}.bin", dtype=np.uint16, mode="r") for d in ["stories", "chat", "talk", "code", "think", "web", "draw", "see"]}
MIX = {"stories": 1, "chat": 3, "code": 1, "think": 5, "web": 6, "see": 0.5}   # no drawing: Opal Image will be the picture model; seeing stays light
# what each later group specializes in; 5% of its data stays a general mix, so the group still answers sensibly when
# the selector sends it a word from outside its specialty
# group 1 talks like a person (human dialogue, talk_data.py), group 6 follows instructions. Talk is only ~9M tokens,
# so it stays a small share to avoid memorizing it; the rest of group 1's focus is general chat.
FOCUS = {1: {"chat": 0.8, "talk": 0.15}, 2: "code", 3: "web", 4: "think", 5: "think", 6: "chat", 7: "web", 8: "see", 9: "web", 10: None}
focus = FOCUS.get(stage) if isinstance(stage, int) else None
share = focus if isinstance(focus, dict) else {focus: 0.95} if focus else {}
print(f"{name}: " + ", ".join(f"{d} {len(s) / 1e6:.0f}M tokens" for d, s in src.items()) + (f"; focus {focus}" if focus else ""))

def batch():
    rows = []
    for _ in range(a.batch):
        d = random.choices(list(share) + [None], list(share.values()) + [1 - sum(share.values())])[0] or random.choices(list(MIX), list(MIX.values()))[0]
        batch.kind = d                                    # what the last row is (shown on the monitor)
        i = random.randrange(len(src[d]) - ctx - 1)
        rows.append(torch.from_numpy(src[d][i:i + ctx + 1].astype(np.int64)))
    x = torch.stack(rows).pin_memory().to(dev, non_blocking=True)
    y = x[:, 1:]
    # no loss on picture codes: predicting them is drawing practice, and Opal 1 only reads pictures (Opal Image draws)
    return x[:, :-1], y.masked_fill((y >= tk.IMG0) | (y == tk.IMAGE) | (y == tk.END_IMAGE), -1)

# ---- model: only the part being trained is trainable (fp32); frozen parts stay bf16 on the GPU ----
if stage == 0:
    model, _ = load([0], device=dev, dtype=torch.float32)
    json.dump({k: v for k, v in Config().__dict__.items() if k != "groups"}, open("checkpoints/config.json", "w"))
    train_parts = ["backbone", 0]
elif stage == "select":
    have = [g for g in range(Config().n_groups) if os.path.exists(f"checkpoints/group_{g}.pt")]
    assert len(have) > 1, "the selector needs at least 2 trained groups"
    model, _ = load(have, device=dev)
    train_parts = ["selector"]
else:
    model, found = load([stage], device=dev)
    assert "backbone" in found, "train stage 0 first"
    train_parts = [stage]
model.requires_grad_(False)
trainable = []
for blk in model.blocks:
    for part in train_parts:
        mods = [blk] if part == "backbone" else [blk.moe.selector] if part == "selector" else [blk.moe.groups[str(part)]]
        for m in mods:
            m.float().requires_grad_(True)
if "backbone" in train_parts:
    model.float().requires_grad_(True)
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"{sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters on the GPU, "
      f"{sum(p.numel() for p in trainable) / 1e6:.0f}M being trained")

lr0 = (1e-3 if stage == "select" else 3e-4) / (3 if start else 1)   # gentler when continuing a trained part
opt = torch.optim.AdamW(trainable, lr0, betas=(0.9, 0.95), weight_decay=0.1)
resume = f"checkpoints/train_{name}.pt"
step = start
if os.path.exists(resume):
    ck = torch.load(resume, map_location=dev, weights_only=True)
    model.load_state_dict(ck["model"], strict=False); opt.load_state_dict(ck["opt"]); step = ck["step"]
    del ck                                                    # the loaded copy held ~3.6 GB of VRAM for the whole run
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    print("resumed at step", step)

def trained_state():
    return {k: v for k, v in model.state_dict().items() if k in {n for n, p in model.named_parameters() if p.requires_grad}}

def save_on_crash(*exc):                                  # any crash: keep the exact step so a restart loses nothing
    try:
        save_checkpoint({"model": trained_state(), "opt": opt.state_dict(), "step": step}, resume)
        print(f"crashed: saved {name} at step {step}")
    except Exception as e:
        print("crashed, and the save failed too:", e)
    sys.__excepthook__(*exc)
sys.excepthook = save_on_crash

# measured on the 4060: recomputing activations cut stage 0 from 8.9 GB (spilling, 4.8k tok/s) to 6.2 GB at 11k tok/s;
# torch.compile gave no gain, so it isn't used
model.checkpointing = True
if stage == "select":                                     # the whole 3B model is in VRAM: smallest micro-batch
    a.batch, a.accum = 1, a.accum * a.batch
prog = Progress(a.key or name, total, start)
WORDS = {"stories": "Stories", "chat": "Conversations", "talk": "Everyday talk", "code": "Coding problems", "think": "Step-by-step reasoning",
         "web": "Web pages (general knowledge)", "draw": "Drawing pictures from captions", "see": "Describing pictures"}
recent = []                                                       # loss of each micro-batch over the last ~100 steps

def what_it_learned(seen, x, y, guess):
    """For the monitor: the last text Opal read, its guess for each next token, how hard that kind of data is for it
    right now (its loss vs its recent average), and per-kind loss history so the monitor can tell if it's learning."""
    kinds = prog.state["stages"][prog.key].setdefault("kinds", {})
    kinds.pop("draw", None)                                       # Opal 1 no longer trains on drawing
    for d in {d for d, _ in seen}:                                # one [step, mean loss, count] per kind per step, last 500 steps
        ls = [l for k, l in seen if k == d]
        kinds[d] = [e for e in kinds.get(d, []) if isinstance(e, list) and e[0] > step - 500] + [[step, round(sum(ls) / len(ls), 3), len(ls)]]
    recent.extend(l for _, l in seen); del recent[:-100 * a.accum]
    ref = sum(recent) / len(recent)
    level = lambda l: 0 if l < 0.75 * ref else 2 if l > 1.25 * ref else 1
    d, l = seen[-1]
    n = len(guess)
    return dict(now_kind=WORDS[d], now_level=level(l), now_loss=round(l, 3),
                now_read=tk.decode_text(x[0, :n].tolist()), now_guess=tk.decode_text(guess),
                now_right=round(sum(g == t for g, t in zip(guess, y[0, :n].tolist())) / n, 3),
                levels=[sum(level(v) == k for v in recent) for k in range(3)])
prog.update(step)                                                   # monitor shows the stage as soon as it starts
t0, tokens = time.time(), 0
last_checkpoint = time.monotonic()
while step < total:
    if pause_requested():                                         # the chat server wants the GPU
        save_checkpoint({"model": trained_state(), "opt": opt.state_dict(), "step": step}, resume)
        print(f"{name} paused at step {step} for chat; it continues from here when the chat server closes")
        sys.exit(3)
    frac = (step - start) / (total - start)
    lr = lr0 * min(1, (step - start + 1) / 300) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
    for g in opt.param_groups:
        g["lr"] = lr
    ces, kinds = [], []
    for i in range(a.accum):
        x, y = batch()
        with torch.autocast(dev, torch.bfloat16):
            logits, loss, ce = model(x, y)
        if i == a.accum - 1:
            guess = logits[0, :48].argmax(-1)                     # Opal's guess for each next token (tiny, no extra pass)
        del logits
        (loss / a.accum).backward()
        tokens += x.numel()
        ces.append(ce.detach()); kinds.append(batch.kind)
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    step += 1
    tps = tokens / (time.time() - t0)
    losses = torch.stack(ces).tolist()                              # one GPU sync per step, as before
    prog.state["stages"][prog.key].pop("pic", None)                 # Opal 1 doesn't draw: no pictures on the monitor
    prog.update(step, loss=losses[-1], tok_per_s=round(tps),         # monitor: every step (file written every ~5 s)
                **what_it_learned(list(zip(kinds, losses)), x, y, guess.tolist()))
    if step % 10 == 0:
        print(f"{name} step {step}/{total} loss {losses[-1]:.3f} lr {lr:.2e} {tps:,.0f} tok/s")
        t0, tokens = time.time(), 0
    if time.monotonic() - last_checkpoint >= 300 or step % 500 == 0 or step == total:
        save_checkpoint({"model": trained_state(), "opt": opt.state_dict(), "step": step}, resume)
        last_checkpoint = time.monotonic()
    if step % 500 == 0 or step == total:
        model.eval()
        with torch.autocast(dev, torch.bfloat16):                  # trained part is fp32, frozen parts bf16
            out = list(model.generate(tk.encode_chat([{"role": "user", "content": "Tell me a short story."}]), max_new=120))
        sample = tk.decode_text([t[0] for t in out if t[0] >= 0])
        print("sample:", sample)
        prog.state["stages"][prog.key]["sample"] = [step, sample]      # shown on the monitor
        model.train()

# finished: save the trained part(s) as their own files, in bf16 (how Opal runs)
for part in train_parts:
    sd = {k: v.to(torch.bfloat16) for k, v in model.part(part).items()}
    save_checkpoint(sd, f"checkpoints/{'group_%d' % part if isinstance(part, int) else part}.pt")
trained[name] = total
json.dump(trained, open(TRAINED, "w"))
prog.update(total, done=True)
os.remove(resume)
print(f"{name} finished")
keep_version(a.key or name)
