"""Opal Video training: a LoRA on Wan 2.2 TI2V-5B with NVIDIA's LongLive-Plug add-ons switched on and frozen (user,
2026-11-18: trained the way the app runs it; few-step 1.0 + guidance 0.5), held in
8-bit so it fits the 8 GB RTX 4060. Needs video_prep.py's data (data/opal_video/train/*.pt). Writes to checkpoints/opal_video/:
  lora.safetensors + state.pt   the add-on and optimizer (saved every --save-every steps; a rerun resumes)
Every --fast-every steps it saves and exits with code 4: start_video_training.ps1 runs check_video_fast.py (test clips on
Wan + LongLive-Plug at 4 steps, what the app will make; also at steps 250, 500 and 1,000 to catch a breakdown early), then resumes. Code 3: paused for chat / Opal Image.
The weak spots it trains on purpose (user, 2026-11-17):
  long clips drifting   most steps keep the first 1 or 3 frames clean and teach continuing from them, as long videos are made
  fast motion, hands, physics   clips the vision check tagged (and the fastest quarter) are drawn twice as often
Learning, not memorising (user, 2026-11-17): the step count follows the data (--passes over every clip), each clip is
seen mirrored half the time (unless its caption says left or right), at a new noise level and with new noise every time,
the add-on has dropout, and the check score on held-back clips picks the best version: training stops early once it
has stopped improving for --patience checks. The best version is kept as opal-video-addon.safetensors.
Progress goes to checkpoints/progress.json under "video" for the monitor (python monitor.py -> /video).
  python train_video.py --test 10   # fit + speed check only: no saving"""
import argparse, atexit, glob, json, math, os, random, re, shutil, sys, time
import torch
import bitsandbytes as bnb
from diffusers import TorchAoConfig, WanTransformer3DModel
from torchao.quantization import Int8WeightOnlyConfig
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from opal.plug import PLUG, wan_names
from safetensors.torch import load_file, save_file
from opal.progress import Progress, TRAINING, pause_requested

BASE, DATA, OUT = "models/wan2.2-ti2v-5b", "data/opal_video", "checkpoints/opal_video"
TARGETS = r".*blocks\.\d+\.(attn[12]\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.(0\.proj|2))"
a = argparse.ArgumentParser()
a.add_argument("--steps", type=int, default=0)               # 0: --passes times the number of clips
a.add_argument("--passes", type=float, default=4)
a.add_argument("--patience", type=int, default=6)           # checks without a new best before stopping (3,000 steps)
a.add_argument("--rank", type=int, default=32)
a.add_argument("--lr", type=float, default=1e-4)
a.add_argument("--drop", type=float, default=0.1)           # share trained with an empty prompt
a.add_argument("--save-every", type=int, default=250)
a.add_argument("--check-every", type=int, default=500)
a.add_argument("--fast-every", type=int, default=2000)      # exit 4: test clips (Wan + LongLive-Plug) (~2 min)
a.add_argument("--test", type=int, default=0)
a = a.parse_args()
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); random.seed(0)
if not a.test:
    open(TRAINING, "w").write(str(os.getpid()))
    atexit.register(lambda: os.path.exists(TRAINING) and os.remove(TRAINING))
dev, bf = "cuda", torch.bfloat16

# ---- data: one small file per clip, read as needed ----
files = sorted(glob.glob(f"{DATA}/train/*.pt"))
VAL = files[::max(len(files) // 16, 1)][:16] if len(files) > 32 else []   # held back: the check score is measured on these
TRAIN = sorted(set(files) - set(VAL))
meta = [torch.load(f) for f in TRAIN]
fast = sorted(m["motion"] for m in meta)[3 * len(meta) // 4] if meta else 0
weights = [1 + m["hands"] + m["physics"] + (m["motion"] >= fast) for m in meta]
del meta
a.steps = a.steps or max(2000, round(a.passes * len(TRAIN)))
SIDES = re.compile(r"\b(left|right)\b", re.I)
empty = torch.load(f"{DATA}/train_extra.pt")["empty"]


def emb512(e):
    """Wan pads the text reading with zeros to 512 tokens; training does the same so the add-on sees what the app sees."""
    return torch.cat([e, e.new_zeros(512 - len(e), e.shape[1])])[None].to(dev, bf)


# ---- model ----
tr = WanTransformer3DModel.from_pretrained(BASE, subfolder="transformer", torch_dtype=bf, device_map=dev,
                                           quantization_config=TorchAoConfig(Int8WeightOnlyConfig()))
tr.requires_grad_(False)
tr.enable_gradient_checkpointing()
for n, _ in PLUG:                                # LongLive-Plug, frozen: the add-on learns on the sped-up model
    sd = wan_names(load_file(f"models/longlive-plug/{n}/adapter_model.safetensors"))
    r = next(v.shape[0] for k, v in sd.items() if "lora_A" in k)
    tr.add_adapter(LoraConfig(r=r, lora_alpha=r, target_modules=TARGETS), adapter_name=n)
    assert not set_peft_model_state_dict(tr, sd, adapter_name=n).unexpected_keys, n
tr.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.1, init_lora_weights="gaussian", target_modules=TARGETS),
               adapter_name="opal")
tr.set_adapters([n for n, _ in PLUG] + ["opal"], [w for _, w in PLUG] + [1.0])
for n_, p in tr.named_parameters():
    p.requires_grad = ".opal." in n_
    if "lora_" in n_ and not p.requires_grad:
        p.data = p.data.to(bf)                                  # frozen Plug weights in bf16: ~1 GB instead of ~2
params = [p for p in tr.parameters() if p.requires_grad]
assert params, "no trainable add-on weights"
opt = bnb.optim.AdamW8bit(params, lr=a.lr, weight_decay=1e-4)
print(f"LoRA: {sum(p.numel() for p in params) / 1e6:.1f}M trainable numbers, base in 8-bit; {len(TRAIN):,} clips", flush=True)

step = 0
if os.path.exists(f"{OUT}/state.pt") and not a.test:
    set_peft_model_state_dict(tr, load_file(f"{OUT}/lora.safetensors"), adapter_name="opal")
    st = torch.load(f"{OUT}/state.pt")
    opt.load_state_dict(st["opt"]); step = st["step"]
    print("resumed at step", step, flush=True)
prog = Progress("video", a.steps)
s = prog.state["stages"]["video"]
if step == 0 and not a.test:
    s.clear(); s["history"] = []
if os.path.exists(f"{OUT}/previews.json"):                    # written by check_video_fast.py
    s["previews"] = json.load(open(f"{OUT}/previews.json", encoding="utf-8"))
s.update(clips=len(TRAIN), weak_spot_share=round(sum(w > 1 for w in weights) / max(len(weights), 1), 3))


def run(d, sig, clean, drop=0.0, flip=False):
    """One training example: the first `clean` latent frames stay clean (timestep 0), the rest are noised to sig.
    Returns the loss on the noised part only."""
    x0 = d["lat"][None].to(dev, bf)
    if flip:
        x0 = x0.flip(-1)                                      # mirrored left to right: the compressor's latents mirror too
    m = torch.ones(1, 1, *x0.shape[2:], device=dev, dtype=bf)
    m[:, :, :clean] = 0
    noise = torch.randn_like(x0)
    xt = ((1 - m) * x0 + m * ((1 - sig) * x0 + sig * noise)).to(bf)
    ts = (m[0, 0][:, ::2, ::2] * sig * 1000).flatten()[None].to(bf)    # per token, as Wan 2.2 TI2V does (patch 1x2x2)
    e = empty if random.random() < drop else d["emb"]
    pred = tr(hidden_states=xt, timestep=ts, encoder_hidden_states=emb512(e), return_dict=False)[0]
    err = (pred.float() - (noise - x0).float()) ** 2 * m
    return err.sum() / (m.sum() * x0.shape[1])


@torch.no_grad()
def check():
    """Loss on the held-back clips with fixed noise and noise levels, continuing from 1 clean frame."""
    tr.eval(); L = []
    for f in VAL:
        d = torch.load(f)
        for sig in (0.3, 0.6, 0.9):
            torch.manual_seed(int(sig * 10))
            L.append(run(d, sig, 1).item())
    tr.train()
    return sum(L) / max(len(L), 1)


def save():
    save_file({k: v.contiguous() for k, v in get_peft_model_state_dict(tr, adapter_name="opal").items()}, f"{OUT}/lora.tmp")
    torch.save({"opt": opt.state_dict(), "step": step}, f"{OUT}/state.tmp")
    os.replace(f"{OUT}/lora.tmp", f"{OUT}/lora.safetensors"); os.replace(f"{OUT}/state.tmp", f"{OUT}/state.pt")


if step == 0 and not a.test and VAL:
    s["check"] = [[0, round(check(), 4)]]
tr.train()
ema, n_ema, t0 = 0.0, 0, time.time()
while step < (a.test or a.steps):
    if not a.test and pause_requested():
        save()
        prog.update(step, task="Paused while chat or Opal Image is open")
        print("paused at step", step, flush=True)
        sys.exit(3)
    d = torch.load(random.choices(TRAIN, weights)[0])
    r = random.random()
    clean = 0 if r < 0.35 else 1 if r < 0.75 else 3            # make from words / from a picture / continue the last piece
    u = random.random()
    sig = 5 * u / (1 + 4 * u)                                   # Wan's noise-level shift (5.0): mostly heavy noise, as it's used
    loss = run(d, sig, clean, a.drop, random.random() < 0.5 and not SIDES.search(d.get("caption", "left")))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    lr = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
    for g in opt.param_groups:
        g["lr"] = lr
    opt.step(); opt.zero_grad(set_to_none=True)
    step += 1
    ema, n_ema = 0.98 * ema + 0.02 * loss.item(), n_ema + 1
    ema_shown = ema / (1 - 0.98 ** n_ema)
    if a.test:
        print(f"step {step}  clean {clean}  loss {loss.item():.4f}  {(time.time() - t0) / step:.2f} s/step  "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
        continue
    if step % a.save_every == 0 or step == a.steps:
        save()
    if VAL and (step % a.check_every == 0 or step == a.steps):
        prog.update(step, task="Checking progress on held-back clips", loss=ema_shown)
        s["check"] = s.get("check", []) + [[step, round(check(), 4)]]
        best = min((c for c in s["check"] if c[0] > 0), key=lambda c: c[1])
        if best[0] == step:                                   # a new best on clips it never trains on: keep this version
            save(); shutil.copy(f"{OUT}/lora.safetensors", f"{OUT}/opal-video-addon.safetensors")
            s["best"] = best
        elif (step - best[0]) // a.check_every >= a.patience:
            save()
            prog.update(step, done=True, loss=ema_shown, task=f"Finished early: no better since step {best[0]:,} (kept that one)")
            print("stopped early; best at step", best[0], flush=True)
            sys.exit(0)
    if step % a.fast_every == 0 or step in (250, 500, 1000) or step == a.steps:
        save()
        prog.update(step, done=False, loss=ema_shown, task="Making test clips (Wan + LongLive-Plug, what the app will make)")
        sys.exit(4)
    prog.update(step, loss=ema_shown, lr=lr, task="Training")

if not a.test:
    if not os.path.exists(f"{OUT}/opal-video-addon.safetensors"):
        shutil.copy(f"{OUT}/lora.safetensors", f"{OUT}/opal-video-addon.safetensors")
    prog.update(step, done=True, task="Finished")
    print("Opal Video LoRA done:", f"{OUT}/lora.safetensors", flush=True)
