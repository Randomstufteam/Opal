"""Opal Image training: a LoRA on FLUX.2 [klein] base 4B (the app puts it on the 4-step model), held in 8-bit so it fits the 8 GB RTX 4060.
Needs image_prep.py's data. Writes to checkpoints/opal_image/:
  lora.safetensors + state.pt   the add-on and optimizer (saved every --save-every steps; a rerun resumes)
  previews/SSSSSS_K.jpg          the fixed before/after prompt set, drawn at step 0 and every --preview-every steps
  drawn/SSSSSS.jpg               every --check-every steps: Opal drawing a training photo from its caption (last 12 kept)
Progress goes to checkpoints/progress.json under "image" for the monitor (python monitor.py -> http://127.0.0.1:8001).
  python train_image.py --test 20   # fit + speed check only: no saving"""
import argparse, glob, json, math, os, random, time
import numpy as np, torch
import bitsandbytes as bnb
from diffusers import (AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel,
                       TorchAoConfig)
from torchao.quantization import Int8WeightOnlyConfig
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
import atexit, sys
from opal.progress import Progress, TRAINING, pause_requested

BASE, DATA, OUT = "models/flux2-klein-base-4b", "data/opal_image", "checkpoints/opal_image"
# Not the 4-step model: training it directly undoes its 4-step drawing (noise grid by step 250; run kept in
# checkpoints/opal_image_4step_noisy). This add-on works cleanly on the 4-step model (tested 2026-11-14).
a = argparse.ArgumentParser()
a.add_argument("--steps", type=int, default=40_000)
a.add_argument("--rank", type=int, default=32)
a.add_argument("--lr", type=float, default=1e-4)
a.add_argument("--accum", type=int, default=2)             # pictures per optimizer step
a.add_argument("--drop", type=float, default=0.1)          # share trained with an empty prompt (keeps guidance working)
a.add_argument("--save-every", type=int, default=250)
a.add_argument("--preview-every", type=int, default=1000)   # 6 pictures take ~3.5 min; 1000 steps ~55 min
a.add_argument("--preview-steps", type=int, default=28)
a.add_argument("--cfg", type=float, default=4.0)
a.add_argument("--fast-every", type=int, default=4000)      # exit 4 so check_4step.py can draw what the app will (~1 min)
a.add_argument("--check-every", type=int, default=250)     # fair loss on 16 held-back photos + one drawing of a training photo
a.add_argument("--test", type=int, default=0)
a.add_argument("--data", default=DATA)
a = a.parse_args()
DATA = a.data
os.makedirs(f"{OUT}/previews", exist_ok=True); os.makedirs(f"{OUT}/drawn", exist_ok=True)
torch.manual_seed(0)
if not a.test:                                                # held from before loading: tells the Image page when the GPU is free
    open(TRAINING, "w").write(str(os.getpid()))
    atexit.register(lambda: os.path.exists(TRAINING) and os.remove(TRAINING))
dev, bf = "cuda", torch.bfloat16

# ---- data (all on disk, memory-mapped) ----
caps = json.load(open(f"{DATA}/train_captions.json"))       # [Opal Flash 1's detailed caption, then human ones]
index = json.load(open(f"{DATA}/text_index.json"))
lat = np.load(f"{DATA}/latents.npy", mmap_mode="r")
text = np.memmap(f"{DATA}/text.u16", np.uint16, "r").reshape(-1, 7680)
prev = torch.load(f"{DATA}/preview.pt")
empty = prev["empty"][None].to(dev, bf)
VAL = list(range(0, len(caps), len(caps) // 16))[:16]     # held back from training: the check score is measured on these
TRAIN = sorted(set(range(len(caps))) - set(VAL))
emb_of = lambda i, c: torch.from_numpy(text[index[i][c][0]:sum(index[i][c])].copy()).view(bf)[None].to(dev)
lat_of = lambda i: Flux2KleinPipeline._pack_latents(torch.from_numpy(lat[i].copy()).view(bf)[None].to(dev))

# ---- model ----
# 8-bit weights, bf16 math. Not bitsandbytes' 8-bit: it does the math in fp16, which FLUX overflows (pure static, loss ~2.7)
tr = Flux2Transformer2DModel.from_pretrained(BASE, subfolder="transformer", torch_dtype=bf, device_map=dev,
                                             quantization_config=TorchAoConfig(Int8WeightOnlyConfig()))
tr.requires_grad_(False)
tr.enable_gradient_checkpointing()
tr.add_adapter(LoraConfig(r=a.rank, lora_alpha=a.rank, init_lora_weights="gaussian",
                          target_modules=r".*(attn\.(to_q|to_k|to_v|add_[qkv]_proj|to_add_out|to_qkv_mlp_proj)"
                                         r"|transformer_blocks\.\d+\.attn\.to_out\.0|single_transformer_blocks\.\d+\.attn\.to_out"
                                         r"|ff(_context)?\.linear_(in|out))"))
params = [p for p in tr.parameters() if p.requires_grad]
opt = bnb.optim.AdamW8bit(params, lr=a.lr, weight_decay=1e-4)
vae = AutoencoderKLFlux2.from_pretrained(BASE, subfolder="vae", torch_dtype=bf).to(dev).eval()
pipe = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(BASE, subfolder="scheduler"),
                          vae=vae, text_encoder=None, tokenizer=None, transformer=tr)
pipe.set_progress_bar_config(disable=True)
print(f"LoRA: {sum(p.numel() for p in params) / 1e6:.1f}M trainable numbers, base in 8-bit", flush=True)

step = 0
if os.path.exists(f"{OUT}/state.pt") and not a.test:
    set_peft_model_state_dict(tr, load_file(f"{OUT}/lora.safetensors"))
    st = torch.load(f"{OUT}/state.pt")
    opt.load_state_dict(st["opt"]); step = st["step"]
    print("resumed at step", step, flush=True)
prog = Progress("image", a.steps)
if step == 0 and not a.test:                                  # a fresh run: drop a set-aside run's previews, losses and checks
    prog.state["stages"]["image"] = {"history": []}
s = prog.state["stages"]["image"]
s.update(prompts=prev["prompts"], pics=len(caps), steps_per_preview=a.preview_every)
s.setdefault("previews", [])

ids_img = Flux2KleinPipeline._prepare_latent_ids(torch.zeros(1, 128, 32, 32)).to(dev)
MU = compute_empirical_mu(1024, 50)                            # the noise-level shift klein uses at 512 px


@torch.no_grad()
def draw(emb, seed):
    tr.eval()
    img = pipe(prompt_embeds=emb, negative_prompt_embeds=empty, height=512, width=512,
               num_inference_steps=a.preview_steps, guidance_scale=a.cfg,
               generator=torch.Generator(dev).manual_seed(seed), output_type="latent").images
    tr.train()
    # decode here: the quantized model hands back fp32, which the bf16 picture decoder refuses
    return pipe.image_processor.postprocess(vae.decode(img.to(bf), return_dict=False)[0], output_type="pil")[0]


def previews(at, only=None):
    for k, e in enumerate(prev["embeds"][:only]):
        draw(e[None].to(dev, bf), 1000 + k).save(f"{OUT}/test_preview.jpg" if a.test else f"{OUT}/previews/{at:06d}_{k}.jpg", quality=92)
    if not a.test and at not in s["previews"]:
        s["previews"].append(at)


@torch.no_grad()
def check():
    """Loss on the held-back photos with the same noise and noise levels every time, so changes come only from learning."""
    tr.eval(); g = torch.Generator(dev).manual_seed(7); L = []
    for i in VAL:
        x0, e = lat_of(i), emb_of(i, 0)
        for sig in (0.25, 0.5, 0.75):
            n = torch.randn(x0.shape, generator=g, device=dev, dtype=bf)
            p = tr(hidden_states=((1 - sig) * x0 + sig * n).to(bf), timestep=torch.tensor([sig], device=dev, dtype=bf),
                   guidance=None, encoder_hidden_states=e, txt_ids=Flux2KleinPipeline._prepare_text_ids(e).to(dev),
                   img_ids=ids_img, return_dict=False)[0]
            L.append(torch.nn.functional.mse_loss(p.float(), (n - x0).float()).item())
    tr.train()
    return sum(L) / len(L)


def check_and_draw(at, i):
    """The fair score, plus Opal drawing a photo it trains on from that photo's caption (shown side by side)."""
    s["check"] = s.get("check", []) + [[at, round(check(), 4)]]
    draw(emb_of(i, 0), at).save(f"{OUT}/drawn/{at:06d}.jpg", quality=90)
    s["drawn"] = (s.get("drawn", []) + [[at, i, caps[i][0]]])[-12:]
    keep = {f"{d[0]:06d}.jpg" for d in s["drawn"]}
    for f in glob.glob(f"{OUT}/drawn/*.jpg"):
        if os.path.basename(f) not in keep:
            os.remove(f)


def save():
    save_file({k: v.contiguous() for k, v in get_peft_model_state_dict(tr).items()}, f"{OUT}/lora.tmp")
    torch.save({"opt": opt.state_dict(), "step": step}, f"{OUT}/state.tmp")
    os.replace(f"{OUT}/lora.tmp", f"{OUT}/lora.safetensors"); os.replace(f"{OUT}/state.tmp", f"{OUT}/state.pt")


if step == 0 and not a.test:
    prog.update(0, task="Drawing the 'before training' pictures")
    if not os.path.exists(f"{OUT}/previews/000000_5.jpg"):
        previews(0)
    s["previews"] = sorted(set(s["previews"]) | {0})
    check_and_draw(0, random.choice(TRAIN))
    prog.t0 = None                                             # don't count the ~3 min of pictures as training speed
tr.train()
ema, n_ema, t0, last = 0.0, 0, time.time(), {}
while step < (a.test or a.steps):
    if not a.test and pause_requested():                      # the Image page wants the GPU: save and step aside
        save()
        prog.update(step, task="Paused while Opal Image is open")
        print("paused at step", step, flush=True)
        sys.exit(3)                                           # start_image_training.ps1 restarts it once Image closes
    for micro in range(a.accum):
        i = random.choice(TRAIN)
        c = 0 if random.random() < 0.6 or len(caps[i]) == 1 else random.randrange(1, len(caps[i]))   # mostly detailed, some short
        x0 = lat_of(i)
        if random.random() < a.drop:
            emb, cap = empty, ""
        else:
            emb, cap = emb_of(i, c), caps[i][c]
        u = torch.sigmoid(torch.randn(1, device=dev))
        sig = math.exp(MU) / (math.exp(MU) + (1 / u - 1))
        noise = torch.randn_like(x0)
        xt = ((1 - sig) * x0 + sig * noise).to(bf)              # sig is fp32: without .to(bf) the whole model runs fp32 (9+ GB)
        pred = tr(hidden_states=xt, timestep=sig.to(bf), guidance=None, encoder_hidden_states=emb,
                  txt_ids=Flux2KleinPipeline._prepare_text_ids(emb).to(dev), img_ids=ids_img, return_dict=False)[0]
        loss = torch.nn.functional.mse_loss(pred.float(), (noise - x0).float())
        (loss / a.accum).backward()
        if micro == 0:
            last = dict(i=i, loss=loss.item())
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    lr = a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))   # eases from lr to lr/10 so late pictures settle
    for g in opt.param_groups:
        g["lr"] = lr
    opt.step(); opt.zero_grad(set_to_none=True)
    step += 1
    ema, n_ema = 0.98 * ema + 0.02 * last["loss"], n_ema + 1
    ema_shown = ema / (1 - 0.98 ** n_ema)                     # unbiased: a plain average starting at the first loss drifts toward the real one

    if a.test:
        print(f"step {step}  loss {last['loss']:.4f}  {(time.time() - t0) / step:.2f} s/step  "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
        continue
    if step % a.save_every == 0 or step == a.steps:
        save()
    if step % a.check_every == 0 or step == a.steps:
        prog.update(step, task="Checking progress and drawing a training photo", loss=ema_shown)
        check_and_draw(step, last["i"])
    if step % a.preview_every == 0 or step == a.steps:
        prog.update(step, task="Drawing the preview pictures", loss=ema_shown, raw_loss=last["loss"])
        previews(step)
    if step % a.fast_every == 0:                              # the 4-step model doesn't fit beside this one: step aside for it
        save()
        prog.update(step, task="Drawing what the app will draw (4-step)", loss=ema_shown)
        sys.exit(4)                                           # start_image_training.ps1 runs check_4step.py, then resumes
    prog.update(step, done=step == a.steps, loss=ema_shown, raw_loss=last["loss"], lr=lr,
                task="Finished: final pictures drawn" if step == a.steps else "Training")

if a.test:
    t = time.time(); previews(0, only=1)
    print(f"one {a.preview_steps}-round preview picture: {time.time() - t:.1f} s, "
          f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
else:
    s["final"] = step
    prog.update(step, done=True, task="Finished: final pictures drawn")
    print("Opal Image LoRA done:", f"{OUT}/lora.safetensors", flush=True)
