"""Test clips the way the app will make them: plain Wan 2.2 TI2V-5B + NVIDIA's LongLive-Plug add-ons at 4 steps, with
Opal Video's add-on (once trained). --fastwan: the old way, FastWan at 3 rounds.
Runs between training runs: train_video.py exits with code 4, start_video_training.ps1 runs this, then resumes training.
Writes checkpoints/opal_video/previews/SSSSSS_K.mp4 and previews.json (the "before" set plus the latest) for the monitor.
Sampling follows FastVideo's DMD loop: each round predicts the clean video, which is noised again (fresh noise) to the
next round's level; noise level = round / 1000."""
import argparse, glob, json, os, re, torch
import imageio_ffmpeg
from diffusers import AutoencoderKLWan, TorchAoConfig, UniPCMultistepScheduler, WanTransformer3DModel
from torchao.quantization import Int8WeightOnlyConfig
from peft import LoraConfig, set_peft_model_state_dict
from safetensors.torch import load_file
from opal.plug import PLUG, wan_names

FAST, BASE, DATA, OUT = "models/fastwan2.2-ti2v-5b", "models/wan2.2-ti2v-5b", "data/opal_video", "checkpoints/opal_video"
TARGETS = r".*blocks\.\d+\.(attn[12]\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.(0\.proj|2))"   # as in train_video.py
ROUNDS = (1000, 757, 522)                                      # FastWan's own 3 rounds (its dmd-denoising-steps)
dev, bf = "cuda", torch.bfloat16
ap = argparse.ArgumentParser()
ap.add_argument("--fps", type=int, default=8)                  # 16: the app's default (user, 2026-11-18); test clips only
ap.add_argument("--base", action="store_true")                  # without the add-on
ap.add_argument("--fastwan", action="store_true")               # FastWan at 3 rounds instead of LongLive-Plug (user, 2026-11-18)
a = ap.parse_args()
a.plug = not a.fastwan
FRAMES = 5 * a.fps + 1                                         # 5 seconds; the video model wants 4n+1 frames
SIDE = a.fps != 8 or a.fastwan                                     # a side test: own folder, the monitor's set is left alone
step = torch.load(f"{OUT}/state.pt")["step"] if os.path.exists(f"{OUT}/state.pt") else 0
extra = torch.load(f"{DATA}/train_extra.pt")
PREV = f"{OUT}/previews{a.fps}" + ("_fastwan" if a.fastwan else "") if SIDE else f"{OUT}/previews"
if a.base:
    step = 0
os.makedirs(PREV, exist_ok=True)


def add(name, sd):
    rank = next(v.shape[0] for k, v in sd.items() if "lora_A" in k)
    tr.add_adapter(LoraConfig(r=rank, lora_alpha=rank, target_modules=TARGETS), adapter_name=name)
    bad = set_peft_model_state_dict(tr, sd, adapter_name=name).unexpected_keys
    assert not bad, f"{name}: {len(bad)} weights did not load, e.g. {bad[0]}"


tr = WanTransformer3DModel.from_pretrained(BASE if a.plug else FAST, subfolder="transformer", torch_dtype=bf, device_map=dev,
                                           quantization_config=TorchAoConfig(Int8WeightOnlyConfig())).eval()
names, weights = [], []
if step:
    add("opal", load_file(f"{OUT}/lora.safetensors")); names.append("opal"); weights.append(1.0)
if a.plug:                                                      # NVIDIA's recommended mix: few-step 1, guidance 0.5
    for n, w in PLUG:
        add(n, wan_names(load_file(f"models/longlive-plug/{n}/adapter_model.safetensors"))); names.append(n); weights.append(w)
if names:
    tr.set_adapters(names, weights)

lats = []
with torch.no_grad():
    for k, e in enumerate(extra["embeds"]):
        emb = torch.cat([e, e.new_zeros(512 - len(e), e.shape[1])])[None].to(dev, bf)
        g = torch.Generator(dev).manual_seed(1000 + k)          # same noise every time: changes come only from training
        x = torch.randn(1, 48, (FRAMES - 1) // 4 + 1, 22, 40, generator=g, device=dev, dtype=bf)
        if a.plug:                                              # LongLive-Plug samples with Wan's own UniPC, 4 steps, shift 5
            sch = UniPCMultistepScheduler.from_pretrained(FAST, subfolder="scheduler")
            sch.set_timesteps(4, device=dev)
            for t in sch.timesteps:
                v = tr(hidden_states=x, timestep=t[None].to(bf), encoder_hidden_states=emb, return_dict=False)[0]
                x = sch.step(v.float(), t, x.float(), return_dict=False)[0].to(bf)
            lats.append(x.float()); continue
        for i, t in enumerate(ROUNDS):
            v = tr(hidden_states=x, timestep=torch.tensor([t], device=dev, dtype=bf), encoder_hidden_states=emb, return_dict=False)[0]
            x0 = x.float() - t / 1000 * v.float()
            if i + 1 < len(ROUNDS):
                n = ROUNDS[i + 1] / 1000
                x = ((1 - n) * x0 + n * torch.randn(x0.shape, generator=g, device=dev)).to(bf)
        lats.append(x0)
del tr; torch.cuda.empty_cache()

vae = AutoencoderKLWan.from_pretrained(FAST, subfolder="vae", torch_dtype=bf).to(dev).eval()
vae.enable_tiling()                                            # whole-clip decoding spills past 8 GB (~4 min a clip)
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
for k, z in enumerate(lats):
    with torch.no_grad():
        v = vae.decode((z * std + mean).to(bf), return_dict=False)[0][0]          # 3, FRAMES, 352, 640 in -1..1
    fr = ((v.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()
    w = imageio_ffmpeg.write_frames(f"{PREV}/{step:06d}_{k}.mp4", (fr.shape[2], fr.shape[1]), fps=a.fps, codec="libx264",
                                    quality=None, output_params=["-crf", "18"], macro_block_size=1)
    w.send(None)
    for f in fr:
        w.send(f.tobytes())
    w.close()

if SIDE:
    print(f"{a.fps} fps test clips for step {step} written to {PREV}", flush=True)
    raise SystemExit
# the monitor shows the "before" set and the latest; older test clips are deleted
keep = {0, step}
for f in glob.glob(f"{OUT}/previews/*.mp4"):
    if int(re.match(r"(\d+)_", os.path.basename(f))[1]) not in keep:
        os.remove(f)
shown = [[f"{s:06d}_{k}.mp4", ("Before training" if s == 0 else f"Step {s:,}") + " · " + p]
         for s in sorted(keep, reverse=True) for k, p in enumerate(extra["prompts"])]
json.dump(shown, open(f"{OUT}/previews.json", "w", encoding="utf-8"))
print(f"test clips for step {step} written", flush=True)
