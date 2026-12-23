"""What a person would get in the app, with no Opal training: plain Wan 2.2 TI2V-5B + NVIDIA's LongLive-Plug (4 steps)
+ SVI-Pro 5B (joins 5-second pieces without drift), the four test prompts, 2 pieces each (~10 s) at 16 fps.
SVI-Pro's way of continuing (its model card): the next piece starts with the first piece's first latent frame (the
anchor, keeps identity) and its last latent frame (motion), held clean at noise 0 and put back after every step;
the next piece's first 5 picture frames repeat those two and are dropped when joining.
  python demo_video.py [--pieces 2] [--no-svi] [--wan-vae]      -> checkpoints/opal_video/demo/<name>_16fps.mp4"""
import argparse, os, sys, time, torch
import imageio_ffmpeg
from diffusers import AutoencoderKLWan, TorchAoConfig, UniPCMultistepScheduler, WanTransformer3DModel
from torchao.quantization import Int8WeightOnlyConfig
from safetensors.torch import load_file
from opal.plug import PLUG, merge, wan_names

FAST, BASE, DATA, OUT = "models/fastwan2.2-ti2v-5b", "models/wan2.2-ti2v-5b", "data/opal_video", "checkpoints/opal_video/demo"
TARGETS = r".*blocks\.\d+\.(attn[12]\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.(0\.proj|2))"
NAMES = ("dog", "dough", "glass", "surfer")                       # the four test prompts, in train_extra.pt order
FPS, LAT_T = 16, 21                                              # 5 s at 16 fps = 81 frames = 21 latent frames
dev, bf = "cuda", torch.bfloat16
ap = argparse.ArgumentParser()
ap.add_argument("--pieces", type=int, default=2)
ap.add_argument("--no-svi", action="store_true")
ap.add_argument("--wan-vae", action="store_true")            # Wan's own decoder (~5 min a clip at 8 GB) instead of TAEHV Super
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
extra = torch.load(f"{DATA}/train_extra.pt")

tr = WanTransformer3DModel.from_pretrained(BASE, subfolder="transformer", torch_dtype=bf, device_map=dev,
                                           quantization_config=TorchAoConfig(Int8WeightOnlyConfig())).eval()
adapters = list(PLUG) + ([] if a.no_svi else [("svi", 1.0)])     # SVI's card: strength 1.0
path = lambda n: (f"models/longlive-plug/{n}/adapter_model.safetensors" if n != "svi"
                  else "models/svi-pro-5b/SVI_Pro-Wan2.2-TI2V-5B_lora.safetensors")
print("baked in", merge(tr, [(wan_names(load_file(path(n))), w) for n, w in adapters]), "layers", flush=True)
torch.cuda.empty_cache()


@torch.no_grad()
def piece(emb, g, hold=None):
    """One 5-second piece in 4 steps; `hold` (1, 48, n, 22, 40) latent frames stay clean at the start."""
    x = torch.randn(1, 48, LAT_T, 22, 40, generator=g, device=dev, dtype=bf)
    n = 0 if hold is None else hold.shape[2]
    if n:
        x[:, :, :n] = hold
    keep = torch.ones(LAT_T, 11, 20, device=dev)                  # per token (patch 1x2x2): 0 = held clean
    keep[:n] = 0
    sch = UniPCMultistepScheduler.from_pretrained(FAST, subfolder="scheduler")
    sch.set_timesteps(4, device=dev)
    for t in sch.timesteps:
        ts = (keep * t).flatten()[None].to(bf)
        v = tr(hidden_states=x, timestep=ts, encoder_hidden_states=emb, return_dict=False)[0]
        x = sch.step(v.float(), t, x.float(), return_dict=False)[0].to(bf)
        if n:
            x[:, :, :n] = hold
    return x


lats = []
for k, e in enumerate(extra["embeds"]):
    emb = torch.cat([e, e.new_zeros(512 - len(e), e.shape[1])])[None].to(dev, bf)
    g = torch.Generator(dev).manual_seed(1000 + k)                # same noise as the test clips: piece 1 matches them
    ps = [piece(emb, g)]
    for _ in range(a.pieces - 1):
        ps.append(piece(emb, g, torch.cat([ps[0][:, :, :1], ps[-1][:, :, -1:]], 2)))
    lats.append(ps)
    print(f"{NAMES[k]}: {a.pieces} pieces made", flush=True)
del tr; torch.cuda.empty_cache()


def save(name, frames):
    w = imageio_ffmpeg.write_frames(name, (frames[0].shape[1], frames[0].shape[0]), fps=FPS, codec="libx264", quality=None,
                                    output_params=["-crf", "18"], macro_block_size=1)
    w.send(None)
    for f in frames:
        w.send(f.tobytes())
    w.close()
    assert len(frames) == 81 + 76 * (a.pieces - 1)


tag = "" if not a.no_svi else "_nosvi"
if not a.wan_vae:                                                # TAEHV Super (MIT, tools/taehv): user's pick, 2026-11-18
    sys.path.insert(0, "tools/taehv")
    from taehv import TAEHV
    tae = TAEHV("tools/taehv/taew2_2_super.pth").to(dev, torch.float16).eval()
    for k, ps in enumerate(lats):
        t0, frames = time.time(), []
        for i, z in enumerate(ps):
            with torch.no_grad():
                v = tae.decode_video(z.permute(0, 2, 1, 3, 4).half(), parallel=False, show_progress_bar=False)[0]   # T C H W, 0..1
            fr = (v.float() * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            frames += list(fr if i == 0 else fr[5:])
        save(f"{OUT}/{NAMES[k]}{tag}_16fps.mp4", frames)
        print(f"{NAMES[k]}: {len(frames)} frames, tiny decoder {time.time() - t0:.1f} s", flush=True)
    raise SystemExit

vae = AutoencoderKLWan.from_pretrained(FAST, subfolder="vae", torch_dtype=bf).to(dev).eval()
vae.enable_tiling()
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
for k, ps in enumerate(lats):
    t0, frames = time.time(), []
    for i, z in enumerate(ps):
        with torch.no_grad():
            v = vae.decode((z.float() * std + mean).to(bf), return_dict=False)[0][0]
        fr = ((v.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()
        frames += list(fr if i == 0 else fr[5:])                  # the repeated anchor + motion frames
    save(f"{OUT}/{NAMES[k]}{tag}_16fps.mp4", frames)
    print(f"{NAMES[k]}: {len(frames)} frames ({len(frames) / FPS:.1f} s), Wan decoder {time.time() - t0:.0f} s", flush=True)
