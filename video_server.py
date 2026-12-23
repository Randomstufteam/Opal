"""Opal Video's engine: Wan 2.2 TI2V-5B (Alibaba, Apache 2.0) in 8-bit with NVIDIA's LongLive-Plug (Apache 2.0, 4 steps)
baked into its full-precision weights before 8-bit (merging into 8-bit weights lost 61-100% of Plug: junk pictures).
Longer videos are 5-second pieces, each starting from the previous piece's last CARRY latent frames; no SVI-Pro
(user, 2026-11-18). Finished to 1080p at 24 fps by tools/video_finish.py.
server.py starts it when the Video page opens and stops it when chat or Opal Image needs the graphics card.
Localhost only, port 8093. While it runs it keeps checkpoints/PAUSE fresh, so training steps aside.
  text reader (umT5) in 8-bit on the processor; video model in 8-bit on the GPU (~5.5 GB)
  decoder: TAEHV Super (MIT, ~2 s a 10 s clip) when "ultra-fast decoder" is on, else Wan's own (~5 min, a bit sharper)
Videos are saved as MP4 in the user's Videos\\Opal folder, with their latent pieces in Videos\\Opal\\.pieces so they can
be edited: click a thing at a time, SAM 2.1 (Meta, Apache 2.0) outlines it through that piece, and only inside the
outline is re-made from the new description; the result is saved as a new video."""
import gc, json, os, random, re, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from opal.progress import PAUSE, training

PORT = 8093
FAST, BASE = "models/fastwan2.2-ti2v-5b", "models/wan2.2-ti2v-5b"   # FAST's text reader, VAE and scheduler are plain Wan 2.2's
TEXT8 = "models/wan2.2-text-reader-8bit"                       # umT5 already in 8-bit, made from FAST's on first use
BAKED = "models/wan2.2-baked-plug"                             # BASE's transformer + Plug, bf16, made on first use
OUT = Path(os.environ.get("USERPROFILE", ".")) / "Videos" / "Opal"
SAM = "models/sam2.1-large"
NAME = re.compile(r"[\w-]{1,80}\.mp4")
LAT_T, FPS, MAX_PIECES, CARRY = 21, 16, 12, 3                # a piece: 81 frames, 5 s at 16 fps; CARRY = 9 frames
H, W = 544, 960                                               # 640x352 drew coloured pegs at the bottom edge on some seeds
state = {"status": "starting", "msg": "Starting Opal Video..."}
M = {}
gpu = threading.Lock()


def keep_pause():
    while True:                                               # stale after 90 s once this process is gone
        open(PAUSE, "a").close(); os.utime(PAUSE); time.sleep(20)


def load():
    try:
        os.makedirs("checkpoints", exist_ok=True)
        threading.Thread(target=keep_pause, daemon=True).start()
        while training():
            state["msg"] = "Pausing training to free the graphics card..."
            time.sleep(2)
        state["msg"] = "Loading Opal Video (about a minute)..."
        import torch
        from diffusers import TorchAoConfig, WanTransformer3DModel
        from torchao.quantization import Int8WeightOnlyConfig
        from transformers import AutoTokenizer, UMT5EncoderModel, TorchAoConfig as TextAoConfig
        from safetensors.torch import load_file
        from opal.plug import PLUG, bake, wan_names
        sys.path.insert(0, "tools/taehv")
        from taehv import TAEHV
        bf = torch.bfloat16
        M["tok"] = AutoTokenizer.from_pretrained(FAST, subfolder="tokenizer")
        if not os.path.exists(f"{TEXT8}/config.json"):           # once: 11 GB -> 5.5 GB file (it filled 16 GB of RAM every open)
            state["msg"] = "Preparing Opal Video for first use (a few minutes, once)..."
            te = UMT5EncoderModel.from_pretrained(FAST, subfolder="text_encoder", torch_dtype=bf, device_map="cpu",
                                                  quantization_config=TextAoConfig(Int8WeightOnlyConfig()))
            te.save_pretrained(f"{TEXT8}.part", safe_serialization=False)   # torchao's 8-bit weights only save this way
            del te; gc.collect()
            os.replace(f"{TEXT8}.part", TEXT8)
            state["msg"] = "Loading Opal Video..."
        M["te"] = UMT5EncoderModel.from_pretrained(TEXT8, torch_dtype=bf, device_map="cpu").eval()
        if not os.path.exists(f"{BAKED}/config.json"):           # once, ~1-2 min, ~10 GB on disk
            state["msg"] = "Preparing Opal Video for first use (a few minutes, once)..."
            adds = [(wan_names(load_file(f"models/longlive-plug/{n}/adapter_model.safetensors")), w) for n, w in PLUG]
            bake(f"{BASE}/transformer", f"{BAKED}.part", adds)
            os.replace(f"{BAKED}.part", BAKED)
            state["msg"] = "Loading Opal Video..."
        M["tr"] = WanTransformer3DModel.from_pretrained(BAKED, torch_dtype=bf, device_map="cuda",
                                                        quantization_config=TorchAoConfig(Int8WeightOnlyConfig())).eval()
        M["tae"] = TAEHV("tools/taehv/taew2_2_super.pth").to("cuda", torch.float16).eval()
        torch.cuda.empty_cache()
        state.update(status="ok", msg="Ready")
    except Exception as e:
        state.update(status="error", msg=f"Opal Video couldn't load: {e}")
        raise


def embed(prompt):
    import torch
    t = M["tok"]([prompt], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_tensors="pt")
    with torch.no_grad():
        e = M["te"](t.input_ids, t.attention_mask).last_hidden_state[0]
    n = int(t.attention_mask.sum())
    return torch.cat([e[:n], e.new_zeros(512 - n, e.shape[1])])[None].to("cuda", torch.bfloat16)   # Wan pads with zeros


def piece(emb, g, hold=None):
    """One 5-second piece in 4 steps. `hold`: the previous piece's last latent frames, kept clean at the start."""
    import torch
    from diffusers import UniPCMultistepScheduler
    tr, bf = M["tr"], torch.bfloat16
    x = torch.randn(1, 48, LAT_T, H // 16, W // 16, generator=g, device="cuda", dtype=bf)
    n = 0 if hold is None else hold.shape[2]
    if n:
        x[:, :, :n] = hold
    keep = torch.ones(LAT_T, H // 32, W // 32, device="cuda")            # per token (patch 1x2x2): 0 = held clean
    keep[:n] = 0
    sch = UniPCMultistepScheduler.from_pretrained(FAST, subfolder="scheduler")
    sch.set_timesteps(4, device="cuda")
    with torch.no_grad():
        for t in sch.timesteps:
            v = tr(hidden_states=x, timestep=(keep * t).flatten()[None].to(bf), encoder_hidden_states=emb, return_dict=False)[0]
            x = sch.step(v.float(), t, x.float(), return_dict=False)[0].to(bf)
            if n:
                x[:, :, :n] = hold
    return x


def decode(z, fast):
    """Latent piece -> 81 frames, H×W×3 uint8."""
    import torch
    with torch.no_grad():
        if fast:
            v = M["tae"].decode_video(z.permute(0, 2, 1, 3, 4).half(), parallel=False, show_progress_bar=False)[0]
            return list((v.float() * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        if "vae" not in M:
            from diffusers import AutoencoderKLWan
            M["vae"] = AutoencoderKLWan.from_pretrained(FAST, subfolder="vae", torch_dtype=torch.bfloat16).to("cuda").eval()
            M["vae"].enable_tiling()                             # whole pieces spill past 8 GB
        vae = M["vae"]
        mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to("cuda")
        std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to("cuda")
        v = vae.decode((z.float() * std + mean).to(torch.bfloat16), return_dict=False)[0][0]
        return list(((v.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy())


def make(req):
    import torch
    from tools.video_finish import finish
    prompt = str(req.get("prompt", "")).strip()[:2000]
    if not prompt:
        raise ValueError("Describe the video first")
    pieces = int(req.get("pieces", 2))
    if not 1 <= pieces <= MAX_PIECES:
        raise ValueError(f"Length must be 1 to {MAX_PIECES} pieces of 5 seconds")
    fast_dec, fast_up = bool(req.get("fast_decoder", True)), bool(req.get("fast_upscaler", True))
    seed = int(req["seed"]) if str(req.get("seed", "")).strip().lstrip("-").isdigit() else random.randrange(2**31)
    t0 = time.time()
    state["msg"] = "Reading your prompt..."
    emb = embed(prompt)
    g = torch.Generator("cuda").manual_seed(seed)
    ps = []
    for i in range(pieces):
        state["msg"] = f"Making the video: part {i + 1} of {pieces}"
        ps.append(piece(emb, g, None if i == 0 else ps[-1][:, :, -CARRY:]))
    name = f"opal_{time.strftime('%Y%m%d_%H%M%S')}_{seed}.mp4"
    n = render(ps, name, fast_dec, fast_up)
    return {"file": name, "seconds": round(time.time() - t0, 1), "length": round(n / 24, 1), "seed": seed,
            "width": 1920, "height": 1080}


def render(ps, name, fast_dec, fast_up):
    """Latent pieces -> the finished 1080p MP4 in OUT, plus the pieces in OUT/.pieces for editing. Returns frames written."""
    import torch
    from tools.video_finish import finish
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ".pieces").mkdir(exist_ok=True)
    torch.save({"z": [z.cpu() for z in ps], "fast_dec": fast_dec, "fast_up": fast_up}, OUT / ".pieces" / f"{name[:-4]}.pt")
    frames = []
    for i, z in enumerate(ps):
        state["msg"] = f"Turning it into pictures: part {i + 1} of {len(ps)}"
        fr = decode(z, fast_dec)
        frames += fr if i == 0 else fr[1 + 4 * (CARRY - 1):]     # the carried frames are already in the last piece
    torch.cuda.empty_cache()
    state["msg"] = "Smoothing to 24 frames a second..."
    n = finish(frames, FPS, str(OUT / name), fast_up,
               tick=lambda d, t: state.update(msg=f"Upscaling to 1080p: {100 * d // t}%"))
    torch.cuda.empty_cache()
    return n


def locate(t, pieces):
    """Seconds into the finished video -> (piece, frame inside that piece's 81)."""
    full, skip = 4 * (LAT_T - 1) + 1, 1 + 4 * (CARRY - 1)    # 81 frames a piece; later pieces skip their 9 carried ones
    g = max(0, round(t * FPS))
    if g < full:
        return 0, g
    i = 1 + (g - full) // (full - skip)
    return (i, g - full - (full - skip) * (i - 1) + skip) if i < pieces else (pieces - 1, full - 1)


assert [locate(s, 3) for s in (0, 80 / 16, 81 / 16, 153 / 16, 99)] == [(0, 0), (0, 80), (1, 9), (2, 9), (2, 80)]


def outline(frames, f, x, y):
    """SAM 2.1: the thing at pixel (x, y) of frame f, followed both ways through the piece -> (frames, H, W) 0/1 array."""
    import numpy as np, torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    if "sam" not in M:
        M["samp"] = Sam2VideoProcessor.from_pretrained(SAM)
        M["sam"] = Sam2VideoModel.from_pretrained(SAM).to(dtype=torch.bfloat16).eval()
    p, m = M["samp"], M["sam"].to("cuda")
    s = p.init_video_session(video=frames, inference_device="cuda", video_storage_device="cpu", dtype=torch.bfloat16)
    p.add_inputs_to_inference_session(inference_session=s, frame_idx=f, obj_ids=1, input_points=[[[[x, y]]]], input_labels=[[[1]]])
    out = np.zeros((len(frames), H, W), np.float32)
    with torch.no_grad():
        m(inference_session=s, frame_idx=f)
        for rev in (False, True):
            for o in m.propagate_in_video_iterator(s, start_frame_idx=f, reverse=rev):
                out[o.frame_idx] = p.post_process_masks([o.pred_masks], original_sizes=[[H, W]], binarize=True)[0][0, 0].cpu().numpy()
    del s
    M["sam"].to("cpu"); torch.cuda.empty_cache()                 # left on the card, it pushed repaint past 8 GB: 5x slower
    return out


COLOURS = {"black": (28, 28, 30), "white": (235, 235, 235), "grey": (128, 128, 130), "gray": (128, 128, 130),
           "silver": (180, 182, 188), "red": (210, 30, 30), "orange": (240, 130, 30), "yellow": (240, 210, 40),
           "gold": (210, 170, 60), "green": (40, 170, 60), "blue": (40, 90, 230), "purple": (130, 50, 200),
           "pink": (240, 120, 180), "brown": (120, 75, 40)}


def tint(frames, px, change):
    """Colour hint: the first colour named in `change`, painted over the outline keeping light and shade. The model
    can't change colour from noise alone: at full noise it removed the thing, at 94% the old colour survived."""
    import numpy as np, re as _re
    words = _re.findall(r"[a-z]+", change.lower())
    rgb = next((COLOURS[w] for w in words if w in COLOURS), None)
    if rgb is None:
        return None
    a = np.stack(frames).astype(np.float32)
    lum = a.mean(-1, keepdims=True) / 255
    return np.where(px[..., None] > 0, (lum * np.array(rgb, np.float32) * 1.6).clip(0, 255), a)


def repaint(z0, emb, mask, g, start=1):
    """Re-make z0 only where mask is 1, from the noise level of step `start` (of 4) with the new description. Outside
    stays exactly z0 and is handed to the model as clean (timestep 0, like a carried frame), so it draws the inside to
    fit around it; telling it the whole picture was noisy drew a separate scene inside the outline (2026-11-19)."""
    import torch
    import torch.nn.functional as F
    from diffusers import UniPCMultistepScheduler
    bf = torch.bfloat16
    tok = F.max_pool3d(mask, (1, 2, 2))[0, 0]                         # the model's patches are 1x2x2 latent cells
    mask = tok.repeat_interleave(2, 1).repeat_interleave(2, 2)[None, None]
    sch = UniPCMultistepScheduler.from_pretrained(FAST, subfolder="scheduler")
    sch.set_timesteps(4, device="cuda")
    sch.set_begin_index(start)
    sg, z0 = sch.sigmas.to("cuda"), z0.float()
    noise = torch.randn(z0.shape, generator=g, device="cuda")
    x = mask * (sg[start] * noise + (1 - sg[start]) * z0) + (1 - mask) * z0   # flow matching: (1 - sigma) clean + sigma noise
    with torch.no_grad():
        for t in sch.timesteps[start:]:
            v = M["tr"](hidden_states=x.to(bf), timestep=(tok * t).flatten()[None].to(bf),
                        encoder_hidden_states=emb, return_dict=False)[0]
            x = mask * sch.step(v.float(), t, x, return_dict=False)[0] + (1 - mask) * z0
    return x.to(bf)


def edit(req):
    """Change one thing: the user's click (x, y as 0-1 of the picture) at `time` seconds, re-made as `prompt`.
    shortcut: only the 5-second piece that time falls in is changed, and the whole video is finished again
    (~1-2 min for 10 s); add 'from here on' / 'whole video' reach and re-finish only changed frames when needed.
    shortcut: big changes work for colours (a named colour becomes a tint hint); other wording only nudges the outlined
    thing, since the old picture survives the noise. Something else entirely needs a hint picture: add when asked."""
    import numpy as np, torch
    import torch.nn.functional as F
    t0 = time.time()
    name = str(req.get("file", ""))
    src = OUT / ".pieces" / f"{name[:-4]}.pt"
    if not NAME.fullmatch(name) or not src.exists():
        raise ValueError("This video can't be edited: it was made before editing was added")
    change = str(req.get("prompt", "")).strip()[:2000]
    if not change:
        raise ValueError("Describe how it should look")
    x, y, at = float(req.get("x", -1)), float(req.get("y", -1)), float(req.get("time", 0))
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Click on the thing to change first")
    d = torch.load(src, weights_only=True)
    ps = [z.to("cuda") for z in d["z"]]
    i, f = locate(at, len(ps))
    state["msg"] = "Finding what you clicked..."
    fr = decode(ps[i], True)
    px = outline(fr, f, x * (W - 1), y * (H - 1))
    hint = tint(fr, px, change)
    z = ps[i]
    if hint is not None:                                                  # TAEHV's encoder: close enough under 94% noise
        with torch.no_grad():
            z = M["tae"].encode_video(torch.from_numpy(hint / 255).permute(0, 3, 1, 2)[None].to("cuda", torch.float16),
                                      parallel=False, show_progress_bar=False).permute(0, 2, 1, 3, 4).to(torch.bfloat16)
    mk = torch.from_numpy(px)[None, None]
    mk = torch.cat([mk[:, :, :1], F.max_pool3d(mk[:, :, 1:], (4, 1, 1))], 2)  # Wan packs frame 0, then 4 frames per latent
    mk = F.max_pool3d(F.max_pool3d(mk, (1, 16, 16)), 3, 1, 1)             # latent grid, grown one cell to blend the edge
    if i:
        mk[:, :, :CARRY] = 0                                             # carried frames stay as the last piece left them
    if not mk.any():
        raise ValueError("Couldn't find anything where you clicked in that part of the video")
    state["msg"] = "Changing it..."
    seed = random.randrange(2**31)
    mk = mk.to("cuda")
    z = mk * z + (1 - mk) * ps[i]                                         # hint only inside; outside stays exact
    ps[i] = repaint(z.to(torch.bfloat16), embed(change), mk, torch.Generator("cuda").manual_seed(seed), start=1)
    new = f"opal_{time.strftime('%Y%m%d_%H%M%S')}_{seed}_edit.mp4"
    n = render(ps, new, d["fast_dec"], d["fast_up"])
    return {"file": new, "seconds": round(time.time() - t0, 1), "length": round(n / 24, 1), "seed": seed,
            "width": 1920, "height": 1080, "share": round(float(mk.mean()) * 100, 1)}


class Handler(BaseHTTPRequestHandler):
    def reply(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(state) if self.path == "/health" else self.send_error(404)

    def do_POST(self):
        if self.headers.get("Host") != f"127.0.0.1:{PORT}":   # only server.py, on this PC
            return self.send_error(403)
        job = {"/make": make, "/edit": edit}.get(self.path)
        if not job:
            return self.send_error(404)
        if state["status"] != "ok":
            return self.reply({"error": state["msg"]}, 503)
        try:
            req = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 100_000)))
            with gpu:
                state["status"] = "busy"
                try:
                    self.reply(job(req))
                finally:
                    state.update(status="ok", msg="Ready")
        except ValueError as e:
            self.reply({"error": str(e)}, 400)
        except Exception as e:
            self.reply({"error": f"Something went wrong: {e}"}, 500)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=load, daemon=True).start()
    print(f"Opal Video engine on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
