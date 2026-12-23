"""Opal Image's engine: draws with FLUX.2 [klein] 4B (Black Forest Labs, Apache 2.0) with Opal's trained add-on baked in, and enlarges with
Real-ESRGAN x4plus (Xintao Wang, BSD-3-Clause). server.py starts it when the Image page opens and stops it when chat
needs the graphics card. Localhost only, port 8092. While it runs it keeps checkpoints/PAUSE fresh, so Opal Image
training saves and steps aside (it carries on once this engine stops).
  drawing model: FP8 weights and maths on the GPU (~4 GB); text reader in 8-bit on the processor (~7 s per prompt)
Pictures are saved as PNG in the user's Pictures\\Opal folder."""
import io, json, os, re, random, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from opal.progress import PAUSE, training
from opal import merge_image

PORT = 8092
FAST = "models/flux2-klein-4b"
TUNED = "models/opal-image-4b"                                # FAST with the trained add-on baked in (opal/merge_image.py)
# the text reader, tokenizer and decoder are byte-identical in both klein repos: a developer PC reuses the base model's
BASE = FAST if os.path.isdir(f"{FAST}/text_encoder") else "models/flux2-klein-base-4b"
UPSCALER = "models/upscaler/RealESRGAN_x4plus.pth"
OUT = Path(os.environ.get("USERPROFILE", ".")) / "Pictures" / "Opal"
NAME = re.compile(r"[\w-]{1,80}\.png")
MAX_PIXELS, MIN_SIDE, MAX_SIDE = 2048 * 2048, 256, 2880
state = {"status": "starting", "msg": "Starting Opal Image..."}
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
            state["msg"] = "Pausing Opal Image training to free the graphics card..."
            time.sleep(2)
        if not os.path.isdir(f"{TUNED}/transformer") and os.path.exists(merge_image.ADDON):
            state["msg"] = "Preparing Opal Image for first use (about a minute)..."
            merge_image.merge(drop_original=not os.path.isdir(".venv"))   # a developer PC keeps the plain model for training checks
        state["msg"] = "Loading Opal Image..."
        import torch
        from diffusers import (AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline,
                               Flux2Transformer2DModel, TorchAoConfig)
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, Int8WeightOnlyConfig
        from transformers import AutoTokenizer, Qwen3ForCausalLM, TorchAoConfig as TextAoConfig
        from opal.chunked_flux2 import use as chunked
        bf = torch.bfloat16
        M["tok"] = AutoTokenizer.from_pretrained(BASE, subfolder="tokenizer")
        # 28 of 36 layers: the drawing model only reads layers 9, 18 and 27, so the rest would be wasted work.
        # 8-bit on the processor: ~5 GB of RAM instead of ~6.5 GB in bf16, which made 16 GB PCs swap (user, 2026-11-15)
        M["te"] = Qwen3ForCausalLM.from_pretrained(BASE, subfolder="text_encoder", num_hidden_layers=28, torch_dtype=bf,
                                                   device_map="cpu", quantization_config=TextAoConfig(Int8WeightOnlyConfig())).eval()
        # FP8 weights and maths (user's pick, 2026-11-15; the RTX 40 series runs FP8 natively; bitsandbytes' fp16 maths overflow FLUX)
        tr = Flux2Transformer2DModel.from_pretrained(TUNED if os.path.isdir(TUNED) else FAST, subfolder="transformer", torch_dtype=bf, device_map="cuda",
                                                     quantization_config=TorchAoConfig(Float8DynamicActivationFloat8WeightConfig()))
        chunked(tr)                                            # 4 MP: 8.9 GB peak (spilled, ~4.5 min) -> 5.9 GB, ~42 s
        vae = AutoencoderKLFlux2.from_pretrained(BASE, subfolder="vae", torch_dtype=bf).to("cuda").eval()
        vae.enable_tiling()                                    # 2-4 MP pictures decode in pieces to fit 8 GB
        M["pipe"] = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(FAST, subfolder="scheduler"),
                                       vae=vae, text_encoder=None, tokenizer=None, transformer=tr, is_distilled=True)
        M["pipe"].set_progress_bar_config(disable=True)
        state.update(status="ok", msg="Ready")
    except Exception as e:
        state.update(status="error", msg=f"Opal Image couldn't load: {e}")
        raise


def embed(prompt):
    import torch
    tok, te = M["tok"], M["te"]
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    x = tok(text, return_tensors="pt", padding="max_length", truncation=True, max_length=512)   # as the pipeline does
    with torch.no_grad():
        hs = te(input_ids=x.input_ids, attention_mask=x.attention_mask, output_hidden_states=True, use_cache=False).hidden_states
    return torch.stack([hs[k] for k in (9, 18, 27)], 1).permute(0, 2, 1, 3).reshape(1, 512, -1).to("cuda", torch.bfloat16)


def size(w, h):
    w, h = int(w) // 16 * 16, int(h) // 16 * 16
    if not (MIN_SIDE <= w <= MAX_SIDE and MIN_SIDE <= h <= MAX_SIDE) or w * h > MAX_PIXELS * 1.01:
        raise ValueError(f"Size must be {MIN_SIDE}-{MAX_SIDE} pixels a side and at most 4 megapixels")
    return w, h


def draw(req):
    import torch
    prompt = str(req.get("prompt", "")).strip()[:2000]
    if not prompt:
        raise ValueError("Describe the picture first")
    w, h = size(req.get("width", 1024), req.get("height", 1024))
    seed = int(req["seed"]) if str(req.get("seed", "")).strip().lstrip("-").isdigit() else random.randrange(2**31)
    t = time.time()
    e = embed(prompt)
    pipe = M["pipe"]
    with torch.no_grad():
        lat = pipe(prompt_embeds=e, height=h, width=w, num_inference_steps=4, guidance_scale=1.0,
                   generator=torch.Generator("cuda").manual_seed(seed), output_type="latent").images
        torch.cuda.empty_cache()                               # hand the drawing's leftovers back before decoding
        img = pipe.image_processor.postprocess(pipe.vae.decode(lat.to(torch.bfloat16), return_dict=False)[0], output_type="pil")[0]
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"opal_{time.strftime('%Y%m%d_%H%M%S')}_{seed}.png"
    img.save(OUT / name)
    torch.cuda.empty_cache()
    return {"file": name, "width": w, "height": h, "seed": seed, "seconds": round(time.time() - t, 1)}


def upscaler():
    if "up" not in M:
        import spandrel
        M["up"] = spandrel.ModelLoader().load_from_file(UPSCALER).cuda().eval().half()
    return M["up"]


def upscale(req):
    """2x, or 4K (3840 on the long side). Real-ESRGAN always makes 4x; the result is resized down to the target.
    Runs in 384-pixel tiles with a 16-pixel overlap, so any size fits 8 GB."""
    import numpy as np, torch
    from PIL import Image
    name, mode = str(req.get("file", "")), req.get("mode")
    if not NAME.fullmatch(name) or not (OUT / name).exists() or mode not in ("2x", "4k"):
        raise ValueError("Pick a picture and 2x or 4K")
    src = Image.open(OUT / name).convert("RGB")
    W, H = src.size
    long = max(W, H)
    target = min(long * 2, 4096) if mode == "2x" else 3840
    if target <= long:
        raise ValueError(f"This picture is already {W}×{H}; {'4K' if mode == '4k' else '2x'} wouldn't make it bigger")
    t, model = time.time(), upscaler()
    x = torch.from_numpy(np.asarray(src)).permute(2, 0, 1)[None].cuda().half() / 255
    out = torch.zeros(1, 3, H * 4, W * 4, dtype=torch.uint8)
    T, P = 384, 16
    with torch.no_grad():
        for y in range(0, H, T):
            for x0 in range(0, W, T):
                ya, xa, yb, xb = max(y - P, 0), max(x0 - P, 0), min(y + T + P, H), min(x0 + T + P, W)
                o = model(x[..., ya:yb, xa:xb]).clamp(0, 1)
                th, tw = min(T, H - y) * 4, min(T, W - x0) * 4
                oy, ox = (y - ya) * 4, (x0 - xa) * 4
                out[..., y * 4:y * 4 + th, x0 * 4:x0 * 4 + tw] = (o[..., oy:oy + th, ox:ox + tw] * 255).round().byte().cpu()
    big = Image.fromarray(out[0].permute(1, 2, 0).numpy())
    s = target / long
    big = big.resize((round(W * s), round(H * s)), Image.LANCZOS)
    new = name[:-4].split("_x")[0] + ("_x4k" if mode == "4k" else "_x2") + ".png"
    big.save(OUT / new)
    if req.get("replace"):                                     # drawn and enlarged in one go: keep only the big one (user, 2026-11-17)
        (OUT / name).unlink()
    torch.cuda.empty_cache()
    return {"file": new, "width": big.width, "height": big.height, "seconds": round(time.time() - t, 1)}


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
        fn = {"/draw": draw, "/upscale": upscale}.get(self.path)
        if not fn:
            return self.send_error(404)
        if state["status"] != "ok":
            return self.reply({"error": state["msg"]}, 503)
        try:
            req = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 100_000)))
            with gpu:
                self.reply(fn(req))
        except ValueError as e:
            self.reply({"error": str(e)}, 400)
        except Exception as e:
            self.reply({"error": f"Something went wrong: {e}"}, 500)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=load, daemon=True).start()
    print(f"Opal Image engine on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
