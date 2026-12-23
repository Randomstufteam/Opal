"""Opal Image Flash engine: Bonsai Image Ternary 4B (Prism ML, Inc., Apache 2.0;
prism-ml/bonsai-image-ternary-4B-gemlite-2bit) built from FLUX.2 [klein] 4B and Qwen3-4B.
Runs in tools/bonsai-image/.venv using Gemlite + HQQ + triton-windows (~4.55 GB VRAM).
Upscaling uses Real-ESRGAN x4plus (BSD-3-Clause) in 384-px tiles.
Localhost only, port 8102. Keeps checkpoints/PAUSE fresh while running so training steps aside.
Pictures are saved as PNG in the user's Pictures\\Opal folder."""
import json, os, random, re, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from opal.progress import PAUSE, training

# Keep Triton's JIT cache out of deep repo paths to avoid Windows MAX_PATH (260) issues
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(os.environ.get("LOCALAPPDATA", "."), "Opal", "triton"))

PORT = 8102
MODEL_DIR = os.path.abspath(os.path.join("models", "bonsai-image-ternary-4b"))
TRANS_DIR = os.path.join(MODEL_DIR, "transformer-gemlite-int2")
TE_DIR = os.path.join(MODEL_DIR, "text_encoder-hqq-4bit")
TOK_DIR = os.path.join(TE_DIR, "tokenizer")
VAE_DIR = os.path.join(MODEL_DIR, "vae")
UPSCALER = os.path.join("models", "upscaler", "RealESRGAN_x4plus.pth")
OUT = Path(os.environ.get("USERPROFILE", ".")) / "Pictures" / "Opal"
NAME = re.compile(r"[\w-]{1,80}\.png")
MAX_PIXELS, MIN_SIDE, MAX_SIDE = 2048 * 2048, 256, 2880

state = {"status": "starting", "msg": "Starting Opal Image Flash..."}
M = {}
gpu = threading.Lock()


def keep_pause():
    while True:
        open(PAUSE, "a").close(); os.utime(PAUSE); time.sleep(20)


def load():
    try:
        os.makedirs("checkpoints", exist_ok=True)
        os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)
        threading.Thread(target=keep_pause, daemon=True).start()
        while training():
            state["msg"] = "Pausing training to free the graphics card..."
            time.sleep(2)
        for p in (TRANS_DIR, TE_DIR, TOK_DIR, VAE_DIR):
            if not os.path.isdir(p):
                raise FileNotFoundError(f"Missing Opal Image Flash directory: {p}")

        state["msg"] = "Loading Opal Image Flash (Bonsai Image)..."
        import torch
        from backend_gpu.pipeline_gpu import GpuPipeline

        pipe = GpuPipeline(
            backend="bonsai-ternary-gemlite",
            binary_transformer_path=TRANS_DIR,
            ternary_transformer_path=TRANS_DIR,
            text_encoder_path=TE_DIR,
            vae_path=VAE_DIR,
            tokenizer_path=TOK_DIR,
            device="cuda:0",
        )
        pipe.prewarm()
        if hasattr(pipe._vae, "enable_tiling"):
            pipe._vae.enable_tiling()
        torch.cuda.empty_cache()
        M["pipe"] = pipe
        state.update(status="ok", msg="Ready")
    except Exception as e:
        state.update(status="error", msg=f"Opal Image Flash couldn't load: {e}")
        raise


def size(w, h):
    w, h = max(MIN_SIDE, int(w) // 32 * 32), max(MIN_SIDE, int(h) // 32 * 32)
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

    t0 = time.time()
    state["msg"] = f"Drawing {w}×{h} with Bonsai Image..."
    png_bytes = M["pipe"].generate_png(prompt=prompt, seed=seed, steps=4, height=h, width=w, guidance=1.0)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"opal_flash_{time.strftime('%Y%m%d_%H%M%S')}_{seed}.png"
    (OUT / name).write_bytes(png_bytes)
    torch.cuda.empty_cache()
    state["msg"] = "Ready"
    return {"file": name, "width": w, "height": h, "seed": seed, "seconds": round(time.time() - t0, 1), "model": "flash"}


def upscaler():
    if "up" not in M:
        import spandrel
        M["up"] = spandrel.ModelLoader().load_from_file(UPSCALER).cuda().eval().half()
    return M["up"]


def upscale(req):
    import numpy as np, torch
    from PIL import Image
    name, mode = str(req.get("file", "")), req.get("mode")
    if not NAME.fullmatch(name) or not (OUT / name).exists() or mode not in ("2x", "4k"):
        raise ValueError("Pick a picture and 2x or 4K")
    src = Image.open(OUT / name).convert("RGB")
    W, H = src.size
    long_side = max(W, H)
    target = min(long_side * 2, 4096) if mode == "2x" else 3840
    if target <= long_side:
        raise ValueError(f"This picture is already {W}×{H}; {'4K' if mode == '4k' else '2x'} wouldn't make it bigger")

    t0 = time.time()
    if os.path.exists(UPSCALER):
        model = upscaler()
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
    else:
        big = src
    s = target / long_side
    big = big.resize((round(W * s), round(H * s)), Image.LANCZOS)
    new = name[:-4].split("_x")[0] + ("_x4k" if mode == "4k" else "_x2") + ".png"
    big.save(OUT / new)
    if req.get("replace"):
        (OUT / name).unlink()
    torch.cuda.empty_cache()
    state["msg"] = "Ready"
    return {"file": new, "width": big.width, "height": big.height, "seconds": round(time.time() - t0, 1), "model": "flash"}


class Handler(BaseHTTPRequestHandler):
    def reply(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply(state) if self.path == "/health" else self.send_error(404)

    def do_POST(self):
        if self.headers.get("Host") != f"127.0.0.1:{PORT}":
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
            state["msg"] = "Ready"
            self.reply({"error": str(e)}, 400)
        except Exception as e:
            state["msg"] = "Ready"
            self.reply({"error": f"Something went wrong: {e}"}, 500)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=load, daemon=True).start()
    print(f"Opal Image Flash engine on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
