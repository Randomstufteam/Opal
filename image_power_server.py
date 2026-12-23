"""Opal Image Power engine: Qwen-Image-2512 (Alibaba Cloud, Apache 2.0; vantagewithai Q2_K_M GGUF)
with LightX2V 4-step Lightning LoRA (Apache 2.0) running on PyTorch + diffusers (44/60 blocks pinned
on CUDA, 16 blocks streamed on demand -> ~27 s at 1024x1024, ~14 s at 512x512 on an 8 GB card),
Qwen2.5-VL-7B-Instruct text encoder (Apache 2.0, Unsloth GGUF) via stable-diffusion.cpp DGL on CPU
(~4.9 s, 0 GB VRAM, cached across prompts), TAEHV taew2_1 tiny decoder (MIT, 21.6 MB — not the
built-in VAE), and NVIDIA RTX Video Super Resolution (ULTRA) for fast 2x / 4K upscaling.

Localhost only, port 8095. Keeps checkpoints/PAUSE fresh while running so training steps aside.
Pictures are saved as PNG in the user's Pictures\\Opal folder."""
import collections, json, math, os, random, re, subprocess, sys, tempfile, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from opal.progress import PAUSE, training

PORT = 8095
SD_CLI = os.path.join("tools", "sd.cpp", "sd-cli.exe")
MODEL_DIR = os.path.join("models", "qwen-image-2512")
DIT_GGUF = os.path.join(MODEL_DIR, "Qwen-Image-2512-Q2_K_M.gguf")
DIT_CFG = os.path.join(MODEL_DIR, "transformer_cfg")
LORA_4STEP = os.path.join(MODEL_DIR, "Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors")
LLM_GGUF = os.path.join(MODEL_DIR, "Qwen2.5-VL-7B-Instruct-UD-Q4_K_XL.gguf")
TAE_PATH = os.path.join(MODEL_DIR, "taew2_1.safetensors")
UPSCALER_FALLBACK = os.path.join("models", "upscaler", "RealESRGAN_x4plus.pth")
OUT = Path(os.environ.get("USERPROFILE", ".")) / "Pictures" / "Opal"
NAME = re.compile(r"[\w-]{1,80}\.png")
MAX_PIXELS, MIN_SIDE, MAX_SIDE = 2048 * 2048, 256, 2880
NATIVE_MAX_PIXELS = 1344 * 1344                                # above ~1.8 MP, draw native ~1 MP then RTX VSR ULTRA
N_CUDA_BLOCKS = 44                                             # 44/60 blocks on CUDA (~5.56 GB VRAM, safe headroom for 4K VSR)

state = {"status": "starting", "msg": "Starting Opal Image Power..."}
M = {}
COND_CACHE = collections.OrderedDict()                         # prompt -> numpy float32 (L, 3584), max 8 entries
gpu = threading.Lock()


def keep_pause():
    while True:
        open(PAUSE, "a").close(); os.utime(PAUSE); time.sleep(20)


def _pre_cuda(m, inp):
    m.to("cuda", non_blocking=True)


def _post_cpu(m, inp, out):
    m.to("cpu", non_blocking=True)


def load():
    try:
        os.makedirs("checkpoints", exist_ok=True)
        threading.Thread(target=keep_pause, daemon=True).start()
        while training():
            state["msg"] = "Pausing training to free the graphics card..."
            time.sleep(2)
        for p in (SD_CLI, DIT_GGUF, os.path.join(DIT_CFG, "config.json"), LORA_4STEP, LLM_GGUF, TAE_PATH):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing required file: {p}")

        state["msg"] = "Loading Opal Image Power (Qwen-Image-2512)..."
        import torch
        from safetensors.torch import load_file
        from diffusers import QwenImageTransformer2DModel, GGUFQuantizationConfig

        tr = QwenImageTransformer2DModel.from_single_file(
            DIT_GGUF,
            quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
            torch_dtype=torch.bfloat16,
            config=DIT_CFG,
        )
        raw = load_file(LORA_4STEP)
        peft_sd = {}
        for k, v in raw.items():
            if k.endswith(".lora_down.weight"):
                peft_sd[k[:-len(".lora_down.weight")] + ".lora_A.weight"] = v
            elif k.endswith(".lora_up.weight"):
                base = k[:-len(".lora_up.weight")]
                rank = raw[base + ".lora_down.weight"].shape[0]
                alpha = float(raw[base + ".alpha"].item()) if (base + ".alpha") in raw else float(rank)
                peft_sd[base + ".lora_B.weight"] = v * (alpha / rank) if abs(alpha - rank) > 1e-6 else v
        del raw
        tr.load_lora_adapter(peft_sd, adapter_name="lightning", prefix=None)
        del peft_sd
        tr.eval()

        for name, child in tr.named_children():
            if name != "transformer_blocks":
                child.to("cuda")
        for i, blk in enumerate(tr.transformer_blocks):
            if i < N_CUDA_BLOCKS:
                blk.to("cuda")
            else:
                blk.register_forward_pre_hook(_pre_cuda)
                blk.register_forward_hook(_post_cpu)

        sys.path.insert(0, os.path.join("tools", "taehv"))
        from taehv import TAEHV
        tae = TAEHV(checkpoint_path=None, latent_channels=16, patch_size=1)
        tae.load_state_dict(load_file(TAE_PATH), strict=True)
        tae = tae.to("cuda", torch.float16).eval()

        torch.cuda.empty_cache()
        M["tr"] = tr
        M["tae"] = tae
        state.update(status="ok", msg="Ready")
    except Exception as e:
        state.update(status="error", msg=f"Opal Image Power couldn't load: {e}")
        raise


def encode_prompt(prompt):
    """Encode prompt via Qwen2.5-VL-7B-Instruct GGUF on CPU using sd-cli DGL (0 GB VRAM, ~4.9 s).
    Cached by prompt text so re-rolling seeds or changing resolution is instant."""
    import numpy as np, torch
    if prompt in COND_CACHE:
        COND_CACHE.move_to_end(prompt)
        arr = COND_CACHE[prompt]
    else:
        llm_rel = LLM_GGUF.replace("\\", "/")
        dgl_src = (
            "# version: 0.0.0\n"
            "var {\n"
            f"    text_path = {json.dumps(llm_rel)}\n"
            f"    prompt = {json.dumps(prompt)}\n"
            "}\n"
            "fn main() {\n"
            '    text = load_text_encoder(text_path, family = "qwen_image", backend = "cpu", params_backend = "cpu")\n'
            "    pos = encode_prompt(text, prompt, width = 1024, height = 1024)\n"
            "    return {cond = pos.crossattn}\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory(prefix="opal_qwen_te_") as td:
            dgl_path = os.path.join(td, "encode.dgl")
            npy_path = os.path.join(td, "cond.npy")
            with open(dgl_path, "w", encoding="utf-8") as f:
                f.write(dgl_src)
            p = subprocess.run(
                [SD_CLI, "-M", "dgl", "--script", dgl_path, "--tensor", "cond", npy_path],
                capture_output=True, text=True, errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if p.returncode != 0 or not os.path.exists(npy_path):
                tail = (p.stdout + "\n" + p.stderr)[-800:]
                raise RuntimeError(f"Qwen2.5-VL prompt encoding failed: {tail}")
            arr = np.load(npy_path).copy()
        COND_CACHE[prompt] = arr
        while len(COND_CACHE) > 8:
            COND_CACHE.popitem(last=False)

    enc = torch.from_numpy(arr)[None].to("cuda", torch.bfloat16)
    mask = torch.ones((1, enc.shape[1]), device="cuda", dtype=torch.long)
    return enc, mask


def rtx_vsr_upscale(pil_img, out_w, out_h):
    """Upscale a PIL RGB image to (out_w, out_h) with NVIDIA RTX Video Super Resolution (ULTRA),
    falling back to Real-ESRGAN x4plus or Lanczos if NVIDIA VFX is unavailable."""
    import numpy as np, torch
    from PIL import Image
    tw, th = max(16, int(out_w) // 2 * 2), max(16, int(out_h) // 2 * 2)
    arr = np.asarray(pil_img.convert("RGB")).copy()

    def _run_vsr():
        from nvvfx import VideoSuperRes
        with torch.no_grad():
            t = torch.from_numpy(arr).cuda().permute(2, 0, 1).float().div(255).contiguous()
            vsr = VideoSuperRes(quality=VideoSuperRes.QualityLevel.ULTRA)
            vsr.output_width, vsr.output_height = tw, th
            vsr.load()
            o = torch.from_dlpack(vsr.run(t).image).clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
            del vsr, t
        torch.cuda.empty_cache()
        out = Image.fromarray(o)
        return out if (tw == out_w and th == out_h) else out.resize((out_w, out_h), Image.LANCZOS)

    try:
        return _run_vsr()
    except Exception as first_err:
        # If 4K VSR needed a bit more temporary VRAM, briefly step 14 pinned blocks to CPU and retry once
        torch.cuda.empty_cache()
        if "tr" in M and N_CUDA_BLOCKS > 28:
            try:
                moved = []
                for idx in range(N_CUDA_BLOCKS - 14, N_CUDA_BLOCKS):
                    M["tr"].transformer_blocks[idx].to("cpu")
                    moved.append(idx)
                torch.cuda.empty_cache()
                try:
                    return _run_vsr()
                finally:
                    for idx in moved:
                        M["tr"].transformer_blocks[idx].to("cuda")
                    torch.cuda.empty_cache()
            except Exception as e2:
                print("RTX VSR retry failed, falling back:", e2, flush=True)
        else:
            print("RTX VSR unavailable, falling back:", first_err, flush=True)

        if os.path.exists(UPSCALER_FALLBACK):
            import spandrel
            src = pil_img.convert("RGB")
            W, H = src.size
            model = spandrel.ModelLoader().load_from_file(UPSCALER_FALLBACK).cuda().eval().half()
            x = torch.from_numpy(arr).permute(2, 0, 1)[None].cuda().half() / 255
            out_t = torch.zeros(1, 3, H * 4, W * 4, dtype=torch.uint8)
            T, P = 384, 16
            with torch.no_grad():
                for y in range(0, H, T):
                    for x0 in range(0, W, T):
                        ya, xa, yb, xb = max(y - P, 0), max(x0 - P, 0), min(y + T + P, H), min(x0 + T + P, W)
                        o = model(x[..., ya:yb, xa:xb]).clamp(0, 1)
                        th2, tw2 = min(T, H - y) * 4, min(T, W - x0) * 4
                        oy, ox = (y - ya) * 4, (x0 - xa) * 4
                        out_t[..., y * 4:y * 4 + th2, x0 * 4:x0 * 4 + tw2] = (o[..., oy:oy + th2, ox:ox + tw2] * 255).round().byte().cpu()
            del model, x
            torch.cuda.empty_cache()
            return Image.fromarray(out_t[0].permute(1, 2, 0).numpy()).resize((out_w, out_h), Image.LANCZOS)
        return pil_img.resize((out_w, out_h), Image.LANCZOS)


def size(w, h):
    w, h = int(w) // 16 * 16, int(h) // 16 * 16
    if not (MIN_SIDE <= w <= MAX_SIDE and MIN_SIDE <= h <= MAX_SIDE) or w * h > MAX_PIXELS * 1.01:
        raise ValueError(f"Size must be {MIN_SIDE}-{MAX_SIDE} pixels a side and at most 4 megapixels")
    return w, h


def draw_native(prompt, w, h, seed):
    import numpy as np, torch
    from PIL import Image
    from diffusers import FlowMatchEulerDiscreteScheduler, QwenImagePipeline

    state["msg"] = "Reading your prompt..."
    enc, enc_mask = encode_prompt(prompt)

    sch = FlowMatchEulerDiscreteScheduler(
        base_image_seq_len=256, base_shift=math.log(3),
        max_image_seq_len=8192, max_shift=math.log(3),
        num_train_timesteps=1000, shift=1.0, shift_terminal=None,
        time_shift_type="exponential", use_dynamic_shifting=True,
    )
    h_lat, w_lat = h // 8, w // 8
    sigmas = np.linspace(1.0, 1.0 / 4, 4)
    sch.set_timesteps(sigmas=sigmas, device="cuda", mu=math.log(3))
    g = torch.Generator("cuda").manual_seed(seed)
    lat = torch.randn((1, 1, 16, h_lat, w_lat), generator=g, device="cuda", dtype=torch.bfloat16)
    packed = QwenImagePipeline._pack_latents(lat, 1, 16, h_lat, w_lat)
    img_shapes = [[(1, h_lat // 2, w_lat // 2)]]

    tr, tae = M["tr"], M["tae"]
    with torch.no_grad():
        for step_i, t in enumerate(sch.timesteps, 1):
            state["msg"] = f"Drawing {w}×{h}: step {step_i} of 4..."
            t_norm = t.expand(1).to(torch.bfloat16) / 1000.0
            noise_pred = tr(
                hidden_states=packed,
                timestep=t_norm,
                encoder_hidden_states=enc,
                encoder_hidden_states_mask=enc_mask,
                img_shapes=img_shapes,
                return_dict=False,
            )[0]
            packed = sch.step(noise_pred.float(), t, packed.float(), return_dict=False)[0].to(torch.bfloat16)

        state["msg"] = "Decoding with tiny decoder..."
        lat_out = QwenImagePipeline._unpack_latents(packed, h, w, 8)
        z = lat_out.permute(0, 2, 1, 3, 4).to(torch.float16)
        rgb = tae.decode_video(z, parallel=False, show_progress_bar=False)[0, 0]
        img = Image.fromarray((rgb.float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())

    del enc, enc_mask, lat, packed, lat_out, z, rgb
    torch.cuda.empty_cache()
    return img


def draw(req):
    prompt = str(req.get("prompt", "")).strip()[:2000]
    if not prompt:
        raise ValueError("Describe the picture first")
    w, h = size(req.get("width", 1024), req.get("height", 1024))
    seed = int(req["seed"]) if str(req.get("seed", "")).strip().lstrip("-").isdigit() else random.randrange(2**31)

    t0 = time.time()
    if w * h > NATIVE_MAX_PIXELS:
        scale = (1024 * 1024 / (w * h)) ** 0.5
        nw = max(256, round(w * scale / 16) * 16)
        nh = max(256, round(h * scale / 16) * 16)
        img = draw_native(prompt, nw, nh, seed)
        state["msg"] = f"Upscaling to {w}×{h} with RTX Video Super Resolution..."
        img = rtx_vsr_upscale(img, w, h)
    else:
        img = draw_native(prompt, w, h, seed)

    OUT.mkdir(parents=True, exist_ok=True)
    name = f"opal_power_{time.strftime('%Y%m%d_%H%M%S')}_{seed}.png"
    img.save(OUT / name)
    state["msg"] = "Ready"
    return {"file": name, "width": img.width, "height": img.height, "seed": seed,
            "seconds": round(time.time() - t0, 1), "model": "power"}


def upscale(req):
    """2x or 4K (3840 on the long side) using NVIDIA RTX Video Super Resolution (ULTRA)."""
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
    s = target / long_side
    out_w, out_h = round(W * s) // 2 * 2, round(H * s) // 2 * 2
    state["msg"] = f"Upscaling to {out_w}×{out_h} with RTX Video Super Resolution..."
    big = rtx_vsr_upscale(src, out_w, out_h)
    new = name[:-4].split("_x")[0] + ("_x4k" if mode == "4k" else "_x2") + ".png"
    big.save(OUT / new)
    if req.get("replace"):
        (OUT / name).unlink()
    state["msg"] = "Ready"
    return {"file": new, "width": big.width, "height": big.height,
            "seconds": round(time.time() - t0, 1), "model": "power"}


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
    print(f"Opal Image Power engine on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
