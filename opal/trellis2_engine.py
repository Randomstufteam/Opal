"""Shared stage-by-stage TRELLIS.2-4B (MIT License) PBR 3D generation engine for Opal 3D & Opal 3D Power.
Loads strictly ONE checkpoint at a time onto GPU and unloads it immediately after each stage so both
512 (Opal 3D) and 1024-cascade (Opal 3D Power) fit within 8 GB VRAM and 16 GB system RAM.
Uses Apache 2.0 rembg (u2net) for background removal (never non-commercial RMBG-2.0) and exports
UV-unwrapped .glb files with embedded PBR textures (base color, metallic, roughness)."""
import gc
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_CONV_BACKEND", "flex_gemm")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_DIR = os.path.abspath(os.path.join("tools", "trellis2", "repo"))
MODEL_DIR = os.path.abspath(os.path.join("models", "trellis2-4b"))
DINOV3_DIR = os.path.abspath(os.path.join("models", "dinov3-vitl16"))

if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

# Satisfy lightweight ComfyUI imports expected by tools/trellis2/repo without installing ComfyUI
sys.modules.setdefault("folder_paths", types.SimpleNamespace(models_dir=os.path.abspath("models")))
if "comfy" not in sys.modules:
    sys.modules["comfy"] = types.ModuleType("comfy")
sys.modules.setdefault(
    "comfy.utils",
    types.SimpleNamespace(ProgressBar=lambda total: types.SimpleNamespace(update=lambda n=1: None)),
)
# Stub non-free meshlib (only used in unused simplify_with_meshlib(); Opal uses MIT cumesh & o_voxel)
for _mod in ("meshlib", "meshlib.mrmeshnumpy", "meshlib.mrmeshpy"):
    sys.modules.setdefault(_mod, types.ModuleType(_mod))


def verify_models_present():
    """Raise FileNotFoundError if any required TRELLIS.2-4B or DINOv3 file is missing."""
    required = [
        Path(MODEL_DIR) / "pipeline.json",
        Path(MODEL_DIR) / "ckpts" / "ss_flow_img_dit_1_3B_64_bf16.safetensors",
        Path(MODEL_DIR) / "ckpts" / "ss_dec_conv3d_16l8_fp16.safetensors",
        Path(MODEL_DIR) / "ckpts" / "shape_slat_flow_dit_512" if False else Path(MODEL_DIR) / "ckpts" / "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
        Path(MODEL_DIR) / "ckpts" / "slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
        Path(MODEL_DIR) / "ckpts" / "shape_dec_next_dc_f16c32_fp16.safetensors",
        Path(MODEL_DIR) / "ckpts" / "tex_dec_next_dc_f16c32_fp16.safetensors",
        Path(DINOV3_DIR) / "config.json",
        Path(DINOV3_DIR) / "model.safetensors",
    ]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"Missing required TRELLIS.2 file: {p}")


def create_pipeline():
    """Initialize a lazy Trellis2ImageTo3DPipeline (weights loaded per stage on demand)."""
    import torch
    import rembg
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    verify_models_present()
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(MODEL_DIR, keep_models_loaded=False)
    pipe._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe.low_vram = True
    pipe._pretrained_args["models"]["sparse_structure_decoder"] = os.path.join(
        MODEL_DIR, "ckpts", "ss_dec_conv3d_16l8_fp16"
    )
    pipe._pretrained_args["image_cond_model"]["args"]["model_name"] = DINOV3_DIR
    rembg_session = rembg.new_session("u2net")
    return pipe, rembg_session


def prep_image(pil_img, rembg_session, remove_bg=True):
    """Isolate foreground with Apache 2.0 u2net, crop tightly square, and alpha-premultiply onto black."""
    import numpy as np
    import rembg
    from PIL import Image

    has_alpha = pil_img.mode == "RGBA" and bool(np.any(np.array(pil_img)[:, :, 3] < 255))
    max_side = max(pil_img.size)
    if max_side > 1024:
        s = 1024.0 / max_side
        pil_img = pil_img.resize((max(1, int(pil_img.width * s)), max(1, int(pil_img.height * s))), Image.Resampling.LANCZOS)

    if has_alpha:
        rgba = pil_img
    elif remove_bg:
        rgba = rembg.remove(pil_img.convert("RGB"), session=rembg_session)
    else:
        rgba = pil_img.convert("RGBA")

    arr = np.array(rgba)
    alpha = arr[:, :, 3]
    coords = np.argwhere(alpha > 204)
    if len(coords) == 0:
        coords = np.argwhere(alpha > 20)
    if len(coords) > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        fg = rgba.crop((int(x0), int(y0), int(x1) + 1, int(y1) + 1))
        side = max(16, int(max(fg.width, fg.height) * 1.08))
        canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        canvas.paste(fg, ((side - fg.width) // 2, (side - fg.height) // 2))
        rgba = canvas

    out_np = np.array(rgba).astype(np.float32) / 255.0
    rgb = out_np[:, :, :3] * out_np[:, :, 3:4]
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def generate_textured_glb(
    pipe,
    proc_img,
    glb_path,
    *,
    mode="512",
    seed=42,
    target_faces=100_000,
    texture_size=1024,
    max_num_tokens=40_960,
    status_cb=None,
    fallback_render_fn=None,
):
    """Run TRELLIS.2-4B strictly one stage at a time and export a PBR UV-textured .glb."""
    import numpy as np
    import o_voxel
    import torch
    from trellis2.modules.sparse import SparseTensor
    from trellis2.pipelines.trellis2_image_to_3d import seed_all

    def say(msg):
        if status_cb is not None:
            status_cb(msg)

    seed_all(int(seed))
    use_cascade = mode == "1024_cascade"

    # Stage 1: DINOv3 image conditioning (freed before diffusion starts)
    say("Encoding image with DINOv3...")
    pipe.load_image_cond_model()
    cond_512 = pipe.get_cond([proc_img], 512)
    cond_1024 = pipe.get_cond([proc_img], 1024) if use_cascade else None
    pipe.unload_image_cond_model()

    # Stage 2: Sparse structure flow + decoder
    say("Building 3D structure...")
    pipe.load_sparse_structure_model()
    coords = pipe.sample_sparse_structure(
        cond_512,
        32,
        1,
        {},
        fill_holes=False,
        keep_only_shell=False,
    )
    pipe.unload_sparse_structure_model()

    spans = (coords[:, 1:].max(dim=0).values - coords[:, 1:].min(dim=0).values + 1).tolist()
    if min(spans) <= 3 and fallback_render_fn is not None:
        say("Flat 2D artwork detected — rendering 3D studio view first...")
        cond_512_cpu = {k: v.cpu() for k, v in cond_512.items()}
        cond_1024_cpu = {k: v.cpu() for k, v in cond_1024.items()} if cond_1024 is not None else None
        del cond_512, cond_1024
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        retry_img = fallback_render_fn()
        if retry_img is not None:
            del cond_512_cpu, cond_1024_cpu, coords
            proc_img = retry_img
            seed_all(int(seed))
            say("Encoding 3D studio view with DINOv3...")
            pipe.load_image_cond_model()
            cond_512 = pipe.get_cond([proc_img], 512)
            cond_1024 = pipe.get_cond([proc_img], 1024) if use_cascade else None
            pipe.unload_image_cond_model()
            say("Building 3D structure...")
            pipe.load_sparse_structure_model()
            coords = pipe.sample_sparse_structure(
                cond_512,
                32,
                1,
                {},
                fill_holes=False,
                keep_only_shell=False,
            )
            pipe.unload_sparse_structure_model()
        else:
            cond_512 = cond_512_cpu
            cond_1024 = cond_1024_cpu

    # Stage 3: Shape SLat (512)
    say("Sculpting base 3D geometry...")
    pipe.load_shape_slat_flow_model_512()
    shape_slat = pipe.sample_shape_slat(cond_512, pipe.models["shape_slat_flow_model_512"], coords)
    pipe.unload_shape_slat_flow_model_512()
    del coords

    res = 512
    if use_cascade:
        # Stage 3b: Upsample 512 SLat coords -> 1024 grid strictly with decoder unloaded after
        say("Refining high-resolution 1024³ shape...")
        pipe.load_shape_slat_decoder()
        pipe.models["shape_slat_decoder"].low_vram = True
        hr_coords = pipe.models["shape_slat_decoder"].upsample(shape_slat, upsample_times=4)
        pipe.unload_shape_slat_decoder()
        del shape_slat

        hr_resolution = 1024
        while True:
            quant_coords = torch.cat(
                [hr_coords[:, :1], ((hr_coords[:, 1:] + 0.5) / 512.0 * (hr_resolution // 16)).int()],
                dim=1,
            )
            hr_q = quant_coords.unique(dim=0)
            if hr_q.shape[0] < max_num_tokens or hr_resolution <= 512:
                break
            hr_resolution -= 128
            if hr_resolution < 1024:
                hr_resolution = 1024
                break
        del hr_coords, quant_coords

        pipe.load_shape_slat_flow_model_1024()
        shape_slat = pipe.sample_shape_slat(cond_1024, pipe.models["shape_slat_flow_model_1024"], hr_q)
        pipe.unload_shape_slat_flow_model_1024()
        del hr_q
        res = hr_resolution

    # Stage 4: PBR Texture SLat
    say("Synthesizing PBR textures (color, roughness, metallic)...")
    if use_cascade:
        pipe.load_tex_slat_flow_model_1024()
        tex_slat = pipe.sample_tex_slat(cond_1024, pipe.models["tex_slat_flow_model_1024"], shape_slat)
        pipe.unload_tex_slat_flow_model_1024()
    else:
        pipe.load_tex_slat_flow_model_512()
        tex_slat = pipe.sample_tex_slat(cond_512, pipe.models["tex_slat_flow_model_512"], shape_slat)
        pipe.unload_tex_slat_flow_model_512()
    del cond_512, cond_1024

    # Stage 5: Decode O-Voxel geometry & PBR channels sequentially
    say("Decoding O-Voxel mesh and PBR surface...")
    mesh = pipe.decode_latent(shape_slat, tex_slat, res, use_tiled=True)[0]
    del shape_slat, tex_slat
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 6: Remesh, UV-unwrap, bake PBR textures, and export .glb
    say("UV unwrapping & baking PBR textures...")
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        grid_size=res,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=int(target_faces),
        texture_size=int(texture_size),
        remesh=False,
        use_tqdm=False,
    )
    del mesh
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    center = glb.bounds.mean(axis=0)
    scale = float(np.max(glb.extents)) or 1.0
    glb.vertices = (glb.vertices - center) / scale * 1.6
    glb.export(str(glb_path))
    return int(len(glb.vertices)), int(len(glb.faces))


def serve(port, title, model_key, mode, quality_map, stem_prefix):
    """Run an Opal 3D localhost HTTP server backed by TRELLIS.2-4B on the configured port."""
    import base64
    import io
    import json
    import random
    import subprocess
    import threading
    import time
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
    from opal.progress import PAUSE, training

    out_dir = Path(os.environ.get("USERPROFILE", ".")) / "Documents" / "Opal 3D"
    state = {"status": "starting", "msg": f"Starting {title}..."}
    M = {}
    gpu = threading.Lock()

    def keep_pause():
        while True:
            open(PAUSE, "a").close(); os.utime(PAUSE); time.sleep(20)

    def _concept_python():
        dev = os.path.join(".venv", "Scripts", "python.exe")
        if os.path.exists(dev):
            return dev
        rt = os.path.join(os.environ.get("LOCALAPPDATA", "."), "Opal", "rt", "Scripts", "python.exe")
        return rt if os.path.exists(rt) else sys.executable

    def _decode_image_b64(data_url):
        from PIL import Image
        _, raw = data_url.split(",", 1) if "," in data_url else ("", data_url)
        raw_bytes = base64.b64decode(raw, validate=True)
        if len(raw_bytes) > 15_000_000:
            raise ValueError("Image must be under 15 MB")
        return Image.open(io.BytesIO(raw_bytes))

    def load():
        try:
            os.makedirs("checkpoints", exist_ok=True)
            threading.Thread(target=keep_pause, daemon=True).start()
            while training():
                state["msg"] = "Pausing training to free the graphics card..."
                time.sleep(2)
            state["msg"] = f"Loading {title} (TRELLIS.2-4B)..."
            pipe, rembg_session = create_pipeline()
            M["pipe"] = pipe
            M["rembg"] = rembg_session
            state.update(status="ok", msg="Ready")
        except Exception as e:
            state.update(status="error", msg=f"{title} couldn't load: {e}")
            raise

    def make(req):
        import torch
        img_b64 = req.get("image")
        prompt = str(req.get("prompt", "")).strip()[:1000]
        if not img_b64 and not prompt:
            raise ValueError("Upload an image or describe a 3D object first")
        quality = str(req.get("quality", "standard")).lower()
        target_faces, tex_size, max_tokens = quality_map.get(quality, quality_map["standard"])
        do_remove_bg = bool(req.get("remove_bg", True))
        seed = int(req["seed"]) if str(req.get("seed", "")).strip().lstrip("-").isdigit() else random.randrange(2**31)

        t0 = time.time()
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{stem_prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{seed}"
        preview_name = f"{stem}.png"
        glb_name = f"{stem}.glb"
        preview_path = out_dir / preview_name
        glb_path = out_dir / glb_name

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        def _has_concept_models():
            return os.path.isdir("models/flux2-klein-4b") and (
                os.path.isdir("models/flux2-klein-4b/text_encoder") or os.path.isdir("models/flux2-klein-base-4b")
            )

        def _run_concept_image(prompt_text, out_path, seed_val, ref_path=None):
            py = _concept_python()
            cmd = [py, "-m", "opal.concept_image", prompt_text, str(out_path), str(seed_val)]
            if ref_path is not None:
                cmd.extend(["--ref", str(ref_path)])
            res = subprocess.run(
                cmd,
                capture_output=True, text=True, errors="replace", timeout=300,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if res.returncode != 0 or not Path(out_path).exists():
                tail = (res.stdout + "\n" + res.stderr)[-500:]
                raise RuntimeError(f"Concept image generation failed: {tail}")

        fallback_render_fn = None
        if img_b64 and prompt and _has_concept_models():
            from PIL import Image
            ref_path = out_dir / f"{stem}_ref.png"
            _decode_image_b64(img_b64).convert("RGB").save(ref_path)
            try:
                state["msg"] = "Converting reference image + prompt to 3D studio view..."
                _run_concept_image(prompt, preview_path, seed, ref_path=ref_path)
            finally:
                ref_path.unlink(missing_ok=True)
            src_img = Image.open(preview_path)
            do_remove_bg = True
        elif img_b64:
            src_img = _decode_image_b64(img_b64)
            src_img.convert("RGB").save(preview_path)
            if _has_concept_models():
                def fallback_render_fn():
                    from PIL import Image
                    temp_ref = out_dir / f"{stem}_ref.png"
                    src_img.convert("RGB").save(temp_ref)
                    try:
                        _run_concept_image("", preview_path, seed, ref_path=temp_ref)
                    finally:
                        temp_ref.unlink(missing_ok=True)
                    rendered = Image.open(preview_path)
                    return prep_image(rendered, M["rembg"], True)
        else:
            from PIL import Image
            state["msg"] = "Generating 3D concept image..."
            _run_concept_image(prompt, preview_path, seed)
            src_img = Image.open(preview_path)
            do_remove_bg = True

        state["msg"] = "Isolating 3D subject..."
        proc_img = prep_image(src_img, M["rembg"], do_remove_bg)
        verts_n, faces_n = generate_textured_glb(
            M["pipe"],
            proc_img,
            glb_path,
            mode=mode,
            seed=seed,
            target_faces=target_faces,
            texture_size=tex_size,
            max_num_tokens=max_tokens,
            status_cb=lambda m: state.__setitem__("msg", m),
            fallback_render_fn=fallback_render_fn,
        )
        state["msg"] = "Ready"
        return {
            "file": glb_name,
            "preview": preview_name,
            "vertices": verts_n,
            "faces": faces_n,
            "seconds": round(time.time() - t0, 1),
            "seed": seed,
            "model": model_key,
            "textured": True,
        }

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
            if self.headers.get("Host") != f"127.0.0.1:{port}":
                return self.send_error(403)
            if self.path != "/make":
                return self.send_error(404)
            if state["status"] != "ok":
                return self.reply({"error": state["msg"]}, 503)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if size > 25_000_000:
                    return self.reply({"error": "Request too large (max 25 MB)"}, 413)
                req = json.loads(self.rfile.read(size or 0) or b"{}")
                with gpu:
                    self.reply(make(req))
            except ValueError as e:
                state["msg"] = "Ready"
                self.reply({"error": str(e)}, 400)
            except Exception as e:
                state["msg"] = "Ready"
                self.reply({"error": f"Something went wrong: {e}"}, 500)

        def log_message(self, *a):
            pass

    threading.Thread(target=load, daemon=True).start()
    print(f"{title} engine on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
