"""Opal Worlds engine: unlimited-duration interactive 6-DOF open-world streaming powered by
LingBot-World 2.0 (robbyant/lingbot-world-v2-1.3b-causal-fast, Wan 2.1 I2V 1.3B causal-fast
with Plucker ray camera conditioning), licensed under CC BY-NC-SA 4.0 (Non-Commercial ShareAlike;
see LICENSE-LingBot-World and NOTICE).

Runs in .venv with CPU umT5-XXL (0 GB VRAM), BF16 WanModelFast + FP8 KV cache + infinite
dynamic temporal RoPE on CUDA, streaming TAEHV decoder, optional live NVIDIA RTX Frame Generation
(2x / 4x), 6-DOF SE(3) WASD/arrow camera steering, live world-directing prompt updates, optional
start-image entry, PNG snapshots, and unlimited H.264 MP4 recording to Videos\\Opal Worlds."""
import base64
import collections
import io
import json
import math
import os
import queue
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from opal.progress import PAUSE, training

sys.path.insert(0, os.path.abspath("tools/lingbot-world-v2"))
sys.path.insert(0, os.path.abspath("tools/taehv"))

PORT = 8104
MODEL_DIR = Path("models/lingbot-world-v2-1.3b-causal-fast")
TEXT8 = Path("models/wan2.2-text-reader-8bit")
VAE_PATH = Path("models/flashvsr-v1.1/Wan2.1_VAE.pth")
TAEHV_PATH = Path("models/qwen-image-2512/taew2_1.safetensors")

WORLDS_DIR = Path(os.environ.get("USERPROFILE", ".")) / "Videos" / "Opal Worlds"
PICS_DIR = Path(os.environ.get("USERPROFILE", ".")) / "Pictures" / "Opal"

RESOLUTIONS = {
    "fast": (384, 640),
    "sharp": (480, 832),
}
CHUNK_SIZE = 3
LOCAL_ATTN_SIZE = 9
SINK_SIZE = 3
TIMESTEPS_INDEX = [0, 179, 358, 679]
BASE_INTRINSICS = (415.5298, 415.6922, 415.77786, 239.77779)

# Per-latent-frame relative SE(3) delta in OpenCV camera coords (+X right, +Y down, +Z forward):
# (dx, dy, dz, pitch_deg, yaw_deg)
ACTION_MOTION = {
    "idle": (0.0, 0.0, 0.0, 0.0, 0.0),
    "forward": (0.0, 0.0, 0.72, 0.0, 0.0),
    "sprint": (0.0, 0.0, 1.00, 0.0, 0.0),
    "backward": (0.0, 0.0, -0.72, 0.0, 0.0),
    "left": (-0.72, 0.0, 0.0, 0.0, 0.0),
    "right": (0.72, 0.0, 0.0, 0.0, 0.0),
    "turn_left": (0.0, 0.0, 0.12, 0.0, -6.5),
    "turn_right": (0.0, 0.0, 0.12, 0.0, 6.5),
    "look_up": (0.0, 0.0, 0.0, 5.5, 0.0),
    "look_down": (0.0, 0.0, 0.0, -5.5, 0.0),
}

state = {"status": "starting", "msg": "Starting Opal Worlds..."}
M = {}
PROMPT_CACHE = collections.OrderedDict()
CACHE_LOCK = threading.Lock()


def keep_pause():
    while True:
        open(PAUSE, "a").close()
        os.utime(PAUSE)
        time.sleep(20)


def _load_dit_bf16(torch, i2v_1_3B):
    from safetensors import safe_open
    from wan.modules.model import rope_params
    from wan.modules.model_fast import WanModelFast

    idx_path = MODEL_DIR / "model.safetensors.index.json"
    weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    shard_names = sorted(set(weight_map.values()))

    with torch.device("meta"):
        dit = WanModelFast(
            model_type="i2v",
            patch_size=i2v_1_3B.patch_size,
            text_len=i2v_1_3B.text_len,
            in_dim=i2v_1_3B.in_dim,
            dim=i2v_1_3B.dim,
            ffn_dim=i2v_1_3B.ffn_dim,
            freq_dim=i2v_1_3B.freq_dim,
            text_dim=i2v_1_3B.text_dim,
            out_dim=i2v_1_3B.out_dim,
            num_heads=i2v_1_3B.num_heads,
            num_layers=i2v_1_3B.num_layers,
            local_attn_size=LOCAL_ATTN_SIZE,
            sink_size=SINK_SIZE,
            qk_norm=i2v_1_3B.qk_norm,
            cross_attn_norm=i2v_1_3B.cross_attn_norm,
            eps=i2v_1_3B.eps,
        )

    for shard in shard_names:
        shard_sd = {}
        with safe_open(str(MODEL_DIR / shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                shard_sd[k] = f.get_tensor(k).to(device="cuda", dtype=torch.bfloat16)
        dit.load_state_dict(shard_sd, strict=False, assign=True)
        del shard_sd

    head_dim = i2v_1_3B.dim // i2v_1_3B.num_heads
    dit.freqs = torch.cat(
        [
            rope_params(1024, head_dim - 4 * (head_dim // 6)),
            rope_params(1024, 2 * (head_dim // 6)),
            rope_params(1024, 2 * (head_dim // 6)),
        ],
        dim=1,
    ).to("cuda")
    dit = dit.eval().requires_grad_(False)
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, quantize_
    quantize_(dit.blocks, Float8DynamicActivationFloat8WeightConfig())
    return dit


def load():
    try:
        os.makedirs("checkpoints", exist_ok=True)
        threading.Thread(target=keep_pause, daemon=True).start()
        while training():
            state["msg"] = "Pausing training to free the graphics card..."
            time.sleep(2)

        for p in (
            MODEL_DIR / "model.safetensors.index.json",
            MODEL_DIR / "google" / "umt5-xxl",
            TEXT8 / "model.safetensors",
            VAE_PATH,
            TAEHV_PATH,
        ):
            if not p.exists():
                raise FileNotFoundError(f"Missing required Opal Worlds file: {p}")

        state["msg"] = "Loading Opal Worlds (LingBot-World 2.0 1.3B)..."
        import torch
        from taehv import TAEHV
        from transformers import UMT5EncoderModel
        from wan.configs.wan_i2v_1_3B import i2v_1_3B
        from wan.modules.tokenizers import HuggingfaceTokenizer
        from wan.modules.vae2_1 import Wan2_1_VAE
        from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        dit = _load_dit_bf16(torch, i2v_1_3B)
        taehv = TAEHV(checkpoint_path=str(TAEHV_PATH)).to("cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
        vae = Wan2_1_VAE(z_dim=16, vae_pth=str(VAE_PATH), dtype=torch.bfloat16, device="cpu")

        tok = HuggingfaceTokenizer(
            name=str(MODEL_DIR / "google" / "umt5-xxl"),
            seq_len=i2v_1_3B.text_len,
            clean="whitespace",
            local_files_only=True,
        )
        te = UMT5EncoderModel.from_pretrained(
            str(TEXT8), torch_dtype=torch.bfloat16, device_map="cpu", attn_implementation="eager"
        ).eval()

        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
        scheduler.set_timesteps(1000, shift=i2v_1_3B.sample_shift)

        M.update(
            dit=dit,
            cfg=i2v_1_3B,
            taehv=taehv,
            vae=vae,
            tok=tok,
            te=te,
            scheduler=scheduler,
            engine=WorldEngine(),
        )
        torch.cuda.empty_cache()
        state.update(status="ok", msg="Ready")
    except Exception as e:
        state.update(status="error", msg=f"Opal Worlds couldn't load: {e}")
        raise


def encode_prompt_cpu(prompt: str):
    """Encode prompt strictly on CPU (0 GB VRAM) with thread-safe LRU cache.
    Returns [n_valid, 4096] bfloat16 CPU tensor matching WanModelFast.forward input."""
    import torch

    key = prompt.strip()
    with CACHE_LOCK:
        if key in PROMPT_CACHE:
            PROMPT_CACHE.move_to_end(key)
            return PROMPT_CACHE[key]

    with torch.inference_mode():
        ids, mask = M["tok"]([key], return_mask=True, add_special_tokens=True)
        emb_full = M["te"](ids, mask).last_hidden_state[0]
        n = max(1, int(mask.sum()))
        emb = emb_full[:n].to("cpu", dtype=torch.bfloat16).contiguous()

    with CACHE_LOCK:
        PROMPT_CACHE[key] = emb
        while len(PROMPT_CACHE) > 64:
            PROMPT_CACHE.popitem(last=False)
    return emb


def _fit_cover_rgb(pil_img, width: int, height: int):
    from PIL import Image

    img = pil_img.convert("RGB")
    sw, sh = img.size
    scale = max(width / sw, height / sh)
    nw, nh = max(width, round(sw * scale)), max(height, round(sh * scale))
    if (nw, nh) != (sw, sh):
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - width) // 2
    top = (nh - height) // 2
    return img.crop((left, top, left + width, top + height))


def _decode_b64_image(data_str: str, width: int, height: int):
    from PIL import Image

    raw = data_str.split(",", 1)[1] if "," in data_str else data_str
    img = Image.open(io.BytesIO(base64.b64decode(raw)))
    return _fit_cover_rgb(img, width, height)


def _encode_i2v_conditions(pil_img, height: int, width: int):
    """Temporarily run Wan2_1_VAE on CUDA for <0.1s to encode [img, zeros], then offload back to CPU."""
    import numpy as np
    import torch

    vae = M["vae"]
    lh, lw = height // 8, width // 8
    arr = np.asarray(pil_img, dtype=np.float32) / 127.5 - 1.0
    img_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(1)  # [3, 1, H, W]
    n_zero_frames = (CHUNK_SIZE * 2 - 1) * 4  # 20 frames -> total 21 frames -> 6 latent frames
    vid_in = torch.cat([img_t, torch.zeros((3, n_zero_frames, height, width), dtype=torch.float32)], dim=1)

    with torch.inference_mode():
        vae.model.to("cuda")
        vae.mean = vae.mean.to("cuda")
        vae.std = vae.std.to("cuda")
        vae.scale = [vae.mean, 1.0 / vae.std]
        try:
            lat = vae.encode([vid_in.to("cuda", dtype=torch.bfloat16)])[0].to("cuda", dtype=torch.bfloat16)
        finally:
            vae.model.to("cpu")
            vae.mean = vae.mean.to("cpu")
            vae.std = vae.std.to("cpu")
            vae.scale = [vae.mean, 1.0 / vae.std]
            torch.cuda.empty_cache()

    msk0 = torch.zeros((4, CHUNK_SIZE, lh, lw), device="cuda", dtype=torch.bfloat16)
    msk0[:, 0] = 1.0
    msk_zero = torch.zeros_like(msk0)

    y_first = torch.cat([msk0, lat[:, :CHUNK_SIZE]], dim=0).contiguous()
    y_zero_steady = lat[:, -1:].expand(16, CHUNK_SIZE, lh, lw).contiguous()
    y_next = torch.cat([msk_zero, y_zero_steady], dim=0).contiguous()
    return y_first, y_next


def _action_pose_matrix(action: str, torch):
    dx, dy, dz, pitch_deg, yaw_deg = ACTION_MOTION.get(action, ACTION_MOTION["idle"])
    T = torch.eye(4, dtype=torch.float32, device="cuda")
    if yaw_deg != 0.0:
        th = math.radians(yaw_deg)
        c, s = math.cos(th), math.sin(th)
        R_y = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=torch.float32, device="cuda")
    else:
        R_y = torch.eye(3, dtype=torch.float32, device="cuda")
    if pitch_deg != 0.0:
        ph = math.radians(pitch_deg)
        c, s = math.cos(ph), math.sin(ph)
        R_x = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=torch.float32, device="cuda")
    else:
        R_x = torch.eye(3, dtype=torch.float32, device="cuda")
    T[:3, :3] = R_y @ R_x
    T[0, 3] = dx
    T[1, 3] = dy
    T[2, 3] = dz
    return T


def _build_chunk_plucker(action: str, Ks_gpu, height: int, width: int, is_first_chunk: bool, torch):
    from einops import rearrange
    from wan.utils.cam_utils import get_plucker_embeddings

    lat_h, lat_w = height // 8, width // 8
    T_act = _action_pose_matrix(action, torch)
    if is_first_chunk:
        poses = torch.stack([torch.eye(4, dtype=torch.float32, device="cuda"), T_act, T_act], dim=0)
    else:
        poses = T_act.unsqueeze(0).expand(CHUNK_SIZE, 4, 4).contiguous()

    pl = get_plucker_embeddings(poses, Ks_gpu, height, width)  # [CHUNK_SIZE, H, W, 6]
    pl = rearrange(
        pl,
        "f (h c1) (w c2) c -> 1 (c c1 c2) f h w",
        c1=height // lat_h,
        c2=width // lat_w,
    )
    return pl.to(torch.bfloat16).contiguous()


def _decode_taehv_chunk(taehv, x0_cfhw, mem_state, trim_first: bool, torch):
    """Stream-decode [16, chunk_size, lat_h, lat_w] latent using persistent MemBlock state."""
    from taehv import MemBlock, SuperMemBlock, TGrow

    x = x0_cfhw.transpose(0, 1).unsqueeze(0).to(torch.bfloat16)  # [1, T, 16, lh, lw]
    N, T, C, H, W = x.shape
    cur = x.reshape(N * T, C, H, W)
    for idx, layer in enumerate(taehv.decoder):
        if isinstance(layer, (MemBlock, SuperMemBlock)):
            _, lc, lh, lw = cur.shape
            seq = cur.view(N, T, lc, lh, lw)
            prev = mem_state[idx]
            if prev is None:
                prev = seq[:, :1] * 0.0
            past = torch.cat([prev, seq[:, :-1]], dim=1).reshape(N * T, lc, lh, lw)
            mem_state[idx] = seq[:, -1:].detach()
            cur = layer(cur, past)
        elif isinstance(layer, TGrow):
            cur = layer(cur)
            T *= layer.stride
        else:
            cur = layer(cur)

    frames = taehv.postprocess_output_frames(cur.view(N, T, *cur.shape[1:]))
    if trim_first and taehv.frames_to_trim > 0:
        frames = frames[:, taehv.frames_to_trim:]
    u8 = frames[0].clamp(0.0, 1.0).mul(255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return [u8[i] for i in range(u8.shape[0])]


class FrameGen:
    """GPU frame interpolator wrapping NVIDIA VideoFrameGeneration with optical-blend fallback."""

    def __init__(self, height: int, width: int):
        import torch

        self.h = height
        self.w = width
        self.use_scale = height < 480
        self.fg_h = 576 if self.use_scale else height
        self.fg_w = 960 if self.use_scale else width
        self.fg = None
        self.backend = "Optical Blend"
        try:
            from nvvfx import VideoFrameGeneration as G
            fg = G(mode=G.Mode.MEDIUM)
            fg.input_width, fg.input_height = self.fg_w, self.fg_h
            fg.load()
            self.fg = fg
            self.backend = "NVIDIA RTX Frame Gen"
        except Exception as e:
            print(f"[Opal Worlds] NVIDIA Frame Gen unavailable, using optical blend: {e}", flush=True)
        self._torch = torch

    def _to_gpu(self, rgb_u8):
        import torch.nn.functional as F

        t = self._torch.from_numpy(rgb_u8).cuda().permute(2, 0, 1).float().div_(255.0)
        if self.use_scale:
            t = F.interpolate(t[None], size=(self.fg_h, self.fg_w), mode="bilinear", align_corners=False)[0]
        return t.contiguous()

    def _to_u8(self, t):
        import torch.nn.functional as F

        if self.use_scale:
            t = F.interpolate(t[None], size=(self.h, self.w), mode="bilinear", align_corners=False)[0]
        return t.clamp(0.0, 1.0).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()

    def expand(self, prev_u8, frames_u8, fg_mode: str):
        if fg_mode == "off":
            return frames_u8
        fracs = (0.5,) if fg_mode == "2x" else (0.25, 0.5, 0.75)
        out = []
        a_gpu = self._to_gpu(prev_u8) if prev_u8 is not None else None
        for b_np in frames_u8:
            b_gpu = self._to_gpu(b_np)
            if a_gpu is not None:
                for frac in fracs:
                    if self.fg is not None:
                        mid = self._torch.from_dlpack(self.fg.run_at_timestep(a_gpu, b_gpu, frac).image)
                    else:
                        mid = a_gpu * (1.0 - frac) + b_gpu * frac
                    out.append(self._to_u8(mid))
            out.append(b_np)
            a_gpu = b_gpu
        return out

    def close(self):
        self.fg = None


class WorldEngine:
    """Thread-safe controller for unlimited 6-DOF LingBot-World 2.0 streaming."""

    def __init__(self):
        self.lock = threading.Lock()
        self.stream_cond = threading.Condition()
        self.rec_lock = threading.Lock()

        self.running = False
        self.paused = False
        self.session_id = 0
        self.stop_event = threading.Event()
        self.gpu_thread = None
        self.pacer_thread = None
        self.cpu_thread = None

        self.resolution = "fast"
        self.height, self.width = RESOLUTIONS["fast"]
        self.fg_mode = "off"
        self.fg_backend = "None"
        self.seed = 42

        self.base_prompt = ""
        self.active_action = "idle"
        self.live_prompt = ""

        self.latent_steps = 0
        self.frames_total = 0
        self.native_fps = 0.0
        self.display_fps = 0.0
        self.started_at = 0.0
        self.vram_gb = 0.0

        self.latest_rgb = None
        self.latest_jpeg = None
        self.frame_seq = 0
        self.batch_queue = None

        self.cpu_wakeup = None
        self.pending_cpu_prompt = None
        self.pending_cpu_emb = None

        self.recording = False
        self.recorder = None
        self.rec_filename = None
        self.last_recording = None

    def _jpeg_bytes(self, rgb_u8):
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb_u8).save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    def _publish_frame(self, rgb_u8, jpeg_data):
        with self.rec_lock:
            if self.recording and self.recorder is not None:
                try:
                    self.recorder.send(rgb_u8.tobytes())
                except Exception as e:
                    print(f"[Opal Worlds] Recorder write error: {e}", flush=True)
        with self.stream_cond:
            self.latest_rgb = rgb_u8
            self.latest_jpeg = jpeg_data
            self.frames_total += 1
            self.frame_seq += 1
            self.stream_cond.notify_all()

    def _cpu_worker(self, sid: int):
        while not self.stop_event.is_set() and sid == self.session_id:
            task = None
            with self.lock:
                if self.pending_cpu_prompt is not None:
                    task = self.pending_cpu_prompt
                    self.pending_cpu_prompt = None
            if task is not None:
                req_sid, prompt_str = task
                if req_sid != self.session_id or self.stop_event.is_set():
                    break
                try:
                    emb = encode_prompt_cpu(prompt_str)
                    with self.lock:
                        if req_sid == self.session_id and prompt_str == self.base_prompt:
                            self.pending_cpu_emb = (prompt_str, emb)
                except Exception as e:
                    print(f"[Opal Worlds] CPU prompt worker error: {e}", flush=True)
                continue
            if self.cpu_wakeup is not None:
                self.cpu_wakeup.wait(timeout=0.3)
                self.cpu_wakeup.clear()

    def _pacer_worker(self, sid: int):
        while not self.stop_event.is_set() and sid == self.session_id:
            try:
                item = self.batch_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is None:
                break
            frames_u8, step_dt = item
            n = len(frames_u8)
            if n == 0:
                continue
            interval = max(0.008, min(0.25, (step_dt * 0.94) / n))
            t_start = time.perf_counter()
            for i, rgb in enumerate(frames_u8):
                if self.stop_event.is_set() or sid != self.session_id:
                    return
                jpeg = self._jpeg_bytes(rgb)
                self._publish_frame(rgb, jpeg)
                if i + 1 < n and self.batch_queue.empty():
                    target_t = t_start + (i + 1) * interval
                    rem = target_t - time.perf_counter()
                    if rem > 0.002:
                        time.sleep(rem)

    def _gpu_worker(self, sid: int, height: int, width: int, seed: int, init_prompt: str, init_emb_cpu, start_pil):
        import torch
        from wan.utils.cam_utils import get_Ks_transformed

        dit = M["dit"]
        cfg = M["cfg"]
        taehv = M["taehv"]
        scheduler = M["scheduler"]

        lh, lw = height // 8, width // 8
        frame_seqlen = int(lh * lw // 4)
        max_seq_len = CHUNK_SIZE * frame_seqlen
        kv_size = frame_seqlen * LOCAL_ATTN_SIZE
        head_dim = cfg.dim // cfg.num_heads

        self_kv_cache = None
        cross_kv_cache = None
        frame_gen = None

        try:
            if start_pil is not None:
                y_first, y_next = _encode_i2v_conditions(start_pil, height, width)
            else:
                y_first = torch.zeros((20, CHUNK_SIZE, lh, lw), device="cuda", dtype=torch.bfloat16)
                y_next = y_first

            Ks_base = torch.tensor([BASE_INTRINSICS], dtype=torch.float32)
            Ks_scaled = get_Ks_transformed(
                Ks_base, height_org=480, width_org=832,
                height_resize=height, width_resize=width,
                height_final=height, width_final=width,
            ).repeat(CHUNK_SIZE, 1).to("cuda")

            self_kv_cache = [
                {
                    "k": torch.zeros((1, kv_size, cfg.num_heads, head_dim), dtype=torch.float8_e4m3fn, device="cuda"),
                    "v": torch.zeros((1, kv_size, cfg.num_heads, head_dim), dtype=torch.float8_e4m3fn, device="cuda"),
                    "global_end_index": torch.tensor([0], dtype=torch.long, device="cuda"),
                    "local_end_index": torch.tensor([0], dtype=torch.long, device="cuda"),
                }
                for _ in range(cfg.num_layers)
            ]
            cross_kv_cache = [
                {
                    "k": torch.zeros((1, cfg.text_len, cfg.num_heads, head_dim), dtype=torch.bfloat16, device="cuda"),
                    "v": torch.zeros((1, cfg.text_len, cfg.num_heads, head_dim), dtype=torch.bfloat16, device="cuda"),
                    "is_init": torch.tensor(0, dtype=torch.int32, device="cuda"),
                }
                for _ in range(cfg.num_layers)
            ]

            sched_sigmas = scheduler.sigmas.double().cuda()
            sched_ts = scheduler.timesteps.double().cuda()
            timesteps = scheduler.timesteps[TIMESTEPS_INDEX].to("cuda")
            t_zero = torch.zeros((1,), dtype=timesteps.dtype, device="cuda")

            def flow_to_x0(flow_pred, xt, ts_scalar):
                idx = torch.argmin((sched_ts - ts_scalar.double()).abs())
                sig = sched_sigmas[idx]
                return (xt.double() - sig * flow_pred.double()).to(xt.dtype)

            tae_mem = [None] * len(taehv.decoder)

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cur_ctx = init_emb_cpu.to("cuda", dtype=torch.bfloat16)
                cur_live_prompt = init_prompt
                cross_init = False
                gen = torch.Generator("cuda").manual_seed(int(seed))
                prev_rgb = None
                chunk_id = 0
                ema_dt = None

                while not self.stop_event.is_set() and sid == self.session_id:
                    if self.paused:
                        time.sleep(0.05)
                        continue

                    new_emb = None
                    with self.lock:
                        if self.pending_cpu_emb is not None:
                            new_emb = self.pending_cpu_emb
                            self.pending_cpu_emb = None
                        cur_fg = self.fg_mode
                        cur_action = self.active_action
                    if new_emb is not None:
                        cur_live_prompt, emb_cpu = new_emb
                        cur_ctx = emb_cpu.to("cuda", dtype=torch.bfloat16)
                        cross_init = False

                    if cur_fg != "off" and frame_gen is None:
                        frame_gen = FrameGen(height, width)
                        with self.lock:
                            self.fg_backend = frame_gen.backend
                    elif cur_fg == "off" and frame_gen is not None:
                        frame_gen.close()
                        frame_gen = None
                        torch.cuda.empty_cache()
                        with self.lock:
                            self.fg_backend = "None"

                    t0 = time.perf_counter()
                    plucker = _build_chunk_plucker(cur_action, Ks_scaled, height, width, chunk_id == 0, torch)
                    cond_y = y_first if chunk_id == 0 else y_next
                    kwargs = {
                        "context": [cur_ctx],
                        "seq_len": max_seq_len,
                        "y": [cond_y],
                        "dit_cond_dict": {"c2ws_plucker_emb": (plucker,)},
                        "kv_cache": self_kv_cache,
                        "crossattn_cache": cross_kv_cache,
                        "current_start": chunk_id * CHUNK_SIZE * frame_seqlen,
                        "max_attention_size": kv_size,
                        "frame_seqlen": frame_seqlen,
                    }

                    latent = torch.randn((16, CHUNK_SIZE, lh, lw), generator=gen, device="cuda", dtype=torch.float32)
                    x0 = None
                    for ti in range(len(timesteps)):
                        ts = timesteps[ti]
                        pred = dit(
                            x=[latent], t=ts.unsqueeze(0),
                            cross_attn_first_call=not cross_init,
                            **kwargs,
                        )[0]
                        cross_init = True
                        x0 = flow_to_x0(pred, latent, ts)
                        if ti + 1 < len(timesteps):
                            eps = torch.randn((16, CHUNK_SIZE, lh, lw), generator=gen, device="cuda", dtype=torch.float32)
                            latent = scheduler.add_noise(x0, eps, timesteps[ti + 1])

                    # Commit clean x0 at t=0 into KV cache
                    dit(x=[x0], t=t_zero, cross_attn_first_call=False, **kwargs)

                    native_list = _decode_taehv_chunk(taehv, x0, tae_mem, trim_first=(chunk_id == 0), torch=torch)
                    if cur_fg != "off" and frame_gen is not None:
                        out_frames = frame_gen.expand(prev_rgb, native_list, cur_fg)
                    else:
                        out_frames = native_list
                    prev_rgb = native_list[-1]

                    torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    ema_dt = dt if ema_dt is None else (0.7 * ema_dt + 0.3 * dt)

                    n_nat = len(native_list)
                    n_disp = len(out_frames)
                    nat_fps = n_nat / max(ema_dt, 1e-4)
                    disp_fps = n_disp / max(ema_dt, 1e-4)
                    vram = torch.cuda.memory_allocated() / 1e9

                    with self.lock:
                        self.latent_steps = (chunk_id + 1) * CHUNK_SIZE
                        self.native_fps = round(nat_fps, 1)
                        self.display_fps = round(disp_fps, 1)
                        self.live_prompt = cur_live_prompt
                        self.vram_gb = round(vram, 2)

                    while not self.stop_event.is_set() and sid == self.session_id:
                        try:
                            self.batch_queue.put((out_frames, ema_dt), timeout=0.15)
                            break
                        except queue.Full:
                            continue

                    chunk_id += 1
        except Exception as e:
            print(f"[Opal Worlds] Stream error: {e}", flush=True)
            state["msg"] = f"World stream error: {e}"
        finally:
            if frame_gen is not None:
                frame_gen.close()
            del self_kv_cache, cross_kv_cache
            torch.cuda.empty_cache()
            with self.lock:
                if sid == self.session_id:
                    self.running = False

    def start(self, req: dict):
        base_prompt = str(req.get("prompt", "")).strip()[:1600]
        raw_img = req.get("image")
        if not base_prompt and not raw_img:
            raise ValueError("Describe the open world you want to explore or upload a starting image")
        if not base_prompt:
            base_prompt = "First-person camera exploring this open world"

        res_key = str(req.get("resolution", "fast")).lower()
        if res_key not in RESOLUTIONS:
            res_key = "fast"
        fg_mode = str(req.get("fg_mode", "off")).lower()
        if fg_mode not in ("off", "2x", "4x"):
            fg_mode = "off"
        seed_raw = str(req.get("seed", "")).strip()
        seed = int(seed_raw) if seed_raw.lstrip("-").isdigit() else random.randrange(2**31)

        self.stop()

        height, width = RESOLUTIONS[res_key]
        init_emb = encode_prompt_cpu(base_prompt)
        start_pil = _decode_b64_image(raw_img, width, height) if raw_img else None

        with self.lock:
            self.session_id += 1
            sid = self.session_id
            self.stop_event.clear()
            self.running = True
            self.paused = False
            self.resolution = res_key
            self.height, self.width = height, width
            self.fg_mode = fg_mode
            self.fg_backend = "NVIDIA RTX Frame Gen" if fg_mode != "off" else "None"
            self.seed = seed
            self.base_prompt = base_prompt
            self.active_action = "idle"
            self.live_prompt = base_prompt
            self.latent_steps = 0
            self.frames_total = 0
            self.native_fps = 0.0
            self.display_fps = 0.0
            self.started_at = time.time()
            self.latest_rgb = None
            self.latest_jpeg = None
            self.frame_seq = 0
            self.pending_cpu_prompt = None
            self.pending_cpu_emb = None
            self.batch_queue = queue.Queue(maxsize=2)
            self.cpu_wakeup = threading.Event()

        self.cpu_thread = threading.Thread(target=self._cpu_worker, args=(sid,), daemon=True)
        self.pacer_thread = threading.Thread(target=self._pacer_worker, args=(sid,), daemon=True)
        self.gpu_thread = threading.Thread(
            target=self._gpu_worker, args=(sid, height, width, seed, base_prompt, init_emb, start_pil), daemon=True
        )
        self.cpu_thread.start()
        self.pacer_thread.start()
        self.gpu_thread.start()

        deadline = time.time() + 12.0
        with self.stream_cond:
            while self.frame_seq == 0 and self.running and time.time() < deadline:
                self.stream_cond.wait(timeout=0.25)

        return self.stats()

    def stop(self):
        self.set_recording(False)
        with self.lock:
            self.session_id += 1
            self.running = False
            self.paused = False
            self.stop_event.set()
            bq = self.batch_queue
        if bq is not None:
            try:
                bq.put_nowait(None)
            except queue.Full:
                pass
        for t in (self.gpu_thread, self.pacer_thread, self.cpu_thread):
            if t is not None and t.is_alive():
                t.join(timeout=8.0)
        self.gpu_thread = self.pacer_thread = self.cpu_thread = None
        with self.stream_cond:
            self.latest_rgb = None
            self.latest_jpeg = None
            self.stream_cond.notify_all()
        state["msg"] = "Ready"
        return self.stats()

    def pause(self, paused: bool):
        with self.lock:
            self.paused = bool(paused)
        return self.stats()

    def control(self, req: dict):
        if not self.running:
            raise ValueError("Start a world first")
        action = req.get("action")
        new_prompt = req.get("prompt")
        enq_prompt = None

        with self.lock:
            if new_prompt is not None:
                p_str = str(new_prompt).strip()[:1600]
                if p_str and p_str != self.base_prompt:
                    self.base_prompt = p_str
                    enq_prompt = p_str
            if action is not None:
                act = str(action).strip().lower()
                if act in ACTION_MOTION:
                    self.active_action = act
            sid = self.session_id

        if enq_prompt is not None:
            with CACHE_LOCK:
                cached = PROMPT_CACHE.get(enq_prompt)
            if cached is not None:
                with self.lock:
                    self.pending_cpu_emb = (enq_prompt, cached)
            else:
                with self.lock:
                    self.pending_cpu_prompt = (sid, enq_prompt)
                if self.cpu_wakeup is not None:
                    self.cpu_wakeup.set()
        return self.stats()

    def set_fg(self, fg_mode: str):
        m = str(fg_mode).strip().lower()
        if m not in ("off", "2x", "4x"):
            raise ValueError("Frame generation mode must be off, 2x, or 4x")
        with self.lock:
            self.fg_mode = m
            if m == "off":
                self.fg_backend = "None"
        return self.stats()

    def snapshot(self):
        from PIL import Image

        with self.stream_cond:
            rgb = None if self.latest_rgb is None else self.latest_rgb.copy()
        if rgb is None:
            raise ValueError("No world frame captured yet")
        PICS_DIR.mkdir(parents=True, exist_ok=True)
        name = f"opal_world_{time.strftime('%Y%m%d_%H%M%S')}_{self.seed}.png"
        Image.fromarray(rgb).save(PICS_DIR / name)
        return {"file": name}

    def set_recording(self, enabled: bool):
        import imageio_ffmpeg

        want = bool(enabled)
        with self.rec_lock:
            if want and not self.recording:
                if not self.running:
                    raise ValueError("Start a world before recording")
                WORLDS_DIR.mkdir(parents=True, exist_ok=True)
                name = f"opal_world_{time.strftime('%Y%m%d_%H%M%S')}_{self.seed}.mp4"
                out_path = str(WORLDS_DIR / name)
                fps_est = max(8, min(60, round(self.display_fps or 12)))
                meta = {
                    "comment": "AI-generated open world created with LingBot-World 2.0 (CC BY-NC-SA 4.0) via Opal Worlds",
                    "software": "Opal Worlds (LingBot-World 2.0 1.3B)",
                    "artist": "AI-generated (LingBot-World 2.0)",
                }
                params = ["-crf", "18", "-movflags", "+faststart"]
                for k, v in meta.items():
                    params += ["-metadata", f"{k}={v}"]
                wr = imageio_ffmpeg.write_frames(
                    out_path,
                    (self.width, self.height),
                    fps=fps_est,
                    codec="libx264",
                    quality=None,
                    macro_block_size=1,
                    output_params=params,
                )
                wr.send(None)
                if self.latest_rgb is not None:
                    wr.send(self.latest_rgb.tobytes())
                self.recorder = wr
                self.rec_filename = name
                self.recording = True
                return {"recording": True, "file": name}
            if not want and self.recording:
                wr = self.recorder
                name = self.rec_filename
                self.recorder = None
                self.recording = False
                try:
                    if wr is not None:
                        wr.close()
                except Exception:
                    pass
                self.last_recording = name
                return {"recording": False, "file": name}
            return {"recording": self.recording, "file": self.rec_filename or self.last_recording}

    def stats(self):
        with self.lock:
            elapsed = round(time.time() - self.started_at, 1) if self.running and self.started_at else 0.0
            return {
                "running": self.running,
                "paused": self.paused,
                "resolution": self.resolution,
                "width": self.width,
                "height": self.height,
                "fg_mode": self.fg_mode,
                "fg_backend": self.fg_backend,
                "native_fps": self.native_fps,
                "display_fps": self.display_fps,
                "frames_total": self.frames_total,
                "latent_steps": self.latent_steps,
                "elapsed_seconds": elapsed,
                "active_action": self.active_action,
                "base_prompt": self.base_prompt,
                "live_prompt": self.live_prompt,
                "recording": self.recording,
                "last_recording": self.last_recording,
                "vram_gb": self.vram_gb,
                "seed": self.seed,
                "unlimited": True,
            }


class Handler(BaseHTTPRequestHandler):
    def reply(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(state)
        if self.path.split("?", 1)[0] == "/stream":
            eng = M.get("engine")
            if eng is None:
                return self.send_error(503)
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    with eng.stream_cond:
                        while eng.frame_seq == last_seq:
                            eng.stream_cond.wait(timeout=0.5)
                            if not eng.running and eng.latest_jpeg is None:
                                return
                        jpeg = eng.latest_jpeg
                        last_seq = eng.frame_seq
                    if jpeg:
                        hdr = (
                            f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n"
                        ).encode("ascii")
                        self.wfile.write(hdr + jpeg + b"\r\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return
        return self.send_error(404)

    def do_POST(self):
        if self.headers.get("Host") != f"127.0.0.1:{PORT}":
            return self.send_error(403)
        if state["status"] != "ok":
            return self.reply({"error": state["msg"]}, 503)
        eng = M["engine"]
        try:
            req = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 30_000_000)) or b"{}")
            if self.path == "/start":
                return self.reply(eng.start(req))
            if self.path == "/stop":
                return self.reply(eng.stop())
            if self.path == "/pause":
                return self.reply(eng.pause(req.get("paused", True)))
            if self.path == "/control":
                return self.reply(eng.control(req))
            if self.path == "/fg":
                return self.reply(eng.set_fg(req.get("fg_mode", "off")))
            if self.path == "/record":
                return self.reply(eng.set_recording(req.get("enabled", False)))
            if self.path == "/snapshot":
                return self.reply(eng.snapshot())
            if self.path == "/stats":
                return self.reply(eng.stats())
            return self.send_error(404)
        except ValueError as e:
            return self.reply({"error": str(e)}, 400)
        except Exception as e:
            return self.reply({"error": f"Something went wrong: {e}"}, 500)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=load, daemon=True).start()
    print(f"Opal Worlds engine on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
