"""Finishes a made video for the app: 16 fps -> 24 fps with FILM (tools/film, Apache 2.0), then up to 1920x1080.
Ultra-fast upscaler (user, 2026-11-18): NVIDIA RTX Video Super Resolution (pip nvidia-vfx) on NVIDIA cards, ~4 s a 10 s
clip; on other cards Real-ESRGAN general-x4v3 (BSD-3), ~12 s. Off: Real-ESRGAN x4plus, Opal Image's upscaler (BSD-3),
~4 min a 10 s clip. NVIDIA's licence: may ship inside an app that runs on NVIDIA GPUs; no published benchmarks of it,
no "endorsed by NVIDIA". Frame filling: NVIDIA's frame generation on NVIDIA cards when fast (~11 s a 10 s clip at
960x544; it smeared colour blobs at 640x352, fine at 960x544), else FILM (~45 s).
Frames go straight to the file: a minute at 1080p is ~9 GB as pictures.
  python -m tools.video_finish in_16fps.mp4 out_1080p24.mp4 [--best]"""
import sys, time, torch
import torch.nn.functional as F
import imageio_ffmpeg
from tools.rife.fill_frames import read
from tools.film.fill_frames import fill

W, H = 1920, 1080
FAST_ESRGAN, BEST_ESRGAN = "models/upscaler/realesr-general-x4v3.pth", "models/upscaler/RealESRGAN_x4plus.pth"


def nvidia():
    """RTX VSR, or None when this isn't an NVIDIA card with the effect available."""
    try:
        from nvvfx import VideoSuperRes
        vsr = VideoSuperRes(quality=VideoSuperRes.QualityLevel.ULTRA)
        vsr.output_width, vsr.output_height = W, H
        vsr.load()
        return lambda f: torch.from_dlpack(vsr.run(f).image).clone()
    except Exception as e:                                     # not NVIDIA, old driver, or package missing
        print("RTX Video Super Resolution not available, using Real-ESRGAN:", e, flush=True)


def nvidia_fill(frames, src_fps, out_fps=24):
    """Like tools.film.fill_frames.fill, with NVIDIA's frame generation; None when it isn't available."""
    from fractions import Fraction
    try:
        from nvvfx import VideoFrameGeneration as G
        h, w = frames[0].shape[:2]
        fg = G(mode=G.Mode.HIGH); fg.input_width, fg.input_height = w, h; fg.load()
    except Exception as e:
        print("NVIDIA frame generation not available, using FILM:", e, flush=True)
        return None
    t = lambda f: torch.from_numpy(f).cuda().permute(2, 0, 1).float().div(255).contiguous()
    step, out = Fraction(src_fps, out_fps), []
    for j in range(int((len(frames) - 1) / step) + 1):
        pos = j * step
        i, frac = int(pos), pos - int(pos)
        if frac == 0:
            out.append(frames[i]); continue
        o = torch.from_dlpack(fg.run_at_timestep(t(frames[i]), t(frames[i + 1]), float(frac)).image)
        out.append(o.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())
    return out


def esrgan(path):
    import spandrel
    m = spandrel.ModelLoader().load_from_file(path).cuda().eval().half()
    return lambda f: F.interpolate(m(f[None].half()).float(), size=(H, W), mode="area")[0]   # 4x, then down to 1080p


@torch.no_grad()
def finish(frames, src_fps, path, fast=True, tick=None):
    """frames: H×W×3 uint8 at src_fps -> path, 1920×1080 at 24 fps (centre-cropped to 16:9). tick(done, total) reports
    progress. Returns the number of frames written."""
    frames = (fast and nvidia_fill(frames, src_fps)) or fill(frames, src_fps); torch.cuda.empty_cache()
    h, w = frames[0].shape[:2]
    cw = min(w, round(h * W / H)) // 2 * 2
    x = (w - cw) // 2
    up = (nvidia() or esrgan(FAST_ESRGAN)) if fast else esrgan(BEST_ESRGAN)
    wr = imageio_ffmpeg.write_frames(path, (W, H), fps=24, codec="libx264", quality=None, macro_block_size=1,
                                     output_params=["-crf", "18", "-movflags", "+faststart"])
    wr.send(None)
    for i, f in enumerate(frames):
        t = torch.from_numpy(f[:, x:x + cw]).cuda().permute(2, 0, 1).float().div(255).contiguous()
        wr.send(up(t).clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy().tobytes())
        if tick and i % 24 == 0:
            tick(i, len(frames))
    wr.close()
    del up; torch.cuda.empty_cache()
    return len(frames)


@torch.no_grad()
def finish_power(frames, src_fps, path, tick=None, metadata=None, audio_path=None):
    """Opal Video Power finisher: RTX Video Super Resolution (ULTRA) up to 1920x1080 FIRST,
    then NVIDIA Frame Generation (Mode.MEDIUM) from src_fps (12 fps) to 24 fps, streaming to H.264 MP4
    (muxing synchronized AAC audio when audio_path is provided).
    Running VSR before Frame Gen halves VSR work and avoids low-res 360p optical-flow color smearing."""
    from fractions import Fraction
    h, w = frames[0].shape[:2]
    cw = min(w, round(h * W / H)) // 2 * 2
    x = (w - cw) // 2
    cropped = [f[:, x:x + cw] for f in frames]

    # Step 1: Upscale native frames to 1080p with RTX VSR ULTRA (fallback: Real-ESRGAN fast)
    up_fn = nvidia() or esrgan(FAST_ESRGAN)
    up_frames = []
    n_src = len(cropped)
    for i, f in enumerate(cropped):
        t = torch.from_numpy(f).cuda().permute(2, 0, 1).float().div(255).contiguous()
        o = up_fn(t).clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy()
        up_frames.append(o)
        if tick and (i % 8 == 0 or i == n_src - 1):
            tick("upscale", i + 1, n_src)
    del up_fn
    torch.cuda.empty_cache()

    # Step 2: Frame-generate 12 fps -> 24 fps at 1080p with NVIDIA Frame Gen (fallback: FILM)
    out_params = ["-crf", "18", "-movflags", "+faststart"]
    if audio_path:
        out_params += ["-b:a", "192k", "-shortest"]
    if metadata:
        for k, v in metadata.items():
            out_params += ["-metadata", f"{k}={v}"]
    wr = imageio_ffmpeg.write_frames(
        path, (W, H), fps=24, codec="libx264", quality=None, macro_block_size=1,
        output_params=out_params,
        audio_path=audio_path,
        audio_codec="aac" if audio_path else None,
    )
    wr.send(None)
    n_written = 0
    fg = None
    try:
        from nvvfx import VideoFrameGeneration as G
        fg = G(mode=G.Mode.MEDIUM)
        fg.input_width, fg.input_height = W, H
        fg.load()
    except Exception as e:
        print("NVIDIA frame generation not available, falling back to FILM:", e, flush=True)
        fg = None

    if fg is not None:
        step = Fraction(src_fps, 24)
        total_out = int((len(up_frames) - 1) / step) + 1
        cache_idx, cache_t = -1, None
        def to_gpu(idx):
            nonlocal cache_idx, cache_t
            if idx == cache_idx:
                return cache_t
            return torch.from_numpy(up_frames[idx]).cuda().permute(2, 0, 1).float().div(255).contiguous()

        for j in range(total_out):
            pos = j * step
            i, frac = int(pos), pos - int(pos)
            if frac == 0:
                wr.send(up_frames[i].tobytes())
            else:
                t0 = to_gpu(i)
                t1 = torch.from_numpy(up_frames[i + 1]).cuda().permute(2, 0, 1).float().div(255).contiguous()
                cache_idx, cache_t = i + 1, t1
                mid = torch.from_dlpack(fg.run_at_timestep(t0, t1, float(frac)).image)
                wr.send(mid.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).contiguous().cpu().numpy().tobytes())
            n_written += 1
            if tick and (j % 16 == 0 or j == total_out - 1):
                tick("fg", j + 1, total_out)
        del fg, cache_t
        torch.cuda.empty_cache()
    else:
        filled = fill(up_frames, src_fps)
        for j, f in enumerate(filled):
            wr.send(f.tobytes())
            n_written += 1
            if tick and (j % 16 == 0 or j == len(filled) - 1):
                tick("fg", j + 1, len(filled))

    wr.close()
    torch.cuda.empty_cache()
    return n_written


if __name__ == "__main__":
    fr, fps = read(sys.argv[1])
    t0 = time.time()
    n = finish(fr, round(fps), sys.argv[2], fast="--best" not in sys.argv)
    out, _ = read(sys.argv[2])
    assert n == len(out) == (len(fr) - 1) * 24 // round(fps) + 1 and out[0].shape == (H, W, 3), (n, len(out), out[0].shape)
    print(f"{len(fr)} -> {n} frames at 1080p 24 fps in {time.time() - t0:.1f} s", flush=True)
