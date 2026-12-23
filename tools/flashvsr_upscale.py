"""Video upscaler: FlashVSR v1.1 Tiny-Long (Apache 2.0, tools/flashvsr + models/flashvsr-v1.1), one step per frame window.
Without the Block-Sparse-Attention build it uses the plain-PyTorch version patched into tools/flashvsr (same maths).
  python -m tools.flashvsr_upscale in.mp4 out.mp4      640x352 -> 1920x1080 (FlashVSR draws 2048x1152, then resized)"""
import os, sys, time, numpy as np, torch
import torch.nn.functional as F
from tools.rife.fill_frames import read, write

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "flashvsr")); sys.path.insert(0, os.path.join(HERE, "flashvsr", "examples", "WanVSR"))
from diffsynth import ModelManager, FlashVSRTinyLongPipeline      # noqa: E402
from utils.utils import Causal_LQ4x_Proj                          # noqa: E402
from utils.TCDecoder import build_tcdecoder                       # noqa: E402

W = "models/flashvsr-v1.1"
TH, TW = 1152, 2048                                              # multiples of 128 (FlashVSR's block size), exactly 16:9


def pipeline():
    mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    mm.load_models([f"{W}/diffusion_pytorch_model_streaming_dmd.safetensors"])
    pipe = FlashVSRTinyLongPipeline.from_model_manager(mm, device="cuda")
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to("cuda", dtype=torch.bfloat16)
    pipe.denoising_model().LQ_proj_in.load_state_dict(torch.load(f"{W}/LQ_proj_in.ckpt", map_location="cpu", weights_only=True))
    pipe.TCDecoder = build_tcdecoder(new_channels=[512, 256, 128, 128], new_latent_channels=16 + 768)
    pipe.TCDecoder.load_state_dict(torch.load(f"{W}/TCDecoder.ckpt", weights_only=True), strict=False)
    pipe.to("cuda"); pipe.enable_vram_management(num_persistent_param_in_dit=None)
    pipe.init_cross_kv(); pipe.load_models_to_device(["dit", "vae"])
    return pipe


@torch.no_grad()
def upscale(frames, pipe):
    """frames: list of H×W×3 uint8 -> same count at 1920×1080. Input is stretched (bicubic) to cover 2048×1152, centre-cropped."""
    h, w = frames[0].shape[:2]
    s = max(TW / w, TH / h)
    sh, sw = round(h * s), round(w * s)
    n = -(-(len(frames) + 3) // 8) * 8 + 1                        # FlashVSR takes 8k+1 frames and returns 4 fewer
    idx = list(range(len(frames))) + [len(frames) - 1] * (n - len(frames))   # padded with the last frame
    lq = torch.empty(1, 3, n, TH, TW, dtype=torch.bfloat16)        # on the processor, as the Long pipeline expects
    for j, i in enumerate(idx):
        t = torch.from_numpy(np.ascontiguousarray(frames[i])).permute(2, 0, 1)[None].float() / 127.5 - 1
        t = F.interpolate(t, size=(sh, sw), mode="bicubic", align_corners=False)
        y, x = (sh - TH) // 2, (sw - TW) // 2
        lq[0, :, j] = t[0, :, y:y + TH, x:x + TW].clamp(-1, 1).to(torch.bfloat16)
    v = pipe(prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=0, LQ_video=lq, num_frames=n,
             height=TH, width=TW, is_full_block=False, if_buffer=True, topk_ratio=2.0 * 768 * 1280 / (TH * TW),
             kv_ratio=3.0, local_range=11, color_fix=True)          # the repo's recommended settings
    v = ((v.float().clamp(-1, 1) + 1) * 127.5).round().byte()     # C T H W
    v = F.interpolate(v.permute(1, 0, 2, 3).float(), size=(1080, 1920), mode="area").round().byte()
    out = [f.permute(1, 2, 0).cpu().numpy() for f in v[:len(frames)]]
    assert len(out) == len(frames), (len(out), len(frames))
    return out


if __name__ == "__main__":
    fr, fps = read(sys.argv[1])
    t0 = time.time()
    out = upscale(fr, pipeline())
    write(sys.argv[2], out, fps)
    print(f"{len(fr)} frames {fr[0].shape[1]}x{fr[0].shape[0]} -> 1920x1080 in {time.time() - t0:.0f} s", flush=True)
