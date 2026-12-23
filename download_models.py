"""One-command model downloader for Opal's local AI studios.

Chat (Opal 1 / Flash / Nano / Power) and Opal Image (FLUX.2 [klein] 4B) already auto-download
on first launch inside server.py. Use this script to download any other studio's weights from
Hugging Face (and TAEHV / third-party helper repos) into the exact folders Opal expects.

Examples:
    python download_models.py --list
    python download_models.py --studio worlds
    python download_models.py --studio tts tts-power music-power
    python download_models.py --all
"""
import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TAEHV_RAW = "https://raw.githubusercontent.com/madebyollin/taehv/main"

STUDIOS = {
    "chat": {
        "name": "Chat & Code (Opal 1 / Flash / Flash Super / Nano / Power 1)",
        "vram": "~0.2 - 5.3 GB (auto-downloads on first launch)",
        "license": "Apache 2.0",
        "auto": True,
        "notes": "Auto-downloaded by server.py (Qwen3.5 GGUFs, SmolLM2-135M, Ternary Bonsai 2 27B).",
    },
    "image": {
        "name": "Opal Image (FLUX.2 [klein] 4B + Opal LoRA)",
        "vram": "~4.8 GB (auto-downloads on first launch)",
        "license": "Apache 2.0",
        "auto": True,
        "notes": "Auto-downloaded by server.py from black-forest-labs/FLUX.2-klein-4B.",
    },
    "image-flash": {
        "name": "Opal Image Flash (Bonsai Image Ternary 4B)",
        "vram": "~4.6 GB",
        "license": "Apache 2.0",
        "auto": False,
        "notes": "prism-ml/bonsai-image-ternary-4B-gemlite-2bit -> models/bonsai-image-ternary-4b",
    },
    "image-power": {
        "name": "Opal Image Power (Qwen-Image-2512 + 4-step Lightning)",
        "vram": "~5.6 GB (44/60 CUDA blocks + CPU DGL text encoder)",
        "license": "Apache 2.0 + MIT (TAEHV/sd.cpp)",
        "auto": False,
        "notes": "vantagewithai/Qwen-Image-2512-GGUF + LightX2V Lightning + Qwen2.5-VL-7B GGUF",
    },
    "video": {
        "name": "Opal Video (Wan 2.2 TI2V-5B + LongLive-Plug + SAM 2.1)",
        "vram": "~5.5 - 6.3 GB",
        "license": "Apache 2.0 + MIT (TAEHV) + BSD-3",
        "auto": False,
        "notes": "Wan-AI/Wan2.2-TI2V-5B + FastWan + LongLive-Plug + SAM 2.1 + TAEHV Super",
    },
    "video-power": {
        "name": "Opal Video Power (LTX-2.5 22B Distilled + Stereo Audio)",
        "vram": "~6.5 GB (UD-Q2_K_XL + CPU Gemma 4 Q4_K_M)",
        "license": "LTX-2.x Community License",
        "auto": False,
        "notes": "unsloth/LTX-2.5-GGUF + Rootport/Nz-Gemma4-12B-LTX25 + TAEHV (taeltx2_3_wide)",
    },
    "worlds": {
        "name": "Opal Worlds (LingBot-World 2.0 1.3B 6-DOF Open Worlds)",
        "vram": "~2.9 GB resident / ~6.0 GB peak",
        "license": "CC BY-NC-SA 4.0 (Non-Commercial ShareAlike)",
        "auto": False,
        "notes": "robbyant/lingbot-world-v2-1.3b-causal-fast + Wan2.1 VAE/umT5 + TAEHV",
    },
    "3d": {
        "name": "Opal 3D & 3D Power (TRELLIS.2-4B + DINOv3 ViT-L/16)",
        "vram": "~6.2 - 7.4 GB (stage-by-stage)",
        "license": "MIT (TRELLIS.2) + DINOv3 License (gated)",
        "auto": False,
        "notes": "microsoft/TRELLIS.2-4B + facebook/dinov3-vitl16-pretrain-lvd1689m",
    },
    "tts": {
        "name": "Opal TTS 1 (Kokoro-82M v1.0)",
        "vram": "~0.5 GB",
        "license": "Apache 2.0",
        "auto": False,
        "notes": "hexgrad/Kokoro-82M -> models/kokoro-82m",
    },
    "tts-power": {
        "name": "Opal TTS 1 Power (Qwen3-TTS-12Hz-1.7B + Voice Cloning)",
        "vram": "~5.8 - 6.5 GB",
        "license": "Apache 2.0",
        "auto": False,
        "notes": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice & Base",
    },
    "music": {
        "name": "Opal 1 Music (ACE-Step v1 3.5B)",
        "vram": "~6.0 GB (CPU-offloaded)",
        "license": "Apache 2.0",
        "auto": False,
        "notes": "ACE-Step/ACE-Step-v1-3.5B -> models/ace-step-3.5b",
    },
    "music-power": {
        "name": "Opal 1 Music Power (ACE-Step 1.5 Turbo)",
        "vram": "~6.2 GB (CPU-offloaded)",
        "license": "MIT",
        "auto": False,
        "notes": "ACE-Step/Ace-Step1.5 -> models/ace-step-1.5",
    },
}


def _require_hf():
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
        return hf_hub_download, snapshot_download
    except ImportError:
        print("Install huggingface_hub first:  pip install huggingface_hub", file=sys.stderr)
        sys.exit(1)


def _fetch_url(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"  Downloading {url} -> {dest.relative_to(ROOT)}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Opal-ModelDownloader"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(tmp, dest)


def _ensure_taehv_script():
    _fetch_url(f"{TAEHV_RAW}/taehv.py", ROOT / "tools" / "taehv" / "taehv.py")


def _ensure_taehv_safetensors(pth_name: str, out_safetensors: Path):
    _ensure_taehv_script()
    if out_safetensors.exists():
        return
    pth_path = ROOT / "tools" / "taehv" / pth_name
    _fetch_url(f"{TAEHV_RAW}/{pth_name}", pth_path)
    try:
        import torch
        from safetensors.torch import save_file
    except ImportError:
        print(f"  Saved {pth_name} (safetensors conversion will run when PyTorch runtime is ready).")
        return
    out_safetensors.parent.mkdir(parents=True, exist_ok=True)
    sd = torch.load(str(pth_path), map_location="cpu", weights_only=True)
    save_file(sd, str(out_safetensors))
    print(f"  Converted {pth_name} -> {out_safetensors.relative_to(ROOT)}")


def _hf_file(repo: str, filename: str, dest: Path):
    hf_hub_download, _ = _require_hf()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"  HF {repo}/{filename} -> {dest.relative_to(ROOT)}")
    cached = hf_hub_download(repo_id=repo, filename=filename, local_dir=str(dest.parent))
    src = Path(cached)
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)


def _hf_snap(repo: str, local_dir: Path, allow_patterns=None, ignore_patterns=None):
    _, snapshot_download = _require_hf()
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"  HF snapshot {repo} -> {local_dir.relative_to(ROOT)}")
    snapshot_download(
        repo_id=repo,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
    )


def _ensure_umt5_8bit():
    out = ROOT / "models" / "wan2.2-text-reader-8bit"
    if (out / "model.safetensors").exists() or (out / "pytorch_model.bin").exists():
        return
    fast = ROOT / "models" / "fastwan2.2-ti2v-5b"
    if not (fast / "text_encoder" / "config.json").exists():
        _hf_snap("FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers", fast, allow_patterns=["text_encoder/*", "tokenizer/*"])
    try:
        import gc
        import torch
        from torchao.quantization import Int8WeightOnlyConfig
        from transformers import UMT5EncoderModel, TorchAoConfig as TextAoConfig
    except ImportError:
        print("  Downloaded text_encoder -> models/fastwan2.2-ti2v-5b (8-bit quantization runs on first launch).")
        return
    print("  Quantizing CPU 8-bit umT5-XXL -> models/wan2.2-text-reader-8bit ...")
    part = ROOT / "models" / "wan2.2-text-reader-8bit.part"
    if part.exists():
        shutil.rmtree(part)
    te = UMT5EncoderModel.from_pretrained(
        str(fast), subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="cpu",
        quantization_config=TextAoConfig(Int8WeightOnlyConfig()),
    )
    te.save_pretrained(str(part), safe_serialization=False)
    del te
    gc.collect()
    os.replace(part, out)


def download_studio(studio: str, include_gated: bool = False):
    print(f"\n=== [{studio}] {STUDIOS[studio]['name']} ===")
    if studio == "chat":
        import server
        print("  Pre-fetching Chat GGUFs + Opal Nano 1 ...")
        for key, (repo, hf_files) in server.HUB.items():
            for (fname, _), local_p in zip(hf_files, server.files(key)):
                _hf_file(repo, fname, ROOT / local_p)
        return

    if studio == "image":
        import server
        repo, rev = server.KLEIN
        _, snapshot_download = _require_hf()
        dest = ROOT / "models" / "flux2-klein-4b"
        print(f"  HF snapshot {repo}@{rev[:7]} -> models/flux2-klein-4b")
        snapshot_download(repo_id=repo, revision=rev, local_dir=str(dest))
        return

    if studio == "image-flash":
        _hf_snap("prism-ml/bonsai-image-ternary-4B-gemlite-2bit", ROOT / "models" / "bonsai-image-ternary-4b")
        return

    if studio == "image-power":
        d = ROOT / "models" / "qwen-image-2512"
        _hf_file("vantagewithai/Qwen-Image-2512-GGUF", "Qwen-Image-2512-Q2_K_M.gguf", d / "Qwen-Image-2512-Q2_K_M.gguf")
        _hf_file("lightx2v/Qwen-Image-2512-Lightning", "Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors", d / "Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors")
        _hf_file("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-UD-Q4_K_XL.gguf", d / "Qwen2.5-VL-7B-Instruct-UD-Q4_K_XL.gguf")
        _hf_file("Qwen/Qwen-Image-2512", "transformer/config.json", d / "transformer_cfg" / "config.json")
        _ensure_taehv_safetensors("taew2_1.pth", d / "taew2_1.safetensors")
        return

    if studio == "video":
        _hf_snap("Wan-AI/Wan2.2-TI2V-5B", ROOT / "models" / "wan2.2-ti2v-5b", ignore_patterns=["google/*"])
        _hf_snap("FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers", ROOT / "models" / "fastwan2.2-ti2v-5b", ignore_patterns=["transformer/*"])
        _hf_snap("Efficient-Large-Model/LongLive-Plug-Wan2.2-TI2V-5B-few-step", ROOT / "models" / "longlive-plug" / "few-step")
        _hf_snap("Efficient-Large-Model/LongLive-Plug-Wan2.2-TI2V-5B-cfg", ROOT / "models" / "longlive-plug" / "cfg")
        _hf_snap("facebook/sam2.1-hiera-large", ROOT / "models" / "sam2.1-large")
        _ensure_taehv_script()
        _fetch_url(f"{TAEHV_RAW}/taew2_2_super.pth", ROOT / "tools" / "taehv" / "taew2_2_super.pth")
        _ensure_umt5_8bit()
        return

    if studio == "video-power":
        print("  Notice: LTX-2.5 is governed by the LTX-2.x Community License (see LICENSE-LTX-2.x).")
        d = ROOT / "models" / "ltx-2.5"
        _hf_snap(
            "unsloth/LTX-2.5-GGUF", d,
            allow_patterns=["distilled/ltx-2.5-22b-distilled-UD-Q2_K_XL.gguf", "vae/ltx-2.5-audio-vae-bf16.safetensors", "NOTICE", "LICENSE"],
        )
        _hf_snap(
            "Rootport/Nz-Gemma4-12B-LTX25", d,
            allow_patterns=["TextEncoder/LTX-2.5-gemma4-12b-text-encoder-Q4_K_M.gguf", "NOTICE.md", "LICENSE-APACHE-2.0"],
        )
        _ensure_taehv_safetensors("taeltx2_3.pth", d / "taeltx2_3_wide.safetensors")
        return

    if studio == "worlds":
        print("  Notice: LingBot-World 2.0 is licensed under CC BY-NC-SA 4.0 (Non-Commercial ShareAlike; see LICENSE-LingBot-World).")
        tools_lb = ROOT / "tools" / "lingbot-world-v2"
        if not tools_lb.exists():
            print("  Cloning Robbyant/lingbot-world-v2 -> tools/lingbot-world-v2")
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Robbyant/lingbot-world-v2.git", str(tools_lb)], check=True)
        d = ROOT / "models" / "lingbot-world-v2-1.3b-causal-fast"
        _hf_snap("robbyant/lingbot-world-v2-1.3b-causal-fast", d, ignore_patterns=["assets/*", "*.png"])
        _hf_snap("Wan-AI/Wan2.1-T2V-1.3B", d, allow_patterns=["google/umt5-xxl/*"])
        _hf_file("Wan-AI/Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth", ROOT / "models" / "flashvsr-v1.1" / "Wan2.1_VAE.pth")
        _ensure_taehv_safetensors("taew2_1.pth", ROOT / "models" / "qwen-image-2512" / "taew2_1.safetensors")
        _ensure_umt5_8bit()
        return

    if studio == "3d":
        _hf_snap("microsoft/TRELLIS.2-4B", ROOT / "models" / "trellis2-4b")
        dino_dir = ROOT / "models" / "dinov3-vitl16"
        if (dino_dir / "model.safetensors").exists():
            print("  DINOv3 ViT-L/16 already present in models/dinov3-vitl16.")
            return
        if not include_gated and not os.environ.get("HF_TOKEN"):
            print(
                "  [!] facebook/dinov3-vitl16-pretrain-lvd1689m is a gated Meta repository.\n"
                "      1. Accept the license at https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m\n"
                "      2. Set HF_TOKEN (or run `huggingface-cli login`) and re-run with `--studio 3d --include-gated`."
            )
            return
        try:
            _hf_snap("facebook/dinov3-vitl16-pretrain-lvd1689m", dino_dir)
        except Exception as e:
            print(
                f"  [!] Could not download gated DINOv3 model ({e}).\n"
                "      Accept the license at https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m and set HF_TOKEN."
            )
        return

    if studio == "tts":
        _hf_snap("hexgrad/Kokoro-82M", ROOT / "models" / "kokoro-82m")
        return

    if studio == "tts-power":
        _hf_snap("Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", ROOT / "models" / "qwen3-tts-1.7b-customvoice")
        _hf_snap("Qwen/Qwen3-TTS-12Hz-1.7B-Base", ROOT / "models" / "qwen3-tts-1.7b-base")
        return

    if studio == "music":
        _hf_snap("ACE-Step/ACE-Step-v1-3.5B", ROOT / "models" / "ace-step-3.5b")
        return

    if studio == "music-power":
        _hf_snap("ACE-Step/Ace-Step1.5", ROOT / "models" / "ace-step-1.5")
        return


def print_table():
    print(f"{'Studio ID':14s} | {'VRAM':36s} | {'License':30s} | Model & Path")
    print("-" * 130)
    for k, v in STUDIOS.items():
        print(f"{k:14s} | {v['vram'][:36]:36s} | {v['license'][:30]:30s} | {v['notes']}")
    print("\nUsage:")
    print("  python download_models.py --studio worlds")
    print("  python download_models.py --studio tts tts-power music-power")
    print("  python download_models.py --all --include-gated")


def main():
    ap = argparse.ArgumentParser(description="Download Opal studio models into models/ from Hugging Face.")
    ap.add_argument("--list", action="store_true", help="List available studios and exit")
    ap.add_argument("--studio", nargs="+", choices=list(STUDIOS.keys()), help="Studio(s) to download")
    ap.add_argument("--all", action="store_true", help="Download all optional studio models")
    ap.add_argument("--include-gated", action="store_true", help="Also download gated DINOv3 (requires HF_TOKEN)")
    args = ap.parse_args()

    if args.list or (not args.studio and not args.all):
        print_table()
        return

    targets = [k for k, v in STUDIOS.items() if not v["auto"]] if args.all else args.studio
    for s in targets:
        download_studio(s, include_gated=args.include_gated)
    print("\nDone! Launch Opal with:  .venv\\Scripts\\python.exe server.py")


if __name__ == "__main__":
    main()
