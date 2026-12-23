# Opal

Opal is a local, all-in-one AI studio designed to run on a single **8 GB laptop GPU** — covering **Chat**, **Code**, **Image**, **Video**, **Worlds**, **3D**, **TTS**, and **Music**, alongside Opal's own custom 3.05B mixture-of-experts model trained from scratch on one 8 GB GPU.

## Studios

| Studio | Route | Models / Engines | Capabilities |
|---|---|---|---|
| **Chat** | `/` | **Opal 1** (`Qwen3.5-4B`), **Opal Flash 1** (`Qwen3.5-2B`), **Opal Flash Super 1** (`Qwen3.5-0.8B`), **Opal Nano 1** (`SmolLM2-135M`), **Opal Power 1** (`Ternary Bonsai 2 27B`) | Thinking slider (`Low` → `Ultra` multi-agent pipeline), vision attachments, DuckDuckGo & Wikipedia web search, chat history sidebar |
| **Code** | `/code` | Same local LLM suite | Coding agent for a chosen project folder with explicit confirmation before running commands |
| **Image** | `/image` | **Opal Image** (`FLUX.2 [klein] 4B` + Opal LoRA add-on), **Opal Image Flash** (`Bonsai Image Ternary 4B`), **Opal Image Power** (`Qwen-Image-2512` + 4-step Lightning LoRA) | Local image generation & editing with RTX Video Super Resolution / Real-ESRGAN upscaling |
| **Video** | `/video` | **Opal Video** (`Wan 2.2 TI2V-5B` + `LongLive-Plug` + `SAM 2.1`), **Opal Video Power** (`LTX-2.5` 22B Distilled) | 1080p/24fps video generation, click-to-change object editing (`Opal Video`), synchronized audio (`Opal Video Power`) |
| **Worlds** | `/worlds` | **Opal Worlds** (`LingBot-World 2.0 1.3B` causal-fast + `TAEHV` + `Wan2.1 VAE`) | Unlimited-duration interactive 6-DOF `WASD`/arrow open worlds (rolling FP8 KV cache + infinite `float64` RoPE), optional Start Image upload, live prompt directing, optional `2×`/`4×` NVIDIA RTX Frame Generation, PNG snapshots & MP4 recording |
| **3D** | `/3d` | **Opal 3D** & **Opal 3D Power** (`TRELLIS.2-4B` + `DINOv3 ViT-L/16`) | Single-image or text-to-3D textured PBR meshes (`.glb` with UV base color, roughness, metallic maps) and Three.js interactive orbit viewer |
| **TTS** | `/tts` | **Opal TTS 1** (`Kokoro-82M v1.0`), **Opal TTS 1 Power** (`Qwen3-TTS-12Hz-1.7B`) | Fast local speech synthesis and zero-shot voice cloning |
| **Music** | `/music` | **Opal 1 Music** (`ACE-Step v1 3.5B`), **Opal 1 Music Power** (`ACE-Step 1.5`) | Local multi-genre music & vocal track generation |

## Quick Start

```powershell
# 1. Create virtualenv and install PyTorch / core dependencies
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python -m pip install datasets pillow tokenizers

# 2. Launch Opal
.venv\Scripts\python server.py
```

Open `http://127.0.0.1:8000` in your browser. Each studio runs as an isolated worker process managed by `server.py` (automatically stopping other GPU workers and pausing background training via `checkpoints/PAUSE` so everything fits inside 8 GB VRAM).

Run the self-check suite after edits:

```powershell
.venv\Scripts\python test_opal.py
```

To package `Opal.exe` and `Opal Setup.exe` with PyInstaller (`pywebview`, `pyinstaller`):

```powershell
.venv\Scripts\python build_app.py
```

## Opal 3.05B From-Scratch Training

Opal also includes the full pipeline for growing its custom **3.05B** mixture-of-experts model (`11` specialist groups × `275M` + `29M` shared backbone, `vq.pt` image tokenizer, `4,096`-token context) progressively on a single 8 GB GPU:

- Start / resume training: `.venv\Scripts\python train_all.py`
- Monitor live training (`http://127.0.0.1:8001`): `.venv\Scripts\python monitor.py`
- Atomic checkpoint verification: `.venv\Scripts\python test_checkpoint.py`

When `server.py` needs the GPU, training automatically checkpoints and steps aside via `checkpoints/PAUSE`, then resumes once inference workers close.

## Licenses & Third-Party Notices

See [NOTICE](NOTICE) for full attributions, provenance details, and component notices. Each studio UI displays applicable license links and acceptance terms where required. Key bundled license texts:

| Component / Studio | License | Notice / Restrictions | License File |
|---|---|---|---|
| **Qwen3.5 / Qwen3.8 / Ternary Bonsai / Qwen-Image-2512 / Qwen3-TTS / Kokoro / SmolLM2 / FLUX.2 [klein] / Wan 2.2 / LongLive-Plug / SAM 2.1 / ACE-Step v1** | Apache License 2.0 | Attribution & modification notices in `NOTICE` | [`LICENSE-Qwen`](LICENSE-Qwen) |
| **Opal Video Power (`LTX-2.5`)** | LTX-2.x Community License Agreement | Subject to Section 4 & Lightricks Acceptable Use Policy; entities with `>= $10M USD` annual revenue or competing products require a paid commercial license from Lightricks | [`LICENSE-LTX-2.x`](LICENSE-LTX-2.x) |
| **Opal Worlds (`LingBot-World 2.0 1.3B`)** | CC BY-NC-SA 4.0 | **Non-Commercial ShareAlike only**; share/adapt with attribution under the same license | [`LICENSE-LingBot-World`](LICENSE-LingBot-World) |
| **Opal 3D (`TRELLIS.2-4B`)** | MIT License | Geometry & texture synthesis | [`LICENSE-TRELLIS.2`](LICENSE-TRELLIS.2) |
| **DINOv3 ViT-L/16** | DINOv3 License | Meta Platforms, Inc. license terms apply | [`LICENSE-DINOv3`](LICENSE-DINOv3) |
| **Opal 1 Music Power (`ACE-Step 1.5`)** | MIT License | Music synthesis | [`LICENSE-ACE-Step-1.5`](LICENSE-ACE-Step-1.5) |
| **TAEHV / Three.js / llama.cpp / stable-diffusion.cpp** | MIT License | Tiny encoders/decoders, 3D web viewer, local C++ runtimes | [`LICENSE-TAEHV`](LICENSE-TAEHV), [`LICENSE-Three.js`](LICENSE-Three.js), [`LICENSE-sd.cpp`](LICENSE-sd.cpp) |
| **Real-ESRGAN** | BSD 3-Clause License | Image & video upscaling fallback | [`LICENSE-Real-ESRGAN.txt`](LICENSE-Real-ESRGAN.txt) |
