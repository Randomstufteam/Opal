<div align="center">

<img src="ui/opal.png" alt="Opal" width="96" />

# Opal

**One local AI studio for Chat, Code, Image, Video, Open Worlds, 3D, TTS, and Music — engineered to fit entirely inside 8 GB of VRAM.**

![8 GB VRAM](https://img.shields.io/badge/VRAM-Fits_in_8_GB-1f6f68?style=for-the-badge)
![Studios](https://img.shields.io/badge/Local_Studios-8_Built--In-2e4057?style=for-the-badge)
![Platform](https://img.shields.io/badge/Windows-NVIDIA_CUDA-76b900?style=for-the-badge)
![Privacy](https://img.shields.io/badge/100%25_Local-No_Cloud_APIs-444?style=for-the-badge)

<br/><br/>

[![Download Opal Setup.exe](https://img.shields.io/badge/Download-Opal_Setup.exe_(Windows)-1f6f68?style=for-the-badge&logo=windows)](https://github.com/Randomstufteam/Opal/releases/latest)

</div>

<p align="center">
  <img src="docs/screenshots/chat.png" alt="Opal Chat & Code Studio" width="920" />
</p>

Opal replaces a fragmented pile of web UIs with one clean, fast local workspace (`server.py` / `Opal.exe`). From a **27B** reasoning LLM and a **22B** synchronized audio-video model down to interactive **6-DOF open worlds** and **textured PBR 3D meshes**, every single studio runs locally on an **8 GB laptop GPU** (tested on an NVIDIA RTX 4060 Laptop GPU).

---

## Studio Showcase

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/worlds.png" alt="Opal Worlds UI" />
      <h4>Opal Worlds — Interactive 6-DOF Open Worlds</h4>
      Powered by <b>LingBot-World 2.0 1.3B</b> (<code>causal-fast</code>) with native <code>WASD</code> / arrow-key camera steering, unlimited stream duration via rolling FP8 KV cache + infinite <code>float64</code> RoPE, uploaded Start Image support, live prompt directing, PNG snapshots, MP4 recording, and live-toggleable <b>2× / 4× NVIDIA RTX Frame Generation</b>.
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/worlds_sample.png" alt="LingBot-World 2.0 sample frame generated on 8 GB RTX 4060" />
      <h4>Real 8 GB GPU Output (LingBot-World 2.0 1.3B)</h4>
      Native FP8 DiT + 9-frame rolling FP8 KV cache + streaming TAEHV decode runs at <b>~2.9 GB resident VRAM</b> (~6.0 GB peak) on an 8 GB RTX 4060 without spilling to system RAM.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/image.png" alt="Opal Image Studio" />
      <h4>Opal Image / Flash / Power</h4>
      Switch between <b>FLUX.2 [klein] 4B</b> (with Opal's LoRA add-on), <b>Bonsai Image Ternary 4B</b> (2-bit Gemlite), and <b>Qwen-Image-2512</b> (4-step Lightning) with NVIDIA RTX Video Super Resolution or Real-ESRGAN 2×/4× upscaling.
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/video.png" alt="Opal Video Studio" />
      <h4>Opal Video & Video Power (1080p · Audio)</h4>
      <b>Opal Video Power</b> runs <b>LTX-2.5 22B Distilled</b> in 4 steps with synchronized stereo audio + RTX VSR & Frame Gen. <b>Opal Video</b> runs <b>Wan 2.2 TI2V-5B</b> + LongLive-Plug with <b>SAM 2.1</b> click-to-change object editing.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/3d.png" alt="Opal 3D Studio" />
      <h4>Opal 3D & 3D Power (PBR Textured Meshes)</h4>
      Generates full UV-textured <code>.glb</code> 3D assets (base color, roughness, metallic PBR maps) using <b>TRELLIS.2-4B</b> + <b>DINOv3</b> (up to 1024³ cascade / 2K textures), complete with a Three.js interactive orbit viewer and automatic concept pre-rendering from text prompts.
    </td>
    <td width="50%" valign="top">
      <img src="docs/screenshots/tts.png" alt="Opal TTS Studio" />
      <h4>Opal TTS 1 & TTS 1 Power</h4>
      Fast speech with <b>Kokoro-82M</b> (~0.5 GB VRAM) or multi-lingual expressive synthesis + zero-shot voice cloning from short reference clips with <b>Qwen3-TTS-12Hz-1.7B</b>.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/screenshots/music.png" alt="Opal Music Studio" />
      <h4>Opal 1 Music & Music Power</h4>
      Generate stereo vocal or instrumental tracks with custom lyrics, BPM, and key using <b>ACE-Step v1 3.5B</b> and <b>ACE-Step 1.5 Turbo</b> (8-step DiT + 0.6B planner).
    </td>
    <td width="50%" valign="top">
      <h4>Chat & Opal Code (<code>/</code> & <code>/code</code>)</h4>
      <ul>
        <li><b>Models:</b> <code>Opal Power 1</code> (Ternary Bonsai 2 <b>27B</b>), <code>Opal 1</code> (Qwen3.5-4B), <code>Opal Flash 1</code> (2B), <code>Opal Flash Super 1</code> (0.8B), <code>Opal Nano 1</code> (SmolLM2-135M).</li>
        <li><b>Thinking & Agents:</b> 5 reasoning levels including <b>Ultra</b> (sequential 1–10 agent refinement without extra VRAM) plus live DuckDuckGo + Wikipedia search.</li>
        <li><b>Opal Code:</b> Folder-scoped coding assistant with explicit user confirmation before any shell command runs.</li>
      </ul>
    </td>
  </tr>
</table>

---

## How Everything Fits Inside 8 GB VRAM

Running models like a **27B LLM**, a **22B video-audio DiT**, or **TRELLIS.2-4B** inside an **8 GB** GPU requires eliminating idle residency and replacing multi-gigabyte bottlenecks across four layers:

```mermaid
flowchart LR
  UI["Browser / Opal.exe UI (port 8000)"] --> Hub["server.py Orchestrator"]
  Hub -->|"1. Terminates previous worker (0 MB leftover VRAM)"| Guard["Single Active GPU Worker Lock"]
  Guard -->|"Only 1 studio holds CUDA at a time"| W["Chat · Image · Video · Worlds · 3D · TTS · Music"]
  W -->|"CPU offload"| CPU["Heavy Text Encoders on System RAM (umT5-XXL 8-bit, Gemma 4, Qwen2.5-VL)"]
  W -->|"Quantized weights"| GPU["Sub-6 GB DiT / LLM (PTQ 1-bit, Gemlite 2-bit, Q2_K_M, FP8, INT8)"]
  W -->|"50 MB decoders"| TAE["Tiny AutoEncoders (TAEHV instead of 1.5 GB VAEs)"]
```

1. **One Isolated Worker Process at a Time (`server.py`):** Closing or switching studios terminates the previous worker OS process completely (`0 MB` fragmented CUDA allocator residue left behind) before starting the next engine on its dedicated localhost port (`8090`–`8104`).
2. **Extreme Quantization Where Quality Holds:**
   - **Opal Power 1 (27B LLM):** `1-bit` PTQ (`PTQ1_0`) via Prism ML's `llama.cpp` fork (`~5.3 GB` VRAM).
   - **Opal Image Flash (4B):** `2-bit` Gemlite ternary transformer + `4-bit` HQQ Qwen3-4B text encoder (`~4.6 GB` VRAM).
   - **Opal Video Power (22B DiT + Audio):** `UD-Q2_K_XL` GGUF diffusion + `Q4_K_M` Gemma 4 12B text encoder (`~6.5 GB` peak).
   - **Opal Image Power (Qwen-Image-2512):** `Q2_K_M` GGUF with **44/60** blocks pinned on CUDA and 16 streamed on demand (`~5.6 GB` VRAM).
   - **Opal Worlds (LingBot-World 2.0 1.3B):** Native RTX `FP8` dynamic-activation weights (`1.78 GB` model weights) + `FP8` 9-frame rolling KV cache (`~2.9 GB` resident, `~6.0 GB` peak).
3. **Zero-VRAM Text Encoders on CPU:** Large text encoders (`UMT5-XXL` INT8, `Qwen2.5-VL-7B`, `Gemma 4 12B`) execute on CPU RAM (`0 GB VRAM`), freeing GPU memory exclusively for diffusion/rendering.
4. **Tiny AutoEncoders (`TAEHV`) & Stage-by-Stage Offloading:** `taew2_1`, `taew2_2_super`, and `taeltx2_3_wide` decode latents in `~22–60 MB` VRAM (instead of `1.45+ GB` full VAEs), while multi-stage pipelines (**TRELLIS.2-4B**, **ACE-Step**, **Qwen3-TTS**) move unused sub-models off CUDA between stages.

---

## Easy Install (No Command Line)

1. Download **`Opal Setup.exe`** from [**Latest Releases**](https://github.com/Randomstufteam/Opal/releases/latest) and double-click it.
2. **Automatic GPU & Memory Check:** Setup scans your graphics card, VRAM, and system RAM, clearly shows which studios run on your PC (**CPU-only**, **4–6 GB GPU**, or **8 GB+ NVIDIA GPU**), and lets you check which studio packs to download right inside the installer — no terminal or Python install required.
3. Click **Open Opal** when done. Even on CPU-only laptops or integrated graphics, **Chat (`Opal Nano 1` / `Flash Super 1`)** and **TTS 1** automatically run cleanly in CPU mode instead of failing.

| Hardware Detected | What Runs |
|---|---|
| **CPU Only / Integrated GPU (< 4 GB VRAM)** | Chat & Code (`Opal Nano 1`, `Opal Flash Super 1`), `Opal TTS 1` (`Kokoro-82M`) |
| **4 – 6 GB NVIDIA GPU** | Everything above + `Opal 1` / `Flash 1` Chat on GPU + `Opal Image` / `Flash` / `Power` (at 6 GB+) |
| **8 GB+ NVIDIA GPU** | **All 8 studios on GPU** including **Opal Power 1 (27B)**, **Opal Video Power (22B + Audio)**, **Opal Worlds (6-DOF)**, **Opal 3D (TRELLIS.2)**, **Voice Cloning TTS**, and **ACE-Step Music** |

<details>
<summary>Developer / Manual Setup (Command Line)</summary>

```powershell
git clone https://github.com/Randomstufteam/Opal.git
cd Opal

python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python -m pip install transformers diffusers accelerate safetensors pillow tokenizers huggingface_hub torchao einops ftfy scipy imageio-ffmpeg easydict

# Optional: inspect & pre-download studio model packs
.venv\Scripts\python download_models.py --list
.venv\Scripts\python download_models.py --studio worlds tts music-power

# Launch web UI (http://127.0.0.1:8000) or build Opal Setup.exe (requires pywebview & pyinstaller)
.venv\Scripts\python server.py
.venv\Scripts\python build_app.py
```

*(Note: `Opal 3D` uses Meta's gated `facebook/dinov3-vitl16-pretrain-lvd1689m` — accept its license on Hugging Face, set `$env:HF_TOKEN`, and pass `--studio 3d --include-gated`.)*

</details>

---

## Licenses & Third-Party Notices

See [NOTICE](NOTICE) for full attributions, container metadata provenance, and third-party notices. Each studio UI also surfaces applicable licenses and confirmation dialogs directly in the app.

| Studio / Component | Model & License | Key Terms / Notes | License File |
|---|---|---|---|
| **Chat & Code** | `Qwen3.5` (4B / 2B / 0.8B), `SmolLM2-135M`, `Ternary Bonsai 2 27B` — **Apache 2.0** | Modified/quantized GGUF with Opal prompts & Ultra pipeline | [`LICENSE-Qwen`](LICENSE-Qwen) |
| **Opal Image** | `FLUX.2 [klein] 4B` — **Apache 2.0** | Plus Opal LoRA add-on (`opal-image-addon.safetensors`) | [`LICENSE-Qwen`](LICENSE-Qwen) |
| **Opal Image Flash** | `Bonsai Image Ternary 4B` (Prism ML) — **Apache 2.0** | Built on FLUX.2 [klein] 4B + Qwen3-4B | [`LICENSE-Qwen`](LICENSE-Qwen) |
| **Opal Image Power** | `Qwen-Image-2512` + `Lightning` LoRA — **Apache 2.0** | Runs via `stable-diffusion.cpp` (MIT) + `TAEHV` (MIT) | [`LICENSE-sd.cpp`](LICENSE-sd.cpp) |
| **Opal Video** | `Wan 2.2 TI2V-5B` + `LongLive-Plug` + `SAM 2.1` — **Apache 2.0** | `TAEHV Super` (MIT), `Real-ESRGAN` (BSD-3) | [`LICENSE-TAEHV`](LICENSE-TAEHV) |
| **Opal Video Power** | `LTX-2.5` 22B Distilled — **LTX-2.x Community License** | Subject to Section 4 & Lightricks AUP; commercial entities `>= $10M USD` revenue or competing products require a Lightricks license | [`LICENSE-LTX-2.x`](LICENSE-LTX-2.x) |
| **Opal Worlds** | `LingBot-World 2.0 1.3B` — **CC BY-NC-SA 4.0** | **Non-Commercial ShareAlike only**; derivative works require the same license | [`LICENSE-LingBot-World`](LICENSE-LingBot-World) |
| **Opal 3D / 3D Power** | `TRELLIS.2-4B` (**MIT**) + `DINOv3 ViT-L/16` (**DINOv3 License**) | Textured `.glb` viewer powered by Three.js (MIT) | [`LICENSE-TRELLIS.2`](LICENSE-TRELLIS.2), [`LICENSE-DINOv3`](LICENSE-DINOv3), [`LICENSE-Three.js`](LICENSE-Three.js) |
| **Opal TTS 1 / Power** | `Kokoro-82M` (**Apache 2.0**; CC BY 3.0/4.0 corpus) & `Qwen3-TTS 1.7B` (**Apache 2.0**) | Misaki G2P (Apache 2.0) + zero-shot voice cloning | [`LICENSE-Qwen`](LICENSE-Qwen) |
| **Opal 1 Music / Power** | `ACE-Step v1 3.5B` (**Apache 2.0**) & `ACE-Step 1.5` (**MIT**) | Multi-genre music synthesis | [`LICENSE-ACE-Step-1.5`](LICENSE-ACE-Step-1.5) |
| **Upscaling / VFX** | `Real-ESRGAN` (**BSD 3-Clause**) + optional `NVIDIA Video Effects SDK` | Automatic fallback to FILM / Real-ESRGAN | [`LICENSE-Real-ESRGAN.txt`](LICENSE-Real-ESRGAN.txt) |
