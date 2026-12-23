"""Chat with Opal in your browser.  python server.py  ->  http://127.0.0.1:8000  (Opal Code: /code)
Opal's chat model is built on Qwen3.5-4B (Apache 2.0, modified; see LICENSE-Qwen and NOTICE), run by llama.cpp at Q8.
Opal Flash 1 / Flash Super 1: Qwen3.5-2B / 0.8B, the same way. Opal Nano 1: SmolLM2-135M (Apache 2.0), 8K, text only.
Opal Power 1: PrismML's Ternary Bonsai 2 27B (Apache 2.0), packed PTQ1_0, run by PrismML's llama.cpp fork."""
import atexit, base64, hashlib, json, os, re, shutil, subprocess, threading, time, urllib.error, urllib.request
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from opal import web
try:
    from opal import hardware
except Exception:
    hardware = None

# thinking level -> thinking budget in tokens. Budgets are caps, not targets: Opal stops thinking when it's done.
# Ultra = 1-10 agents in turn, each with this budget.
# run() also caps each budget to the room the model's window has left (Opal Power: ~60K).
LEVELS = {"low": 5_000, "medium": 20_000, "high": 50_000, "extra high": 120_000, "ultra": 120_000}
# 128K with an 8-bit KV cache: same speed as 64K at full precision, which didn't leave room for more (measured 2026-11-16)
CTX, KV = 131_072, "q8_0"
# Power: 64K with a 4-bit cache is the only 64K that fits 8 GB: 30.8 tok/s vs 5.4 at full precision (user's pick, 2026-11-16).
# Nano: SmolLM2 was trained on at most 8K (user picked 8K over 64K, 2026-11-15); its cache is tiny, so full precision.
CTXS, KVS = {"nano": 8_192, "power": 65_536}, {"nano": "f16", "power": "q4_0"}
ctx = lambda name=None: CTXS.get(name or now["name"], CTX)
ANSWER_ROOM = 4_096        # tokens kept free for the reply after thinking
PORT, LLAMA = 8000, 8090
# the user picks one; only one sits on the GPU at a time (Qwen3.5, SmolLM2-135M, Ternary Bonsai 2 27B; all Apache 2.0)
MODELS = {"opal": "qwen3.5-4b", "flash": "qwen3.5-2b", "flash super": "qwen3.5-0.8b", "power": "bonsai2-27b", "nano": "smollm2-135m"}
NAMES = {"opal": "Opal 1", "flash": "Opal Flash 1", "flash super": "Opal Flash Super 1", "power": "Opal Power 1", "nano": "Opal Nano 1"}
PACK = {"power": ("ptq1_0", "mmproj-q8_0")}          # everything else: Q8 model + F16 picture reader
# kept short: a longer identity prompt made it loop "should I mention my identity?" for 20K thinking tokens
SYSTEM = "You are {}, an AI assistant made by the Opal team."
# Nano (135M) rambles into essays unless told to be brief; "helpful" stops it thinking it's about opal stones (tested 2026-11-15)
SYSTEMS = {"nano": "You are a helpful general-purpose AI assistant. Your name is {} and you were made by the Opal team. "
                   "Answer the user's question directly and briefly, in one to three sentences."}
files = lambda name: [os.path.join("models", f"{MODELS[name]}-{x}.gguf") for x in PACK.get(name, ("q8_0", "mmproj-f16"))]
# A model that isn't on this PC is downloaded on first use from these public Hugging Face copies (Apache 2.0):
# name -> (repo, [(file there, sha256), ...]) in the order of files(). The sha256 is checked, so a changed file is refused.
HUB = {"opal": ("unsloth/Qwen3.5-4B-GGUF", [("Qwen3.5-4B-Q8_0.gguf", "10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1"),
                                           ("mmproj-F16.gguf", "cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864")]),
       "flash": ("unsloth/Qwen3.5-2B-GGUF", [("Qwen3.5-2B-Q8_0.gguf", "1b04acba824817554f4ce23639bc8495ff70453b8fcb047900c731521021f2c1"),
                                            ("mmproj-F16.gguf", "7035e9cb8d7c6a9681d07eef9a364783e86ea4cd73faab2eabb4f43a101830c7")]),
       "flash super": ("unsloth/Qwen3.5-0.8B-GGUF", [("Qwen3.5-0.8B-Q8_0.gguf", "0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c"),
                                                    ("mmproj-F16.gguf", "56e4c6cfe73b0c82e3e82bc518d7591997e61d81f723fc41a586f4fa69ea2453")]),
       "power": ("prism-ml/Ternary-Bonsai-2-27B-gguf", [("Ternary-Bonsai-2-27B-PTQ1_0.gguf", "53107f530aa52eb00912263ab1ee29bd199261c87cd7b4ad4ca1318c1fe33ee3"),
                                                     ("Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf", "6807ede61d570bb86ba34b756a0fa109edc33668604de867c6ea6d8f1d631903")]),
       # SmolLM2-135M (Hugging Face, Apache 2.0): text only, no picture reader
       "nano": ("unsloth/SmolLM2-135M-Instruct-GGUF", [("SmolLM2-135M-Instruct-Q8_0.gguf", "c4a3dd037301b6ecea31d6da37f5cd793ead920dd5ddfe6d589294628d6ce66a")])}
# PTQ1_0 needs PrismML's llama.cpp fork (release prism-b12128-d7b2896, CUDA 13.3); stock llama.cpp rejects it.
# The fork's zip has no CUDA runtime, so it borrows the CUDA 13 DLLs of the stock engine via PATH.
ENGINE = {"power": "llama.cpp-prism"}
# Qwen ships the 0.8B with thinking off: its thinking loops (measured: 1,000+ tokens on "7 times 8").
# So Flash Super always answers straight away; the thinking level only changes how many Ultra agents run.
NO_THINK = {"flash super", "nano"}                           # SmolLM2 has no thinking mode
_HW = None


def _hw_info():
    global _HW
    if _HW is None:
        _HW = hardware.detect() if hardware else {"ram_gb": 0.0, "gpu_name": "Unknown", "vram_gb": 0.0, "nvidia": False, "tier": "cpu", "summary": "", "studios": []}
    return _HW


# OPAL_CPU: opal_app.py found training on the graphics card and the user picked the processor (user, 2026-11-15);
# otherwise automatically fall back to CPU mode if no >= 3.5 GB NVIDIA GPU is detected.
if "OPAL_CPU" in os.environ:
    CPU = os.environ.get("OPAL_CPU") == "1"
else:
    _hw = _hw_info()
    CPU = not (_hw.get("nvidia") and _hw.get("vram_gb", 0) >= 3.5)
CPU_MODELS = {"nano", "flash super"}
now = {"name": None, "llama": None}
atexit.register(lambda: now["llama"] and now["llama"].terminate())


# Studio engines: each needs the GPU (except Opal TTS 1, which can also run on CPU), so only one runs at a time.
IMAGE_PORT, PICS = 8092, os.path.join(os.environ.get("USERPROFILE", "."), "Pictures", "Opal")
VIDEO_PORT, VIDS = 8093, os.path.join(os.environ.get("USERPROFILE", "."), "Videos", "Opal")
VIDEO_POWER_PORT, IMAGE_POWER_PORT = 8094, 8095
MODEL3D_PORT, MODEL3D_POWER_PORT = 8096, 8097
MODELS3D_DIR = os.path.join(os.environ.get("USERPROFILE", "."), "Documents", "Opal 3D")
TTS_PORT, TTS_POWER_PORT = 8098, 8099
TTS_DIR = os.path.join(os.environ.get("USERPROFILE", "."), "Music", "Opal TTS")
MUSIC_PORT, MUSIC_POWER_PORT = 8100, 8101
MUSIC_DIR = os.path.join(os.environ.get("USERPROFILE", "."), "Music", "Opal")
IMAGE_FLASH_PORT = 8102
WORLDS_PORT = 8104
WORLDS_DIR = os.path.join(os.environ.get("USERPROFILE", "."), "Videos", "Opal Worlds")


def venv_python(tool_dir):
    py = os.path.join(tool_dir, ".venv", "Scripts", "python.exe")
    return py if os.path.exists(py) else image_python()


ENGINES = {
    "image": ("image_server.py", IMAGE_PORT, "Opal Image", lambda: image_python()),
    "image_flash": ("image_flash_server.py", IMAGE_FLASH_PORT, "Opal Image Flash", lambda: venv_python("tools/bonsai-image")),
    "image_power": ("image_power_server.py", IMAGE_POWER_PORT, "Opal Image Power", lambda: image_python()),
    "video": ("video_server.py", VIDEO_PORT, "Opal Video", lambda: image_python()),
    "video_power": ("video_power_server.py", VIDEO_POWER_PORT, "Opal Video Power", lambda: image_python()),
    "model3d": ("model3d_server.py", MODEL3D_PORT, "Opal 3D", lambda: venv_python("tools/trellis2")),
    "model3d_power": ("model3d_power_server.py", MODEL3D_POWER_PORT, "Opal 3D Power", lambda: venv_python("tools/trellis2")),
    "tts": ("tts_server.py", TTS_PORT, "Opal TTS 1", lambda: image_python()),
    "tts_power": ("tts_power_server.py", TTS_POWER_PORT, "Opal TTS 1 Power", lambda: venv_python("tools/qwen-tts")),
    "music": ("music_server.py", MUSIC_PORT, "Opal 1 Music", lambda: venv_python("tools/ace-step")),
    "music_power": ("music_power_server.py", MUSIC_POWER_PORT, "Opal 1 Music Power", lambda: venv_python("tools/ace-step-1.5")),
    "worlds": ("worlds_server.py", WORLDS_PORT, "Opal Worlds", lambda: image_python()),
}
image = {"proc": None, "kind": None}
atexit.register(lambda: stop_image())
# on a PC without this project folder, Opal Video isn't downloadable yet (shortcut: add it to the first-use download like Image)
VIDEO_FILES = ["models/wan2.2-baked-plug/config.json", "models/wan2.2-text-reader-8bit/config.json", "models/fastwan2.2-ti2v-5b/vae",
               "models/fastwan2.2-ti2v-5b/tokenizer", "tools/taehv/taew2_2_super.pth",
               "models/film/film_net_fp16.pt", "models/upscaler/realesr-general-x4v3.pth", "models/upscaler/RealESRGAN_x4plus.pth"]
WORLDS_FILES = ["models/lingbot-world-v2-1.3b-causal-fast/model.safetensors.index.json",
                "models/lingbot-world-v2-1.3b-causal-fast/google/umt5-xxl/spiece.model",
                "models/wan2.2-text-reader-8bit/model.safetensors",
                "models/flashvsr-v1.1/Wan2.1_VAE.pth",
                "models/qwen-image-2512/taew2_1.safetensors"]
VIDEO_POWER_FILES = ["tools/sd.cpp/sd-server.exe",
                     "models/ltx-2.5/distilled/ltx-2.5-22b-distilled-UD-Q2_K_XL.gguf",
                     "models/ltx-2.5/TextEncoder/LTX-2.5-gemma4-12b-text-encoder-Q4_K_M.gguf",
                     "models/ltx-2.5/taeltx2_3_wide.safetensors",
                     "models/ltx-2.5/vae/ltx-2.5-audio-vae-bf16.safetensors"]
IMAGE_FLASH_FILES = ["models/bonsai-image-ternary-4b/transformer-gemlite-int2/state_dict.pt",
                     "models/bonsai-image-ternary-4b/text_encoder-hqq-4bit/qmodel.pt",
                     "models/bonsai-image-ternary-4b/vae/diffusion_pytorch_model.safetensors"]
IMAGE_POWER_FILES = ["tools/sd.cpp/sd-cli.exe",
                     "models/qwen-image-2512/Qwen-Image-2512-Q2_K_M.gguf",
                     "models/qwen-image-2512/Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors",
                     "models/qwen-image-2512/Qwen2.5-VL-7B-Instruct-UD-Q4_K_XL.gguf",
                     "models/qwen-image-2512/taew2_1.safetensors",
                     "models/qwen-image-2512/transformer_cfg/config.json"]
MODEL3D_FILES = [
    "models/trellis2-4b/pipeline.json",
    "models/trellis2-4b/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
    "models/trellis2-4b/ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors",
    "models/dinov3-vitl16/model.safetensors",
]
MODEL3D_POWER_FILES = [
    "models/trellis2-4b/pipeline.json",
    "models/trellis2-4b/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    "models/trellis2-4b/ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
    "models/dinov3-vitl16/model.safetensors",
]
TTS_FILES = ["models/kokoro-82m/config.json", "models/kokoro-82m/kokoro-v1_0.pth"]
TTS_POWER_FILES = ["models/qwen3-tts-1.7b-customvoice/config.json", "models/qwen3-tts-1.7b-base/config.json"]
MUSIC_FILES = ["models/ace-step-3.5b/ace_step_transformer/diffusion_pytorch_model.safetensors"]
MUSIC_POWER_FILES = ["models/ace-step-1.5/acestep-v15-turbo", "models/ace-step-1.5/acestep-5Hz-lm-0.6B"]
ENGINE_FILES = {
    "image_flash": (IMAGE_FLASH_FILES, "Opal Image Flash models are missing from models/bonsai-image-ternary-4b."),
    "image_power": (IMAGE_POWER_FILES, "Opal Image Power models are missing from models/qwen-image-2512."),
    "video": (VIDEO_FILES, "Opal Video isn't downloadable on this PC yet: its models are only in the project folder for now."),
    "video_power": (VIDEO_POWER_FILES, "Opal Video Power models are missing from models/ltx-2.5."),
    "model3d": (MODEL3D_FILES, "Opal 3D models are missing from models/trellis2-4b."),
    "model3d_power": (MODEL3D_POWER_FILES, "Opal 3D Power models are missing from models/trellis2-4b."),
    "tts": (TTS_FILES, "Opal TTS 1 models are missing from models/kokoro-82m."),
    "tts_power": (TTS_POWER_FILES, "Opal TTS 1 Power models are missing from models/qwen3-tts-1.7b-customvoice."),
    "music": (MUSIC_FILES, "Opal 1 Music models are missing from models/ace-step-3.5b."),
    "music_power": (MUSIC_POWER_FILES, "Opal 1 Music Power models are missing from models/ace-step-1.5."),
    "worlds": (WORLDS_FILES, "Opal Worlds models are missing from models/lingbot-world-v2-1.3b-causal-fast."),
}
# What Opal Image needs on a PC without this project folder, fetched on first use: FLUX.2 [klein] 4B (Black Forest Labs,
# Apache 2.0) pinned to one revision, so the small unhashed files can't change either; Real-ESRGAN x4plus (BSD-3).
KLEIN = ("black-forest-labs/FLUX.2-klein-4B", "e7b7dc27f91deacad38e78976d1f2b499d76a294")
KLEIN_FILES = [("LICENSE.md", None), ("model_index.json", None), ("scheduler/scheduler_config.json", None),
               ("text_encoder/config.json", None), ("text_encoder/generation_config.json", None),
               ("text_encoder/model.safetensors.index.json", None),
               ("text_encoder/model-00001-of-00002.safetensors", "8c0506e7f4936fa7e26183a4fd8da4e2bdbc5990ba64ae441f965d51228f36ea"),
               ("text_encoder/model-00002-of-00002.safetensors", "82f2bd839378541b0557bfabaf37c7d3d637071fdcb73302dedd7cf61162ce07"),
               ("tokenizer/added_tokens.json", None), ("tokenizer/chat_template.jinja", None), ("tokenizer/merges.txt", None),
               ("tokenizer/special_tokens_map.json", None), ("tokenizer/tokenizer_config.json", None), ("tokenizer/vocab.json", None),
               ("tokenizer/tokenizer.json", "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
               ("transformer/config.json", None),
               ("transformer/diffusion_pytorch_model.safetensors", "9f29f9edcfdae452a653ffb51a534ca4decd389952c225724ff3b94042612a6e"),
               ("vae/config.json", None),
               ("vae/diffusion_pytorch_model.safetensors", "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04")]
UPSCALER = ("models/upscaler/RealESRGAN_x4plus.pth", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1")
# the image runtime: Python packed in Opal Setup (tools/python) + these exact versions, as tested
TORCH = ["torch==2.15.0", "--index-url", "https://download.pytorch.org/whl/cu132"]
IMAGE_PACKAGES = ["torchao==0.18.0", "diffusers==0.43.0", "transformers==5.22.2", "accelerate==1.15.0", "spandrel==0.4.2",
                  "safetensors==0.8.0", "huggingface_hub==2.4.0", "tokenizers==0.23.3", "pillow==13.0.0", "numpy==2.5.4", "einops==0.8.2"]
# short on purpose: PyTorch nests files ~175 characters deep and Windows stops at 260 unless long paths are on
RT = os.path.join(os.environ.get("LOCALAPPDATA", "."), "Opal", "rt")
IMAGE_GB = 19                                                # ~16 GB of models + ~3 GB of runtime


def image_python():
    """This project's .venv on a developer PC; else the runtime Opal set up (RT, finished when ready.txt exists)."""
    dev = os.path.join(".venv", "Scripts", "python.exe")
    return dev if os.path.exists(dev) else os.path.join(RT, "Scripts", "python.exe")


def klein_files():
    base = os.path.join("models", "flux2-klein-base-4b")          # a developer PC shares the base model's text reader
    for rel, sha in KLEIN_FILES:
        local = os.path.join("models", "flux2-klein-4b", *rel.split("/"))
        if rel.startswith("transformer/") and os.path.isdir(os.path.join("models", "opal-image-4b", "transformer")):
            continue                                           # merged with Opal's add-on (opal/merge_image.py); the plain copy is gone
        if not os.path.exists(local) and rel.split("/")[0] in ("text_encoder", "tokenizer", "vae") and os.path.exists(os.path.join(base, *rel.split("/"))):
            continue
        yield local, f"https://huggingface.co/{KLEIN[0]}/resolve/{KLEIN[1]}/{rel}", sha, "Opal Image" if sha else "Opal Image's settings"
    yield UPSCALER[0], UPSCALER[1], UPSCALER[2], "the upscaler"


def image_ready():
    runtime = os.path.exists(image_python()) and (image_python().startswith(".venv") or os.path.exists(os.path.join(RT, "ready.txt")))
    return runtime and all(os.path.exists(p) for p, *_ in klein_files())


def image_setup():
    """First use on a fresh install: builds the image runtime, then downloads the models. Safe to rerun after a failure."""
    if not os.path.exists(os.path.join(RT, "ready.txt")) and not os.path.exists(os.path.join(".venv", "Scripts", "python.exe")):
        base = os.path.join("tools", "python", "python.exe")
        if not os.path.exists(base):
            raise ValueError("Opal Image's runtime is missing. Run Opal Setup again.")
        py = os.path.join(RT, "Scripts", "python.exe")
        if not os.path.exists(py):
            yield "status", "Setting up Opal Image's runtime..."
            subprocess.run([base, "-m", "venv", RT], check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for what, args in (("PyTorch (about 2.5 GB)", TORCH), ("the drawing tools", IMAGE_PACKAGES)):
            yield "status", f"Installing {what}..."
            p = subprocess.Popen([py, "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", *args],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            tail = []
            for line in p.stdout:
                tail = (tail + [line.strip()])[-5:]
                if line.startswith(("Downloading", "Collecting", "Installing")):
                    yield "status", f"Installing {what}: {line.strip()[:120]}"
            if p.wait():
                raise ValueError(f"Couldn't install {what}. Check your internet connection and try again. ({' / '.join(tail)[-300:]})")
        open(os.path.join(RT, "ready.txt"), "w").write("ok")
    for path, url, sha, what in klein_files():
        yield from fetch(path, url, sha, what)


def stop_image():
    """Stops whichever engine (Image or Video) holds the graphics card."""
    if image["proc"]:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(image["proc"].pid)], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        image["proc"].wait()
        image["proc"] = image["kind"] = None
        if os.path.exists(os.path.join("checkpoints", "PAUSE")) and not os.environ.get("OPAL_HOLD"):
            os.remove(os.path.join("checkpoints", "PAUSE"))  # Opal Image training carries on (OPAL_HOLD: the window holds it)


def start_image(kind="image"):
    if image["proc"] and image["proc"].poll() is None and image["kind"] == kind:
        return
    stop_image()                                             # the other engine, if it's running
    if kind == "image" and not image_ready():
        raise ValueError("Opal Image isn't set up yet")
    if kind in ENGINE_FILES:
        req_files, err_msg = ENGINE_FILES[kind]
        if not all(os.path.exists(p) for p in req_files):
            raise ValueError(err_msg)
    script, _, _, py_fn = ENGINES[kind]
    py = py_fn()
    if not os.path.exists(py):
        raise ValueError(f"Runtime for {ENGINES[kind][2]} is missing ({py}).")
    if now["llama"] and not (CPU and kind == "tts"):         # free the GPU for the studio engine
        now["llama"].terminate(); now["llama"].wait()
        now["llama"] = now["name"] = None
    image["kind"], image["proc"] = kind, subprocess.Popen([py, "-u", script], stdout=open(os.path.join("checkpoints", script[:-3] + ".log"), "w"),
                                                          stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def ask_image(path, req=None, kind="image"):
    """Talks to the engine; returns its JSON reply (errors included)."""
    _, port, title, _ = ENGINES[kind]
    if not (image["proc"] and image["proc"].poll() is None and image["kind"] == kind):
        return {"status": "stopped", "msg": f"{title} isn't running"} if path == "/health" else {"error": f"{title} isn't running"}
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if req is None else json.dumps(req).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=1800) as f:
            return json.load(f)
    except urllib.error.HTTPError as e:
        return json.load(e)
    except OSError:
        return {"status": "starting", "msg": f"Starting {title}..."} if path == "/health" else {"error": f"{title} is still starting"}


def start(name):
    """(Re)starts llama-server, which holds the model on the GPU; this server talks to it on localhost only."""
    stop_image()
    if now["llama"]:
        now["llama"].terminate()
        now["llama"].wait()
    model, mmproj = files(name)
    cmd = [os.path.join("tools", ENGINE.get(name, "llama.cpp"), "llama-server.exe"), "-m", model, "-ngl", "0" if CPU else "99", "-fa", "on", "-c", str(ctx(name)),
           "-ctk", KVS.get(name, KV), "-ctv", KVS.get(name, KV),
           "--host", "127.0.0.1", "--port", str(LLAMA), "--reasoning-format", "deepseek", "-np", "1"]
    if os.path.exists(mmproj):
        cmd += ["--mmproj", mmproj, "--no-mmproj-offload"]   # picture reader on the CPU: the GPU is full at 128K
    now["name"], now["llama"] = name, subprocess.Popen(cmd, stdout=open(os.path.join("checkpoints", "llama_server.log"), "w"),
                                                      stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                                      env={**os.environ, "PATH": os.path.abspath(os.path.join("tools", "llama.cpp")) + os.pathsep + os.environ["PATH"],
                                                           # -ngl 0 alone still opens the card and offloads big batches to it
                                                           **({"CUDA_VISIBLE_DEVICES": "-1"} if CPU else {})})
    for _ in range(300):
        time.sleep(1)
        if now["llama"].poll() is not None:                  # also catches a leftover llama-server holding the port
            break
        try:
            if json.load(urllib.request.urlopen(f"http://127.0.0.1:{LLAMA}/health", timeout=2)).get("status") == "ok":
                return
        except OSError:
            pass
    now["name"] = None
    raise RuntimeError(f"{NAMES[name]} couldn't start; see checkpoints/llama_server.log")


def download(name):
    """Fetches a model's missing files, yielding progress for the chat page. Saved under a .part name until the
    checksum matches, so a half-finished or tampered download is never loaded. If Opal was closed mid-download,
    the .part is kept and the next try carries on from where it got to."""
    repo, parts = HUB[name]
    for path, (remote, sha) in zip(files(name), parts):
        yield from fetch(path, f"https://huggingface.co/{repo}/resolve/main/{remote}", sha,
                         NAMES[name] + ("'s picture reader" if "mmproj" in path else ""))


def fetch(path, url, sha, what):
    """One file, resumable, checked against its sha256 (sha None: a small file pinned by the URL's revision)."""
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    yield "status", f"Downloading {what}..."
    part, h, got = path + ".part", hashlib.sha256(), 0
    if os.path.exists(part):                             # an earlier download was stopped: hash what's there, then resume
        yield "status", f"Picking up {what}'s download where it stopped..."
        with open(part, "rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
                got += len(chunk)
    shown = total = got
    try:
        req = urllib.request.Request(url, headers={"Range": f"bytes={got}-"} if got else {})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as f:
            if r.status != 206:                          # the server sent the whole file: start over
                h, got = hashlib.sha256(), 0
            total = got + int(r.headers.get("Content-Length") or 0)
            if total - got > shutil.disk_usage(os.path.dirname(path)).free - 2e9:
                raise ValueError(f"Not enough disk space for {what} ({(total - got) / 1e9:.1f} GB needed)")
            while chunk := r.read(1 << 20):
                f.write(chunk)
                h.update(chunk)
                got += len(chunk)
                if got - shown >= 20e6:                  # a progress line every 20 MB
                    shown = got
                    yield "status", f"Downloading {what}: {got / 1e6:,.0f} of {total / 1e6:,.0f} MB ({got * 100 // max(total, 1)}%)"
    except urllib.error.HTTPError as e:
        if e.code != 416:                                # 416: the .part already holds the whole file
            raise ValueError(f"Couldn't download {what}: {e.reason}. Try again.")
    except urllib.error.URLError as e:
        raise ValueError(f"Couldn't download {what}: {e.reason}. Check your internet connection; it will carry on from here.")
    if got < total:                                      # the connection ended early: keep the .part to resume
        raise ValueError(f"{what}'s download stopped at {got * 100 // total}%. Try again to carry on.")
    if sha and h.hexdigest() != sha:
        os.remove(part)                                  # a bad file can't be resumed: the next try starts clean
        raise ValueError(f"{what} didn't download correctly (checksum mismatch). Try again.")
    os.replace(part, path)


if os.path.exists(files("opal")[0]) and not CPU:             # a fresh install has no model yet: the first message downloads it
    start("opal")
gpu = threading.Lock()
load = threading.Lock()                                      # one model download/switch at a time: two would write the same .part


def content(m):
    if not m.get("image") or m["role"] != "user":            # old saved chats have pictures on Opal's turns: text only
        return m["content"]
    head, raw = m["image"].split(",", 1)
    if not head.startswith("data:image/") or len(base64.b64decode(raw, validate=True)) > 10_000_000:
        raise ValueError("image must be a picture under 10 MB")
    if len(HUB[now["name"]][1]) < 2:
        raise ValueError(f"{NAMES[now['name']]} can't read pictures. Pick a bigger Opal to send one.")
    if not os.path.exists(files(now["name"])[1]):
        raise ValueError("pictures aren't set up yet")
    return [{"type": "image_url", "image_url": {"url": m["image"]}}, {"type": "text", "text": m["content"]}]


def run(msgs, budget, live, **extra):
    """One Opal turn. Streams its events if live; returns its reply text either way."""
    # shortcut: tokens guessed as characters / 3 (safe for English); drop oldest turns to fit. Exact count needs /tokenize
    while len(msgs) > 1 and sum(len(m["content"]) for m in msgs) / 3 > ctx() - ANSWER_ROOM - 2_000:
        msgs = msgs[1:]
    used = sum(len(m["content"]) for m in msgs) // 3 + 1_000 * sum(bool(m.get("image")) for m in msgs)
    budget = 0 if now["name"] in NO_THINK else max(0, min(budget, ctx() - used - ANSWER_ROOM))
    body = {"messages": [{"role": "system", "content": SYSTEMS.get(now["name"], SYSTEM).format(NAMES[now["name"]])}] + [{"role": m["role"], "content": content(m)} for m in msgs],
            # Qwen3.5's recommended thinking-mode sampling; presence_penalty 1.5 is what stops thinking loops
            # (temp 0.7, top_p 0.8: Qwen's general non-thinking settings; looser ones made the 0.8B spray emoji)
            "stream": True, "temperature": 1.0 if budget else 0.7, "top_p": 0.95 if budget else 0.8, "top_k": 20, "min_p": 0,
            "presence_penalty": 1.5,
            # Bonsai's card: thinking wants min_p 0.05 and no presence penalty; a 0 budget doesn't stop its thinking, "none" does
            **({"min_p": 0.05 if budget else 0, "presence_penalty": 0 if budget else 1.5, "reasoning_effort": "xhigh" if budget else "none"}
               if now["name"] == "power" else {}),
            # SmolLM2's card: temp 0.2, top_p 0.9; a light repeat penalty instead of presence 1.5, which pushed it off topic
            **({"temperature": 0.2, "top_p": 0.9, "presence_penalty": 0, "repeat_penalty": 1.1} if now["name"] == "nano" else {}),
            "max_tokens": budget + ANSWER_ROOM, "thinking_budget_tokens": budget,
            "chat_template_kwargs": {"enable_thinking": budget > 0}, **extra}
    req = urllib.request.Request(f"http://127.0.0.1:{LLAMA}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    text = ""
    try:
        r = urllib.request.urlopen(req, timeout=3600)
    except urllib.error.HTTPError as e:                      # e.g. the chat is longer than the window: say why
        raise ValueError(json.loads(e.read()).get("error", {}).get("message", str(e)))
    with r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])["choices"][0]["delta"]
            for kind, v in (("think", d.get("reasoning_content")), ("text", d.get("content"))):
                if v:
                    text += v if kind == "text" else ""
                    if live:
                        yield kind, v
    return text.strip()


size = lambda msgs: sum(len(m["content"]) for m in msgs) // 3        # rough tokens, as in run()
summaries = {}   # shortcut: kept in memory only, so a restart re-summarizes once; move to the browser if that's slow


def compact(msgs):
    """Like Claude Code's auto-compact: once a chat passes half the window (so thinking keeps room), older turns are
    replaced by Opal's own summary of them. The newest quarter of the window stays word for word."""
    if size(msgs) <= ctx() // 2:
        return msgs
    keep = len(msgs) - 1
    while keep > 0 and size(msgs[keep - 1:]) <= ctx() // 4:
        keep -= 1
    while keep < len(msgs) - 1 and msgs[keep]["role"] != "user":
        keep += 1
    digest = lambda k: hashlib.sha256(json.dumps([now["name"]] + msgs[:k]).encode()).hexdigest()   # per model: Flash's summaries are weaker
    key = digest(keep)
    if key not in summaries:
        yield "status", "Summarizing earlier messages..."
        # continue from the longest part already summarized, so each new turn only summarizes what's new
        done = next((k for k in range(keep - 1, 0, -1) if digest(k) in summaries), 0)
        summary, chunk = summaries.get(digest(done), "") if done else "", []
        for m in msgs[done:keep] + [None]:                               # in pieces that fit the window, oldest first
            if m is None or size(chunk + [m]) > ctx() // 2:
                text = "\n\n".join(f"{c['role']}: {c['content']}" for c in chunk)
                summary = yield from run([{"role": "user", "content":
                    f"Summary so far:\n{summary}\n\nMore of the conversation:\n{text}\n\nWrite an updated summary of this "
                    "conversation that keeps every fact, decision, name, number and open question needed to continue it. "
                    "Call the two sides \"the user\" and \"Opal\"."}],
                    0, False, max_tokens=3_000)
                chunk = []
            if m is not None:
                chunk.append(m)
        summaries[key] = summary
    return [{"role": "user", "content": f"(Older messages of this chat were summarized to save space. Summary:)\n{summaries[key]}"}] + msgs[keep:]


def rate(past, q, pic):
    """Ultra: how hard the task is, 0-9, answered by Opal without thinking."""
    ask = past + [{"role": "user", "image": pic, "content":
                   f"How hard is this task? Answer with one digit, 0 (easy) to 9 (very hard).\n\nTask: {q[:2000]}"}]
    a = yield from run(ask, 0, False, max_tokens=2, temperature=0)
    return int(a[0]) if a[:1].isdigit() else 4


def chat(req):
    """Yields UI events for one request. Validates everything that came from the browser."""
    msgs = []
    for m in req["messages"][-1000:]:                        # long chats are summarized by compact(), not cut
        if m.get("role") not in ("user", "assistant"):
            raise ValueError("bad role")
        msgs.append({"role": m["role"], "content": str(m.get("content", ""))[:20_000], "image": m.get("image") or None})
    if not msgs or msgs[-1]["role"] != "user":
        raise ValueError("last message must be from the user")
    name = req.get("model", "opal")
    if name not in MODELS:
        raise ValueError("unknown model")
    if CPU and name not in CPU_MODELS:
        raise ValueError(f"Opal is running on your processor while training uses the graphics card, so {NAMES[name]} can't run. "
                         "Pick Opal Nano 1 or Opal Flash Super 1, or reopen Opal and choose the graphics card.")
    if name != now["name"]:
        if not load.acquire(blocking=False):
            yield "status", "Waiting for the model that's already downloading or loading..."
            load.acquire()
        try:
            if name != now["name"]:                          # the other request may have just loaded it
                yield from download(name)
                yield "status", f"Loading {NAMES[name]}..."
                start(name)
        finally:
            load.release()
    msgs = yield from compact(msgs)
    # Nano (135M) can't think: no thinking levels at all, not even Ultra's agents (user, 2026-11-16)
    level = None if name == "nano" else req.get("level", "medium")
    budget = LEVELS.get(level, 0)
    if req.get("search") and msgs[-1]["content"].strip():
        yield "status", "Searching the web..."
        results = web.search(str(req.get("query") or msgs[-1]["content"]))
        yield "sources", [{"title": r["title"], "url": r["url"]} for r in results]
        msgs[-1]["content"] = web.prompt(msgs[-1]["content"], results)
    if level != "ultra":
        yield from run(msgs, budget, live=True)
        return
    # Ultra: Opal rates how hard the task is (0-9) and uses that many agents plus one (1-10).
    # Agents take turns on one copy of Opal, so VRAM use is the same as a normal reply.
    # Extra agents add more check-and-rewrite rounds; the last agent always does the final pass, streamed live.
    past, q, pic = msgs[:-1], msgs[-1]["content"], msgs[-1]["image"]
    ask = lambda text, image=pic: past + [{"role": "user", "content": text, "image": image}]
    n = 1 + (yield from rate(past, q, pic))
    stages = ["final"] if n == 1 else ["draft", "final"] if n == 2 else \
        ["research", "draft"] + (["check", "draft"] * 4)[:n - 3] + ["final"]
    notes, draft, problems = "", "", ""
    context = lambda: "".join(f"\n\n{k}:\n{v}" for k, v in [("Useful notes", notes), ("Draft answer", draft),
                                                           ("Problems found", problems)] if v)
    for i, stage in enumerate(stages, 1):
        status = {"research": "finding information", "draft": "rewriting" if draft else "writing",
                  "check": "checking for errors", "final": "doing the final pass"}[stage]
        yield "status", f"Agent {i} of {n} is {status}..."
        if stage == "research":
            notes = (yield from run(ask(f"List the key facts and ideas needed for this request, briefly.\n\nRequest: {q}"),
                                    budget, False))
            yield "think", f"Agent {i} - research:\n{notes}\n\n"
        elif stage == "draft":
            fix = "\n\nWrite an improved answer that fixes these problems." if problems else ""
            draft, problems = (yield from run(ask(q + context() + fix), budget, False)), ""
            yield "think", f"Agent {i} - draft:\n{draft}\n\n"
        elif stage == "check":
            problems = yield from run(ask(f"Request: {q}\n\nAnswer:\n{draft}\n\nList any mistakes in this answer."),
                                      budget, False)
            yield "think", f"Agent {i} - check:\n{problems}\n\n"
        else:
            extra = context()
            # the notes/draft come from earlier agents, not the user: without saying so, it thanks the user for "your draft"
            yield from run(ask(q + extra + ("\n\nWrite the best final answer to the request. The notes and draft above "
                                            "are your own earlier work; the user hasn't seen them, so don't mention them."
                                            if extra else "")),
                           budget, True)


LEGAL_FILES = {
    "/legal/notice": "NOTICE",
    "/legal/apache-2.0": "LICENSE-Qwen",
    "/legal/ltx-2.5": "LICENSE-LTX-2.x",
    "/legal/ltx-notice": os.path.join("models", "ltx-2.5", "NOTICE"),
    "/legal/gemma-notice": os.path.join("models", "ltx-2.5", "NOTICE.md"),
    "/legal/taehv": "LICENSE-TAEHV",
    "/legal/sd.cpp": "LICENSE-sd.cpp",
    "/legal/real-esrgan": "LICENSE-Real-ESRGAN.txt",
    "/legal/llama.cpp": os.path.join("tools", "llama.cpp", "LICENSE-llama.cpp"),
    "/legal/longlive-notices": os.path.join("models", "longlive-plug", "THIRD_PARTY_NOTICES.md"),
    "/legal/lingbot-world": "LICENSE-LingBot-World",
    "/legal/trellis2": "LICENSE-TRELLIS.2",
    "/legal/dinov3": "LICENSE-DINOv3",
    "/legal/ace-step-1.5": "LICENSE-ACE-Step-1.5",
    "/legal/three.js": "LICENSE-Three.js",
}


class Handler(BaseHTTPRequestHandler):
    def send_range(self, path, mime):
        body = open(path, "rb").read()
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if not m or not body:                                    # without byte ranges media players can't seek
            return self.send(body, mime)
        a, b = m.groups()
        start = int(a) if a else max(0, len(body) - int(b or 0))
        end = min(int(b), len(body) - 1) if a and b else len(body) - 1
        if start > end:
            self.send_response(416); self.send_header("Content-Range", f"bytes */{len(body)}"); self.end_headers()
            return
        self.send_response(206)
        self.send_header("Content-Type", mime)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        return self.wfile.write(body[start:end + 1])

    def do_GET(self):
        if self.path.startswith("/image/file/"):                    # a picture Opal Image saved
            name = self.path[len("/image/file/"):]
            path = os.path.join(PICS, name)
            if not re.fullmatch(r"[\w-]{1,80}\.png", name) or not os.path.exists(path):
                return self.send_error(404)
            return self.send(open(path, "rb").read(), "image/png")
        if self.path.startswith("/video/file/"):                    # a video Opal Video saved
            name = self.path[len("/video/file/"):]
            path = os.path.join(VIDS, name)
            if not re.fullmatch(r"[\w-]{1,80}\.mp4", name) or not os.path.exists(path):
                return self.send_error(404)
            return self.send_range(path, "video/mp4")
        if self.path.startswith("/worlds/file/"):                   # a recording Opal Worlds saved
            name = self.path[len("/worlds/file/"):]
            path = os.path.join(WORLDS_DIR, name)
            if not re.fullmatch(r"[\w-]{1,80}\.mp4", name) or not os.path.exists(path):
                return self.send_error(404)
            return self.send_range(path, "video/mp4")
        if self.path.split("?", 1)[0] == "/worlds/stream":          # live MJPEG open-world stream
            if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
                return self.send_error(403)
            if not (image["proc"] and image["proc"].poll() is None and image["kind"] == "worlds"):
                return self.send_error(503)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{WORLDS_PORT}/stream", timeout=30) as r:
                    self.send_response(200)
                    self.send_header("Content-Type", r.headers.get("Content-Type", "multipart/x-mixed-replace; boundary=frame"))
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.end_headers()
                    while True:
                        chunk = r.read(16384)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            return
        if self.path.startswith("/3d/file/"):                       # a 3D mesh (.glb) or preview (.png)
            name = self.path[len("/3d/file/"):]
            path = os.path.join(MODELS3D_DIR, name)
            if not re.fullmatch(r"[\w-]{1,80}\.(glb|png)", name) or not os.path.exists(path):
                return self.send_error(404)
            return self.send(open(path, "rb").read(), "model/gltf-binary" if name.endswith(".glb") else "image/png")
        if self.path.startswith("/tts/file/"):                      # speech audio (.wav)
            name = self.path[len("/tts/file/"):]
            path = os.path.join(TTS_DIR, name)
            if not re.fullmatch(r"[\w-]{1,80}\.wav", name) or not os.path.exists(path):
                return self.send_error(404)
            return self.send_range(path, "audio/wav")
        if self.path.startswith("/music/file/"):                    # music track (.wav/.flac/.mp3)
            name = self.path[len("/music/file/"):]
            path = os.path.join(MUSIC_DIR, name)
            if not re.fullmatch(r"[\w-]{1,80}\.(wav|flac|mp3)", name) or not os.path.exists(path):
                return self.send_error(404)
            mime = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}[name.rsplit(".", 1)[1]]
            return self.send_range(path, mime)
        if self.path.startswith("/vendor/"):                        # vendored JS modules (Three.js)
            name = self.path[len("/vendor/"):]
            path = os.path.join("ui", "vendor", name)
            if not re.fullmatch(r"[\w.-]{1,80}\.js", name) or not os.path.exists(path):
                return self.send_error(404)
            return self.send(open(path, "rb").read(), "application/javascript; charset=utf-8")
        if self.path == "/system":
            return self.send(json.dumps(_hw_info()).encode("utf-8"), "application/json")
        legal = LEGAL_FILES.get(self.path)
        if legal:
            if not os.path.exists(legal):
                return self.send_error(404)
            return self.send(open(legal, "rb").read(), "text/plain; charset=utf-8")
        page = {"/": "index.html", "/index.html": "index.html", "/code": "index.html", "/image": "image.html",
                "/video": "video.html", "/worlds": "worlds.html", "/3d": "3d.html", "/tts": "tts.html", "/music": "music.html"}.get(self.path)
        if not page:                                                 # /code = Opal Code, same page
            return self.send_error(404)
        body = open(os.path.join("ui", page), "rb").read()
        self.send(body.replace(b"<html", b"<html data-cpu", 1) if CPU else body, "text/html; charset=utf-8")

    def send(self, body, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        if kind.startswith(("video/", "audio/")):
            self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        # Only Opal's own page may post: other sites can't set X-Opal without a CORS preflight we never answer,
        # and the Host check stops DNS-rebinding tricks. This matters because /run executes commands.
        if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}") or self.headers.get("X-Opal") != "1":
            return self.send_error(403)
        size = int(self.headers.get("Content-Length", 0))
        if size > 50_000_000:
            return self.send_error(413)
        if self.path == "/run":
            return self.run_command(json.loads(self.rfile.read(size)))
        if self.path.startswith("/image/"):
            return self.image(self.path[len("/image"):], json.loads(self.rfile.read(size) or b"{}"))
        if self.path.startswith("/video/"):
            return self.video(self.path[len("/video"):], json.loads(self.rfile.read(size) or b"{}"))
        if self.path.startswith("/3d/"):
            return self.model3d(self.path[len("/3d"):], json.loads(self.rfile.read(size) or b"{}"))
        if self.path.startswith("/tts/"):
            return self.tts(self.path[len("/tts"):], json.loads(self.rfile.read(size) or b"{}"))
        if self.path.startswith("/music/"):
            return self.music(self.path[len("/music"):], json.loads(self.rfile.read(size) or b"{}"))
        if self.path.startswith("/worlds/"):
            return self.worlds(self.path[len("/worlds"):], json.loads(self.rfile.read(size) or b"{}"))
        if self.path != "/chat":
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        with gpu:                                            # one generation at a time on the GPU
            try:
                for kind, value in chat(json.loads(self.rfile.read(size))):
                    self.wfile.write((json.dumps({"t": kind, "v": value}) + "\n").encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass                                         # browser pressed stop / closed the tab
            except Exception as e:
                self.wfile.write((json.dumps({"t": "error", "v": str(e)}) + "\n").encode())

    def studio(self, kind, path, req, actions, title, allow_cpu=False, check_setup=False):
        try:
            if path == "/open":
                if CPU and not allow_cpu:
                    out = {"error": f"{title} needs the graphics card, which training is using. Reopen Opal and choose the graphics card."}
                elif check_setup and kind == "image" and not image_ready():
                    out = {"setup": True, "gb": IMAGE_GB}
                else:
                    with gpu:
                        start_image(kind)
                    out = {"ok": True}
            elif path == "/status":
                out = ask_image("/health", kind=kind)
            elif path in actions:
                with gpu:
                    out = ask_image(path, req, kind=kind)
            elif path == "/close":
                with gpu:
                    if image["kind"] == kind:
                        stop_image()
                out = {"ok": True}
            else:
                return self.send_error(404)
        except ValueError as e:
            out = {"error": str(e)}
        self.send(json.dumps(out).encode(), "application/json")

    def image(self, path, req):
        """/image/open, /status, /draw, /upscale, /close: the Image page."""
        if path == "/install":                               # first use: streams progress like a chat reply
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            if not load.acquire(blocking=False):
                return self.wfile.write(b'{"t": "error", "v": "Opal is already downloading something. Try again when it finishes."}\n')
            try:
                for kind, value in image_setup():
                    self.wfile.write((json.dumps({"t": kind, "v": value}) + "\n").encode()); self.wfile.flush()
                self.wfile.write(b'{"t": "done", "v": ""}\n')
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as e:
                self.wfile.write((json.dumps({"t": "error", "v": str(e)}) + "\n").encode())
            finally:
                load.release()
            return
        m = req.get("model")
        kind = "image" if m == "opal" else "image_flash" if m == "flash" else "image_power"
        self.studio(kind, path, req, ("/draw", "/upscale"), "Opal Image", check_setup=True)

    def video(self, path, req):
        """/video/open, /status, /make, /edit, /close: the Video page."""
        kind = "video" if req.get("model") == "opal" else "video_power"
        self.studio(kind, path, req, ("/make", "/edit"), "Opal Video")

    def model3d(self, path, req):
        """/3d/open, /status, /make, /close: the 3D page."""
        kind = "model3d" if req.get("model") == "opal" else "model3d_power"
        self.studio(kind, path, req, ("/make",), "Opal 3D")

    def tts(self, path, req):
        """/tts/open, /status, /voices, /speak, /close: the TTS page."""
        kind = "tts" if req.get("model") == "opal" else "tts_power"
        self.studio(kind, path, req, ("/voices", "/speak"), "Opal TTS", allow_cpu=(kind == "tts"))

    def music(self, path, req):
        """/music/open, /status, /make, /close: the Music page."""
        kind = "music" if req.get("model") == "opal" else "music_power"
        self.studio(kind, path, req, ("/make",), "Opal Music")

    def worlds(self, path, req):
        """/worlds/open, /status, /start, /stop, /pause, /control, /fg, /record, /snapshot, /stats, /close."""
        self.studio(
            "worlds",
            path,
            req,
            ("/start", "/stop", "/pause", "/control", "/fg", "/record", "/snapshot", "/stats"),
            "Opal Worlds",
        )

    def run_command(self, req):
        """Opal Code: runs one command the user clicked Run on, inside their chosen folder."""
        cmd, cwd = str(req.get("cmd", "")), str(req.get("cwd", ""))
        if not cmd.strip() or len(cmd) > 10_000 or not os.path.isdir(cwd):
            out = {"output": "Not run: the command is empty or too long, or the project folder doesn't exist.", "code": -1}
        else:
            print(f"[Opal Code] running in {cwd}: {cmd}")
            shell = ["powershell", "-NoProfile", "-Command", cmd] if os.name == "nt" else ["bash", "-c", cmd]
            try:
                p = subprocess.run(shell, cwd=cwd, capture_output=True, text=True, timeout=120, errors="replace")
                out = {"output": (p.stdout + p.stderr)[-20_000:], "code": p.returncode}
            except subprocess.TimeoutExpired:
                out = {"output": "Stopped after 2 minutes.", "code": -1}
        body = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"Opal is ready at http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
