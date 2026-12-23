"""Builds Opal.exe (the app) and "Opal Setup.exe" (its installer, with Opal.exe packed inside) using PyInstaller.
Run after changing opal_app.py, installer.py or ui/installer.html:   .venv\\Scripts\\python build_app.py
Opal Setup.exe also carries llama-server, the studio UI pages, hardware detection, and GUI model installer."""
import os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT, WORK = ROOT / "build" / "dist", ROOT / "build" / "work"


EXCLUDES = [
    x for mod in ("torch", "torchvision", "torchaudio", "transformers", "diffusers",
                  "torchao", "scipy", "cv2", "sympy", "triton", "accelerate")
    for x in ("--exclude-module", mod)
]


def pyinstaller(script, name, *extra):
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--windowed", "--name", name,
                    "--icon", str(ROOT / "ui" / "opal.ico"), "--distpath", str(OUT), "--workpath", str(WORK),
                    "--specpath", str(WORK), *EXCLUDES, *extra, str(ROOT / script)], check=True)


pyinstaller(
    "opal_app.py", "Opal",
    "--add-data", f"{ROOT / 'server.py'};.",
    "--add-data", f"{ROOT / 'opal' / 'web.py'};opal",
    "--add-data", f"{ROOT / 'opal' / 'hardware.py'};opal",
)
# what a PC without the project folder needs next to Opal.exe: llama-server and its DLLs (no other llama tools),
# the studio UI pages, hardware detector, model downloader, and license notices.
PAYLOAD = ROOT / "build" / "payload"
(PAYLOAD / "ui").mkdir(parents=True, exist_ok=True)
(PAYLOAD / "tools").mkdir(parents=True, exist_ok=True)
for engine in ("llama.cpp", "llama.cpp-prism"):             # stock llama.cpp, and PrismML's fork for Opal Power 1
    (PAYLOAD / "tools" / engine).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "tools" / engine).iterdir():
        if f.name == "llama-server.exe" or f.name.startswith("LICENSE") or (f.suffix == ".dll" and (not f.stem.endswith("-impl") or f.stem == "llama-server-impl")):
            shutil.copy2(f, PAYLOAD / "tools" / engine / f.name)
for f in ("index.html", "image.html", "video.html", "worlds.html", "3d.html", "tts.html", "music.html", "opal.png", "opal.ico"):
    if (ROOT / "ui" / f).exists():
        shutil.copy2(ROOT / "ui" / f, PAYLOAD / "ui" / f)
if (ROOT / "ui" / "vendor").is_dir():
    shutil.copytree(ROOT / "ui" / "vendor", PAYLOAD / "ui" / "vendor", dirs_exist_ok=True)
for f in ("LICENSE-Qwen", "LICENSE-LTX-2.x", "LICENSE-TAEHV", "LICENSE-sd.cpp",
          "LICENSE-TRELLIS.2", "LICENSE-DINOv3",
          "LICENSE-ACE-Step-1.5", "LICENSE-Three.js",
          "LICENSE-LingBot-World", "LICENSE-Real-ESRGAN.txt", "NOTICE"):
    if (ROOT / f).exists():
        shutil.copy2(ROOT / f, PAYLOAD / f)

for srv in ("image_server.py", "image_flash_server.py", "image_power_server.py",
            "video_server.py", "video_power_server.py", "worlds_server.py",
            "model3d_server.py", "model3d_power_server.py",
            "tts_server.py", "tts_power_server.py",
            "music_server.py", "music_power_server.py", "download_models.py"):
    if (ROOT / srv).exists():
        shutil.copy2(ROOT / srv, PAYLOAD / srv)

(PAYLOAD / "opal").mkdir(exist_ok=True)
for f in ("__init__.py", "hardware.py", "progress.py", "chunked_flux2.py", "merge_image.py",
          "plug.py", "concept_image.py", "trellis2_engine.py", "web.py", "winjob.py"):
    p = ROOT / "opal" / f
    if p.exists():
        shutil.copy2(p, PAYLOAD / "opal" / f)

for tf in ("__init__.py", "video_finish.py", "flashvsr_upscale.py"):
    p = ROOT / "tools" / tf
    if p.exists():
        shutil.copy2(p, PAYLOAD / "tools" / tf)

(PAYLOAD / "models").mkdir(exist_ok=True)                 # Opal Image's trained add-on, merged into klein on first use
shutil.copy2(ROOT / "models" / "opal-image-addon.safetensors", PAYLOAD / "models" / "opal-image-addon.safetensors")
shutil.copytree(Path(sys.base_prefix), PAYLOAD / "tools" / "python", dirs_exist_ok=True,
                ignore=lambda d, names: {n for n in names if n in ("site-packages", "test", "tests", "idlelib", "tkinter", "turtledemo",
                                                                  "Doc", "Tools", "include", "Scripts", "__pycache__", "tcl")})
pyinstaller(
    "installer.py", "Opal Setup",
    "--add-data", f"{ROOT / 'ui' / 'installer.html'};ui",
    "--add-data", f"{ROOT / 'ui' / 'opal.png'};ui",
    "--add-data", f"{ROOT / 'opal' / 'hardware.py'};opal",
    "--add-data", f"{ROOT / 'download_models.py'};.",
    "--add-data", f"{OUT / 'Opal.exe'};.",
    "--add-data", f"{PAYLOAD};payload",
)
shutil.copy2(OUT / "Opal Setup.exe", ROOT / "Opal Setup.exe")
installed = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Opal" / "Opal.exe"
if installed.exists():                                   # already installed: update it in place, no need to rerun setup
    try:
        shutil.copy2(OUT / "Opal.exe", installed)
        print(f"updated the installed app ({installed})")
    except PermissionError:
        print("Opal is open, so the installed app wasn't updated. Close it and run Opal Setup.exe.")
shutil.rmtree(ROOT / "build")
print(f"built {ROOT / 'Opal Setup.exe'} ({(ROOT / 'Opal Setup.exe').stat().st_size / 1e6:.0f} MB)")
