"""Zero-dependency Windows GPU, VRAM, and system RAM detection for Opal and Opal Setup.exe."""
import ctypes
import json
import os
import subprocess
import sys


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def system_ram_gb() -> float:
    try:
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return round(ms.ullTotalPhys / (1024 ** 3), 1)
    except Exception:
        pass
    return 0.0


def _detect_gpu():
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    # 1. Exact NVIDIA GPU name & VRAM via nvidia-smi (handles >4 GB VRAM accurately; WMI caps AdapterRAM at 4 GB)
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, creationflags=flags,
        )
        if r.returncode == 0 and r.stdout.strip():
            best_name, best_mib = "", 0.0
            for line in r.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        mib = float(parts[1])
                    except ValueError:
                        mib = 0.0
                    if mib >= best_mib:
                        best_name, best_mib = parts[0], mib
            if best_name:
                return best_name, round(best_mib / 1024.0, 1), True
    except Exception:
        pass

    # 2. Fallback via WMI / CIM for AMD, Intel, or virtual display adapters
    try:
        ps = (
            "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | "
            "ConvertTo-Json -Compress"
        )
        r = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True, text=True, timeout=6, creationflags=flags,
        )
        if r.returncode == 0 and r.stdout.strip():
            data = json.loads(r.stdout)
            if isinstance(data, dict):
                data = [data]
            best_name, best_bytes = "", 0
            for item in data or []:
                nm = str(item.get("Name") or "").strip()
                if not nm or "Basic Display" in nm or "Remote" in nm:
                    continue
                ram_b = int(item.get("AdapterRAM") or 0)
                if ram_b >= best_bytes:
                    best_name, best_bytes = nm, ram_b
            if best_name:
                return best_name, round(best_bytes / (1024 ** 3), 1), ("nvidia" in best_name.lower())
    except Exception:
        pass

    return "CPU Only (No Dedicated GPU Detected)", 0.0, False


def detect() -> dict:
    ram_gb = system_ram_gb()
    gpu_name, vram_gb, nvidia = _detect_gpu()

    if nvidia and vram_gb >= 7.5:
        tier = "8gb+"
    elif nvidia and vram_gb >= 5.5:
        tier = "6gb"
    elif nvidia and vram_gb >= 3.5:
        tier = "4gb"
    else:
        tier = "cpu"

    has_8gb = nvidia and vram_gb >= 7.5
    has_6gb = nvidia and vram_gb >= 5.5
    has_4gb = nvidia and vram_gb >= 3.5

    if tier == "8gb+":
        summary = f"Full suite supported — {gpu_name} ({vram_gb:.1f} GB VRAM) + {ram_gb:.1f} GB RAM."
    elif tier == "6gb":
        summary = f"Chat, Image & Light TTS run on your GPU ({vram_gb:.1f} GB VRAM). Video, Worlds & 3D need 8 GB+ VRAM."
    elif tier == "4gb":
        summary = f"Light Chat & TTS run on your GPU ({vram_gb:.1f} GB VRAM). Larger models need 6-8 GB+ VRAM."
    else:
        summary = f"CPU mode ready ({ram_gb:.1f} GB RAM) — Chat (Nano / Flash Super) & TTS 1 work with no dedicated NVIDIA GPU."

    studios = [
        {
            "id": "chat",
            "name": "Chat & Code (All Models)",
            "status": "gpu" if has_6gb else ("gpu" if has_4gb else "cpu"),
            "badge": "Runs on GPU" if has_4gb else "Runs on CPU",
            "detail": (
                "Opal 1, Flash, Nano & Power 1 (27B)" if has_8gb
                else "Opal 1, Flash & Nano on GPU" if has_4gb
                else "Opal Nano 1 & Flash Super 1 on CPU (works on any PC)"
            ),
            "selectable": False,
            "recommended": True,
            "auto": True,
            "license": "Apache 2.0",
        },
        {
            "id": "tts",
            "name": "Opal TTS 1 (Kokoro-82M)",
            "status": "gpu" if has_4gb else "cpu",
            "badge": "Runs on GPU" if has_4gb else "Runs on CPU",
            "detail": "~0.5 GB VRAM or fast CPU speech synthesis",
            "selectable": True,
            "recommended": True,
            "auto": False,
            "license": "Apache 2.0",
        },
        {
            "id": "image",
            "name": "Opal Image (FLUX.2 [klein] 4B)",
            "status": "gpu" if has_6gb else "limited",
            "badge": "Runs on GPU" if has_6gb else "Needs 6 GB+ NVIDIA",
            "detail": "~4.8 GB VRAM (auto-downloads on first Draw)",
            "selectable": False,
            "recommended": has_6gb,
            "auto": True,
            "license": "Apache 2.0",
        },
        {
            "id": "image-flash",
            "name": "Opal Image Flash (Bonsai 2-bit)",
            "status": "gpu" if has_6gb else "limited",
            "badge": "Runs on GPU" if has_6gb else "Needs 6 GB+ NVIDIA",
            "detail": "~4.6 GB VRAM · 2-bit ternary FLUX.2",
            "selectable": True,
            "recommended": False,
            "auto": False,
            "license": "Apache 2.0",
        },
        {
            "id": "image-power",
            "name": "Opal Image Power (Qwen-Image-2512)",
            "status": "gpu" if has_6gb else "limited",
            "badge": "Runs on GPU" if has_6gb else "Needs 6 GB+ NVIDIA",
            "detail": "~5.6 GB VRAM · Q2_K_M + CPU DGL encoder",
            "selectable": True,
            "recommended": False,
            "auto": False,
            "license": "Apache 2.0",
        },
        {
            "id": "worlds",
            "name": "Opal Worlds (LingBot-World 2.0 1.3B)",
            "status": "gpu" if has_8gb else "limited",
            "badge": "Runs on GPU" if has_8gb else f"Needs 8 GB NVIDIA (you have {vram_gb:.1f} GB)",
            "detail": "~2.9 GB resident / 6.0 GB peak · 6-DOF open worlds (CC BY-NC-SA 4.0)",
            "selectable": has_8gb,
            "recommended": False,
            "auto": False,
            "license": "CC BY-NC-SA 4.0",
        },
        {
            "id": "video",
            "name": "Opal Video (Wan 2.2 TI2V-5B + Edit)",
            "status": "gpu" if has_8gb else "limited",
            "badge": "Runs on GPU" if has_8gb else f"Needs 8 GB NVIDIA (you have {vram_gb:.1f} GB)",
            "detail": "~6.0 GB VRAM · 1080p video + SAM 2.1 object editing",
            "selectable": has_8gb,
            "recommended": False,
            "auto": False,
            "license": "Apache 2.0",
        },
        {
            "id": "video-power",
            "name": "Opal Video Power (LTX-2.5 22B + Audio)",
            "status": "gpu" if has_8gb else "limited",
            "badge": "Runs on GPU" if has_8gb else f"Needs 8 GB NVIDIA (you have {vram_gb:.1f} GB)",
            "detail": "~6.5 GB VRAM · 1080p/24fps + stereo audio (LTX-2.x Community)",
            "selectable": has_8gb,
            "recommended": False,
            "auto": False,
            "license": "LTX-2.x",
        },
        {
            "id": "3d",
            "name": "Opal 3D & Power (TRELLIS.2-4B)",
            "status": "gpu" if has_8gb else "limited",
            "badge": "Runs on GPU" if has_8gb else f"Needs 8 GB NVIDIA (you have {vram_gb:.1f} GB)",
            "detail": "~6.2-7.4 GB VRAM · PBR textured .glb meshes (DINOv3 requires HF login)",
            "selectable": has_8gb,
            "recommended": False,
            "auto": False,
            "license": "MIT + DINOv3",
        },
        {
            "id": "tts-power",
            "name": "Opal TTS 1 Power (Qwen3-TTS 1.7B)",
            "status": "gpu" if has_8gb else "limited",
            "badge": "Runs on GPU" if has_8gb else f"Needs 8 GB NVIDIA (you have {vram_gb:.1f} GB)",
            "detail": "~6.0 GB VRAM · Custom voices & zero-shot voice cloning",
            "selectable": has_8gb,
            "recommended": False,
            "auto": False,
            "license": "Apache 2.0",
        },
        {
            "id": "music",
            "name": "Opal 1 Music (ACE-Step 3.5B)",
            "status": "gpu" if has_8gb else "limited",
            "badge": "Runs on GPU" if has_8gb else f"Needs 8 GB NVIDIA (you have {vram_gb:.1f} GB)",
            "detail": "~6.0 GB VRAM (CPU-offloaded)",
            "selectable": has_8gb,
            "recommended": False,
            "auto": False,
            "license": "Apache 2.0",
        },
        {
            "id": "music-power",
            "name": "Opal 1 Music Power (ACE-Step 1.5)",
            "status": "gpu" if has_8gb else "limited",
            "badge": "Runs on GPU" if has_8gb else f"Needs 8 GB NVIDIA (you have {vram_gb:.1f} GB)",
            "detail": "~6.2 GB VRAM (CPU-offloaded · 8-step turbo)",
            "selectable": has_8gb,
            "recommended": False,
            "auto": False,
            "license": "MIT",
        },
    ]

    return {
        "ram_gb": ram_gb,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "nvidia": nvidia,
        "tier": tier,
        "summary": summary,
        "studios": studios,
    }


if __name__ == "__main__":
    print(json.dumps(detect(), indent=2))
