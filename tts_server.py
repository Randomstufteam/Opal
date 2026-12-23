"""Opal TTS 1 engine: Kokoro-82M v1.0 (hexgrad, Apache 2.0) with Misaki English G2P (Apache 2.0,
run without GPL phonemizer/espeak-ng). Runs on GPU (~0.5 GB VRAM) or CPU fallback.
Localhost only, port 8098. Keeps checkpoints/PAUSE fresh while running on GPU.
Speech audio is saved as 24 kHz mono WAV in the user's Music\\Opal TTS folder."""
import json, os, random, re, sys, threading, time, types, wave
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from opal.progress import PAUSE, training

PORT = 8098
MODEL_DIR = Path("models/kokoro-82m")
CONFIG_PATH = MODEL_DIR / "config.json"
WEIGHTS_PATH = MODEL_DIR / "kokoro-v1_0.pth"
VOICES_DIR = MODEL_DIR / "voices"
OUT = Path(os.environ.get("USERPROFILE", ".")) / "Music" / "Opal TTS"
CPU = os.environ.get("OPAL_CPU") == "1"
SAMPLE_RATE = 24000

state = {"status": "starting", "msg": "Starting Opal TTS 1..."}
M = {}
gpu = threading.Lock()


def keep_pause():
    while True:
        open(PAUSE, "a").close(); os.utime(PAUSE); time.sleep(20)


def available_voices():
    """Return all built-in English voices present in models/kokoro-82m/voices/."""
    if not VOICES_DIR.is_dir():
        return []
    groups = {"af": "American Female", "am": "American Male", "bf": "British Female", "bm": "British Male"}
    out = []
    for p in sorted(VOICES_DIR.glob("*.pt")):
        vid = p.stem
        prefix = vid[:2]
        if prefix not in groups:
            continue
        pretty = vid[3:].replace("_", " ").title()
        out.append({"id": vid, "name": f"{pretty} ({groups[prefix]})", "group": groups[prefix], "lang": "British" if prefix.startswith("b") else "American"})
    return out


def load():
    try:
        os.makedirs("checkpoints", exist_ok=True)
        if not CPU:
            threading.Thread(target=keep_pause, daemon=True).start()
            while training():
                state["msg"] = "Pausing training to free the graphics card..."
                time.sleep(2)
        for p in (CONFIG_PATH, WEIGHTS_PATH):
            if not p.exists():
                raise FileNotFoundError(f"Missing required Kokoro-82M file: {p}")

        state["msg"] = "Loading Opal TTS 1 (Kokoro-82M)..."
        # Avoid importing GPL phonemizer/espeak-ng via misaki.espeak
        sys.modules.setdefault("misaki.espeak", types.SimpleNamespace(
            EspeakFallback=lambda **kw: (_ for _ in ()).throw(RuntimeError("espeak disabled"))
        ))
        import torch
        from kokoro.model import KModel
        from misaki import en

        device = "cpu" if CPU or not torch.cuda.is_available() else "cuda"
        M["device"] = device
        M["model"] = KModel(config=str(CONFIG_PATH), model=str(WEIGHTS_PATH)).to(device).eval()
        M["g2p_us"] = en.G2P(trf=False, british=False, fallback=None, unk="")
        M["g2p_uk"] = en.G2P(trf=False, british=True, fallback=None, unk="")
        M["voice_packs"] = {}
        M["voices"] = available_voices()
        state.update(status="ok", msg="Ready")
    except Exception as e:
        state.update(status="error", msg=f"Opal TTS 1 couldn't load: {e}")
        raise


def split_chunks(text, max_chars=280):
    """Split text on paragraph and sentence boundaries into chunks suitable for Kokoro's 510-token limit."""
    parts = []
    for para in re.split(r"\n+", text.strip()):
        para = para.strip()
        if not para:
            continue
        sents = re.split(r"(?<=[.!?])\s+", para)
        cur = ""
        for s in sents:
            s = s.strip()
            if not s:
                continue
            if len(cur) + len(s) + 1 <= max_chars:
                cur = f"{cur} {s}".strip()
            else:
                if cur:
                    parts.append(cur)
                while len(s) > max_chars:
                    cut = s.rfind(" ", 0, max_chars)
                    cut = cut if cut > 40 else max_chars
                    parts.append(s[:cut].strip())
                    s = s[cut:].strip()
                cur = s
        if cur:
            parts.append(cur)
    return parts or [text.strip()]


def load_voice_pack(voice_id):
    import torch
    if voice_id not in M["voice_packs"]:
        p = VOICES_DIR / f"{voice_id}.pt"
        if not p.exists():
            raise ValueError(f"Unknown voice: {voice_id}")
        M["voice_packs"][voice_id] = torch.load(p, weights_only=True)
    return M["voice_packs"][voice_id]


def speak(req):
    import numpy as np, torch
    text = str(req.get("text", "")).strip()[:5000]
    if not text:
        raise ValueError("Enter some text to speak first")
    voice_id = str(req.get("voice") or "af_heart").strip()
    if not re.fullmatch(r"[ab][fm]_[a-z0-9_]{1,40}", voice_id):
        raise ValueError("Invalid voice selection")
    speed = float(req.get("speed", 1.0))
    speed = max(0.5, min(2.0, speed))

    t0 = time.time()
    model = M["model"]
    device = M["device"]
    pack = load_voice_pack(voice_id)
    g2p = M["g2p_uk"] if voice_id.startswith("b") else M["g2p_us"]

    chunks = split_chunks(text)
    audio_segments = []
    pause = np.zeros(int(SAMPLE_RATE * 0.12), dtype=np.float32)

    with torch.no_grad():
        for idx, chunk in enumerate(chunks, 1):
            state["msg"] = f"Speaking part {idx} of {len(chunks)}..."
            phonemes, _ = g2p(chunk)
            if not phonemes:
                continue
            # Filter to model vocabulary and split into <= 460-phoneme slices so input_ids <= 510
            phonemes = "".join(c for c in phonemes if c in model.vocab).strip()
            if not phonemes:
                continue
            for start in range(0, len(phonemes), 460):
                sub = phonemes[start:start + 460].strip()
                if not sub:
                    continue
                ref_s = pack[min(len(sub) - 1, len(pack) - 1)]
                wav = model(sub, ref_s.to(device), speed).squeeze().detach().cpu().float().numpy()
                audio_segments.append(wav)
            if idx < len(chunks):
                audio_segments.append(pause)

    if not audio_segments:
        raise ValueError("Couldn't pronounce that text; try standard letters or punctuation.")

    full = np.concatenate(audio_segments)
    peak = float(np.max(np.abs(full))) if len(full) else 0.0
    if peak > 0.99:
        full = full * (0.98 / peak)
    pcm16 = np.clip(np.rint(full * 32767.0), -32768, 32767).astype(np.int16)

    OUT.mkdir(parents=True, exist_ok=True)
    name = f"opal_tts_{time.strftime('%Y%m%d_%H%M%S')}_{random.randrange(10000, 99999)}.wav"
    with wave.open(str(OUT / name), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm16.tobytes())

    dur = round(len(pcm16) / SAMPLE_RATE, 2)
    state["msg"] = "Ready"
    return {
        "file": name,
        "seconds": round(time.time() - t0, 2),
        "duration": dur,
        "voice": voice_id,
        "sample_rate": SAMPLE_RATE,
        "model": "opal",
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
            self.reply({**state, "voices": M.get("voices", [])})
        elif self.path == "/voices":
            self.reply({"voices": M.get("voices", [])})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.headers.get("Host") != f"127.0.0.1:{PORT}":
            return self.send_error(403)
        if self.path == "/voices":
            return self.reply({"voices": M.get("voices", [])})
        if self.path != "/speak":
            return self.send_error(404)
        if state["status"] != "ok":
            return self.reply({"error": state["msg"]}, 503)
        try:
            req = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 100_000)))
            with gpu:
                self.reply(speak(req))
        except ValueError as e:
            state["msg"] = "Ready"
            self.reply({"error": str(e)}, 400)
        except Exception as e:
            state["msg"] = "Ready"
            self.reply({"error": f"Something went wrong: {e}"}, 500)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=load, daemon=True).start()
    print(f"Opal TTS 1 engine on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
