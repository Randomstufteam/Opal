"""Opal TTS 1 Power engine: Qwen3-TTS-12Hz-1.7B (Alibaba Cloud Qwen team, Apache 2.0)
running locally in tools/qwen-tts/.venv using PyTorch SDPA in bfloat16 (no flash-attn build).
Supports CustomVoice preset speakers with natural-language style instructions AND Base zero-shot
voice cloning from a short reference audio clip. Swaps between checkpoints cleanly so peak VRAM
always stays <= 6.5 GB inside an 8 GB GPU.
Localhost only, port 8099. Keeps checkpoints/PAUSE fresh while running so training steps aside.
Speech audio is saved as WAV in the user's Music\\Opal TTS folder."""
import base64, gc, json, os, random, subprocess, tempfile, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from opal.progress import PAUSE, training

PORT = 8099
CUSTOM_DIR = os.path.abspath("models/qwen3-tts-1.7b-customvoice")
BASE_DIR = os.path.abspath("models/qwen3-tts-1.7b-base")
OUT = Path(os.environ.get("USERPROFILE", ".")) / "Music" / "Opal TTS"

state = {"status": "starting", "msg": "Starting Opal TTS 1 Power..."}
M = {"kind": None, "model": None, "speakers": [], "languages": []}
gpu = threading.Lock()


def keep_pause():
    while True:
        open(PAUSE, "a").close(); os.utime(PAUSE); time.sleep(20)


def _load_variant(kind):
    import torch
    from qwen_tts import Qwen3TTSModel
    if M["kind"] == kind and M["model"] is not None:
        return M["model"]
    if M["model"] is not None:
        state["msg"] = "Switching Qwen3-TTS model..."
        del M["model"]
        M["model"] = None
        M["kind"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    path = CUSTOM_DIR if kind == "custom" else BASE_DIR
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Missing Qwen3-TTS model folder: {path}")
    state["msg"] = "Loading Opal TTS 1 Power (Qwen3-TTS 1.7B)..."
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = Qwen3TTSModel.from_pretrained(path, device_map=device_map, dtype=dtype, attn_implementation="sdpa")
    M["model"] = model
    M["kind"] = kind
    if kind == "custom":
        try:
            M["speakers"] = list(model.get_supported_speakers())
        except Exception:
            M["speakers"] = ["Ryan", "Aiden", "Vivian", "Serena", "Dylan", "Eric", "Uncle_Fu", "Ono_Anna", "Sohee"]
        try:
            M["languages"] = ["Auto"] + [l for l in model.get_supported_languages() if str(l).lower() != "auto"]
        except Exception:
            M["languages"] = ["Auto", "English", "Chinese", "Japanese", "Korean", "German", "French", "Russian", "Portuguese", "Spanish", "Italian"]
    return model


def load():
    try:
        os.makedirs("checkpoints", exist_ok=True)
        threading.Thread(target=keep_pause, daemon=True).start()
        while training():
            state["msg"] = "Pausing training to free the graphics card..."
            time.sleep(2)
        _load_variant("custom")
        state.update(status="ok", msg="Ready")
    except Exception as e:
        state.update(status="error", msg=f"Opal TTS 1 Power couldn't load: {e}")
        raise


def _decode_ref_audio(data_url):
    import imageio_ffmpeg, numpy as np, soundfile as sf
    _, raw = data_url.split(",", 1) if "," in data_url else ("", data_url)
    raw_bytes = base64.b64decode(raw, validate=True)
    if len(raw_bytes) > 15_000_000:
        raise ValueError("Reference audio must be under 15 MB")
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tf.write(raw_bytes)
        src_path = tf.name
    wav_path = src_path + ".wav"
    try:
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        res = subprocess.run(
            [ff, "-y", "-i", src_path, "-ac", "1", "-ar", "24000", "-acodec", "pcm_s16le", wav_path],
            capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0 or not os.path.exists(wav_path):
            raise ValueError("Could not decode reference audio; try a WAV or MP3 file")
        data, sr = sf.read(wav_path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if len(data) < sr * 1:
            raise ValueError("Reference audio must be at least 1 second long")
        if len(data) > sr * 30:
            data = data[:sr * 30]
        return data, sr
    finally:
        for p in (src_path, wav_path):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def speak(req):
    import numpy as np, soundfile as sf, torch
    text = str(req.get("text", "")).strip()[:5000]
    if not text:
        raise ValueError("Enter some text to speak first")
    mode = str(req.get("mode", "custom")).lower()
    language = str(req.get("language") or "Auto").strip()
    t0 = time.time()

    if mode == "clone":
        ref_b64 = req.get("ref_audio")
        if not ref_b64:
            raise ValueError("Upload a 3-15 second reference voice clip first")
        ref_wav, ref_sr = _decode_ref_audio(ref_b64)
        ref_text = str(req.get("ref_text", "")).strip()[:1000]
        model = _load_variant("base")
        state["msg"] = "Cloning voice and synthesizing speech..."
        with torch.no_grad():
            wavs, sr = model.generate_voice_clone(
                text=text,
                language=language,
                ref_audio=(ref_wav, ref_sr),
                ref_text=ref_text if ref_text else None,
                x_vector_only_mode=not bool(ref_text),
            )
        voice_label = "Cloned voice"
    else:
        speaker = str(req.get("voice") or "Ryan").strip()
        instruct = str(req.get("instruct", "")).strip()[:500]
        model = _load_variant("custom")
        if M["speakers"] and speaker not in M["speakers"]:
            speaker = M["speakers"][0]
        state["msg"] = f"Synthesizing with {speaker}..."
        kwargs = {"text": text, "language": language, "speaker": speaker}
        if instruct:
            kwargs["instruct"] = instruct
        with torch.no_grad():
            wavs, sr = model.generate_custom_voice(**kwargs)
        voice_label = speaker

    audio = np.asarray(wavs[0], dtype=np.float32).squeeze()
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"opal_tts_power_{time.strftime('%Y%m%d_%H%M%S')}_{random.randrange(10000, 99999)}.wav"
    sf.write(str(OUT / name), audio, int(sr))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dur = round(len(audio) / float(sr), 2)
    state["msg"] = "Ready"
    return {
        "file": name,
        "seconds": round(time.time() - t0, 2),
        "duration": dur,
        "voice": voice_label,
        "sample_rate": int(sr),
        "model": "power",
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
            self.reply({**state, "voices": M["speakers"], "languages": M["languages"]})
        elif self.path == "/voices":
            self.reply({"voices": M["speakers"], "languages": M["languages"]})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.headers.get("Host") != f"127.0.0.1:{PORT}":
            return self.send_error(403)
        if self.path == "/voices":
            return self.reply({"voices": M["speakers"], "languages": M["languages"]})
        if self.path != "/speak":
            return self.send_error(404)
        if state["status"] != "ok":
            return self.reply({"error": state["msg"]}, 503)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if size > 25_000_000:
                return self.reply({"error": "Request too large (max 25 MB)"}, 413)
            req = json.loads(self.rfile.read(size or 0) or b"{}")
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
    print(f"Opal TTS 1 Power engine on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
