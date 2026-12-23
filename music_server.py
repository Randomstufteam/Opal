"""Opal 1 Music engine: ACE-Step v1 3.5B (ACE Studio & StepFun, Apache 2.0) running locally in
tools/ace-step/.venv with CPU offloading so it fits comfortably inside 8 GB VRAM.
Localhost only, port 8100. Keeps checkpoints/PAUSE fresh while running so training steps aside.
Generated stereo music is saved as WAV in the user's Music\\Opal folder."""
import gc, json, os, random, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, os.path.abspath("tools/ace-step"))
from opal.progress import PAUSE, training

PORT = 8100
CKPT_DIR = os.path.abspath("models/ace-step-3.5b")
OUT = Path(os.environ.get("USERPROFILE", ".")) / "Music" / "Opal"

state = {"status": "starting", "msg": "Starting Opal 1 Music..."}
M = {}
gpu = threading.Lock()


def keep_pause():
    while True:
        open(PAUSE, "a").close(); os.utime(PAUSE); time.sleep(20)


def load():
    try:
        os.makedirs("checkpoints", exist_ok=True)
        threading.Thread(target=keep_pause, daemon=True).start()
        while training():
            state["msg"] = "Pausing training to free the graphics card..."
            time.sleep(2)
        if not os.path.isdir(os.path.join(CKPT_DIR, "ace_step_transformer")):
            raise FileNotFoundError(f"Missing ACE-Step 3.5B checkpoints in {CKPT_DIR}")

        state["msg"] = "Loading Opal 1 Music (ACE-Step 3.5B)..."
        import soundfile as sf, torch, torchaudio
        from acestep.pipeline_ace_step import ACEStepPipeline

        # torchaudio 2.9+ routes .save() through torchcodec; save WAVs directly via soundfile
        def _sf_save(uri, src, sample_rate, **kw):
            arr = src.detach().cpu().float().numpy()
            if arr.ndim == 2:
                arr = arr.T
            sf.write(str(uri), arr, int(sample_rate))
        torchaudio.save = _sf_save

        pipe = ACEStepPipeline(
            checkpoint_dir=CKPT_DIR,
            dtype="bfloat16",
            cpu_offload=True,
            torch_compile=False,
            overlapped_decode=True,
        )
        pipe.load_checkpoint(CKPT_DIR)
        M["pipe"] = pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        state.update(status="ok", msg="Ready")
    except Exception as e:
        state.update(status="error", msg=f"Opal 1 Music couldn't load: {e}")
        raise


def make(req):
    import torch
    prompt = str(req.get("prompt", "")).strip()[:1000]
    if not prompt:
        raise ValueError("Describe the style, genre, or mood of the music first")
    instrumental = bool(req.get("instrumental", False))
    lyrics = "[instrumental]" if instrumental else (str(req.get("lyrics", "")).strip()[:4000] or "[instrumental]")
    duration = float(req.get("duration", 30))
    if not 10 <= duration <= 240:
        raise ValueError("Duration must be between 10 and 240 seconds")
    steps = int(req.get("steps", 27))
    steps = max(10, min(80, steps))
    guidance = float(req.get("guidance", 15.0))
    seed = int(req["seed"]) if str(req.get("seed", "")).strip().lstrip("-").isdigit() else random.randrange(2**31)

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"opal_music_{time.strftime('%Y%m%d_%H%M%S')}_{seed}.wav"
    out_path = str(OUT / name)
    json_sidecar = out_path.replace(".wav", "_input_params.json")

    state["msg"] = f"Composing {int(round(duration))}s track ({steps} steps)..."
    pipe = M["pipe"]
    pipe(
        format="wav",
        audio_duration=duration,
        prompt=prompt,
        lyrics=lyrics,
        infer_step=steps,
        guidance_scale=guidance,
        manual_seeds=[seed],
        save_path=out_path,
        batch_size=1,
    )
    if os.path.exists(json_sidecar):
        try:
            os.remove(json_sidecar)
        except OSError:
            pass
    if not os.path.exists(out_path):
        raise RuntimeError("ACE-Step did not produce an audio file")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    state["msg"] = "Ready"
    return {
        "file": name,
        "seconds": round(time.time() - t0, 1),
        "duration": round(duration, 1),
        "seed": seed,
        "steps": steps,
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
        self.reply(state) if self.path == "/health" else self.send_error(404)

    def do_POST(self):
        if self.headers.get("Host") != f"127.0.0.1:{PORT}":
            return self.send_error(403)
        if self.path != "/make":
            return self.send_error(404)
        if state["status"] != "ok":
            return self.reply({"error": state["msg"]}, 503)
        try:
            req = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 100_000)))
            with gpu:
                self.reply(make(req))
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
    print(f"Opal 1 Music engine on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
