"""Opal 1 Music Power engine: ACE-Step 1.5 (ACE Studio & StepFun, MIT License) running locally in
tools/ace-step-1.5/.venv using acestep-v15-turbo (8-step DiT) + acestep-5Hz-lm-0.6B (PyTorch
backend, CPU-offloaded) so peak VRAM stays inside 8 GB.
Localhost only, port 8101. Keeps checkpoints/PAUSE fresh while running so training steps aside.
Generated stereo music is saved as WAV in the user's Music\\Opal folder."""
import gc, json, os, random, shutil, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from opal.progress import PAUSE, training

CKPT_DIR = os.path.abspath("models/ace-step-1.5")
os.environ["ACESTEP_CHECKPOINTS_DIR"] = CKPT_DIR
os.environ["ACESTEP_PROJECT_ROOT"] = os.path.abspath("tools/ace-step-1.5")

PORT = 8101
OUT = Path(os.environ.get("USERPROFILE", ".")) / "Music" / "Opal"

state = {"status": "starting", "msg": "Starting Opal 1 Music Power..."}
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
        for sub in ("acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B", "acestep-5Hz-lm-0.6B"):
            if not os.path.isdir(os.path.join(CKPT_DIR, sub)):
                raise FileNotFoundError(f"Missing ACE-Step 1.5 component: {os.path.join(CKPT_DIR, sub)}")

        state["msg"] = "Loading Opal 1 Music Power (ACE-Step 1.5)..."
        import torch
        from acestep.handler import AceStepHandler
        from acestep.llm_inference import LLMHandler

        dit = AceStepHandler()
        msg, ok = dit.initialize_service(
            project_root=os.environ["ACESTEP_PROJECT_ROOT"],
            config_path="acestep-v15-turbo",
            device="cuda" if torch.cuda.is_available() else "cpu",
            offload_to_cpu=True,
            offload_dit_to_cpu=True,
        )
        if not ok:
            raise RuntimeError(f"ACE-Step 1.5 DiT failed: {msg}")

        llm = LLMHandler()
        lmsg, lok = llm.initialize(
            checkpoint_dir=CKPT_DIR,
            lm_model_path="acestep-5Hz-lm-0.6B",
            backend="pt",
            device="cuda" if torch.cuda.is_available() else "cpu",
            offload_to_cpu=True,
        )
        if not lok:
            raise RuntimeError(f"ACE-Step 1.5 0.6B LM failed: {lmsg}")

        M["dit"] = dit
        M["llm"] = llm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        state.update(status="ok", msg="Ready")
    except Exception as e:
        state.update(status="error", msg=f"Opal 1 Music Power couldn't load: {e}")
        raise


def make(req):
    import tempfile, torch
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    prompt = str(req.get("prompt", "")).strip()[:1000]
    if not prompt:
        raise ValueError("Describe the style, genre, or mood of the music first")
    instrumental = bool(req.get("instrumental", False))
    lyrics = "[Instrumental]" if instrumental else (str(req.get("lyrics", "")).strip()[:4000] or "[Instrumental]")
    duration = float(req.get("duration", 30))
    if not 10 <= duration <= 240:
        raise ValueError("Duration must be between 10 and 240 seconds")
    bpm_raw = str(req.get("bpm", "")).strip()
    bpm = int(bpm_raw) if bpm_raw.isdigit() and 30 <= int(bpm_raw) <= 300 else None
    keyscale = str(req.get("key", "")).strip()[:20]
    thinking = bool(req.get("thinking", True))
    seed = int(req["seed"]) if str(req.get("seed", "")).strip().lstrip("-").isdigit() else random.randrange(2**31)

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"opal_music_power_{time.strftime('%Y%m%d_%H%M%S')}_{seed}.wav"
    out_path = OUT / name

    state["msg"] = f"Composing {int(round(duration))}s track with ACE-Step 1.5..."
    params = GenerationParams(
        task_type="text2music",
        caption=prompt,
        lyrics=lyrics,
        instrumental=instrumental,
        bpm=bpm,
        keyscale=keyscale,
        duration=duration,
        inference_steps=8,
        guidance_scale=1.0,
        thinking=thinking,
        use_cot_metas=thinking,
        use_cot_caption=thinking,
        use_cot_language=thinking,
        seed=seed,
    )
    config = GenerationConfig(
        batch_size=1,
        use_random_seed=False,
        seeds=[seed],
        audio_format="wav",
    )

    with tempfile.TemporaryDirectory(prefix="opal_music15_") as td:
        res = generate_music(M["dit"], M["llm"], params=params, config=config, save_dir=td)
        if not res.success or not res.audios:
            raise RuntimeError(res.error or res.status_message or "ACE-Step 1.5 failed to generate audio")
        src_path = res.audios[0].get("path")
        if not src_path or not os.path.exists(src_path):
            raise RuntimeError("ACE-Step 1.5 did not write an output file")
        shutil.move(src_path, str(out_path))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    state["msg"] = "Ready"
    return {
        "file": name,
        "seconds": round(time.time() - t0, 1),
        "duration": round(duration, 1),
        "seed": seed,
        "bpm": bpm,
        "key": keyscale,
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
    print(f"Opal 1 Music Power engine on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
