"""Opal Video Power engine: Lightricks LTX-2.5 22B Distilled (LTX-2.x Community License Agreement;
see LICENSE-LTX-2.x and NOTICE) in 4 steps at native 360p (640x352) 12 fps with native synchronized
48 kHz stereo audio via stable-diffusion.cpp (MIT), using TAEHV taeltx2_3_wide (MIT, 57.6 MB — not
the built-in 1.45 GB video VAE), LTX-2.5 audio VAE + vocoder (348 MB), LTX-2.5 Gemma 4 12B text
encoder (Google DeepMind Apache 2.0 / Lightricks LTX-2.x, quantized to Q4_K_M by Rootport),
RTX Video Super Resolution (ULTRA -> 1080p), and NVIDIA Frame Generation (12 -> 24 fps).

Localhost only, port 8094. Keeps checkpoints/PAUSE fresh while running so training steps aside.
Videos are saved as H.264 + AAC MP4 in the user's Videos\\Opal folder with AI-generated provenance metadata."""
import atexit, base64, json, os, random, re, subprocess, tempfile, threading, time, urllib.error, urllib.request, wave
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from opal.progress import PAUSE, training
from opal.winjob import attach_kill_on_close

PORT = 8094
SD_PORT = 18094
SD_SERVER = os.path.join("tools", "sd.cpp", "sd-server.exe")
MODEL_DIR = os.path.join("models", "ltx-2.5")
DIT = os.path.join(MODEL_DIR, "distilled", "ltx-2.5-22b-distilled-UD-Q2_K_XL.gguf")
LLM = os.path.join(MODEL_DIR, "TextEncoder", "LTX-2.5-gemma4-12b-text-encoder-Q4_K_M.gguf")
TAE = os.path.join(MODEL_DIR, "taeltx2_3_wide.safetensors")
AUDIO_VAE = os.path.join(MODEL_DIR, "vae", "ltx-2.5-audio-vae-bf16.safetensors")
OUT = Path(os.environ.get("USERPROFILE", ".")) / "Videos" / "Opal"

W, H, FPS = 640, 352, 12
# Verified sweet spot for LTX-2.5 at 12 fps: 33 frames (~2.75 s) stays 100% prompt-faithful & sharp across seeds
# (65 frames at 12 fps exceeds LTX-2.5's 12 fps temporal stride and drifts off-prompt). Two 33-frame I2V-chained
# chunks produce 65 native frames (~5.4 s, 129 frames at 24 fps) per UI piece.
CHUNK_FRAMES = 33
CHUNKS_PER_PIECE = 2
MAX_PIECES = 12
# Verified 4-step distilled sigma subset retaining high-noise layout (0.9875) + structure (0.909375) + detail (0.725)
SIGMAS = [1.0, 0.9875, 0.909375, 0.725, 0.0]

state = {"status": "starting", "msg": "Starting Opal Video Power..."}
sd_proc = None
gpu = threading.Lock()


def keep_pause():
    while True:
        open(PAUSE, "a").close(); os.utime(PAUSE); time.sleep(20)


def stop_sd():
    global sd_proc
    if sd_proc is not None and sd_proc.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(sd_proc.pid)], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            sd_proc.wait(timeout=10)
        except Exception:
            pass
    sd_proc = None


atexit.register(stop_sd)


def sd_get(path, timeout=30):
    with urllib.request.urlopen(f"http://127.0.0.1:{SD_PORT}{path}", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def sd_post(path, payload, timeout=60):
    req = urllib.request.Request(
        f"http://127.0.0.1:{SD_PORT}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def start_sd():
    global sd_proc
    stop_sd()
    os.makedirs("checkpoints", exist_ok=True)
    log_path = os.path.join("checkpoints", "sd_video_power.log")
    cmd = [
        SD_SERVER,
        "--listen-ip", "127.0.0.1", "--listen-port", str(SD_PORT),
        "--model-dir", ".",
        "--diffusion-model", DIT,
        "--llm", LLM,
        "--tae", TAE,
        "--audio-vae", AUDIO_VAE,
        "--flash-attn", "on", "--sage-attn",
        "--params-backend", "diffusion=disk,te=disk,vae=cuda0",
        "--max-vram", "-0.2",
        "--conditioning-cache-size", "4",
    ]
    sd_proc = subprocess.Popen(
        cmd,
        stdout=open(log_path, "w", encoding="utf-8", errors="replace"),
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    attach_kill_on_close(sd_proc.pid)
    for _ in range(120):
        if sd_proc.poll() is not None:
            raise RuntimeError(f"sd-server exited early (code {sd_proc.returncode}); see {log_path}")
        try:
            sd_get("/sdcpp/v1/capabilities", timeout=2)
            return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(f"sd-server timed out starting; see {log_path}")


def load():
    try:
        os.makedirs("checkpoints", exist_ok=True)
        threading.Thread(target=keep_pause, daemon=True).start()
        while training():
            state["msg"] = "Pausing training to free the graphics card..."
            time.sleep(2)
        for p in (SD_SERVER, DIT, LLM, TAE, AUDIO_VAE):
            if not os.path.exists(p):
                raise FileNotFoundError(f"Missing required file: {p}")
        state["msg"] = "Starting Opal Video Power (LTX-2.5)..."
        start_sd()
        state.update(status="ok", msg="Ready")
    except Exception as e:
        state.update(status="error", msg=f"Opal Video Power couldn't load: {e}")
        raise


def split_dialogue_prompts(prompt, total_chunks):
    """Distributes quoted speech across chunks so multi-chunk videos finish a line naturally instead of repeating it.
    Prompts without quoted dialogue stay identical across chunks so sd-server's conditioning cache hits."""
    if total_chunks <= 1:
        return [prompt]
    quotes = list(re.finditer(r'"([^"]+)"', prompt))
    if len(quotes) != 1:
        return [prompt] * total_chunks
    m = quotes[0]
    speech = m.group(1).strip()
    words = speech.split()
    if len(words) < 4:
        return [prompt] * total_chunks

    # Prefer natural sentence/clause boundaries when available, else balanced word groups (keeping chunk 1 concise so
    # its last word finishes cleanly before the seam)
    max_spoken_chunks = min(total_chunks, max(1, (len(words) + 4) // 5))
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', speech) if s.strip()]
    if len(sents) == max_spoken_chunks and all(2 <= len(s.split()) <= 12 for s in sents):
        parts = sents
    else:
        parts = []
        idx = 0
        for c in range(max_spoken_chunks):
            rem_words = len(words) - idx
            rem_chunks = max_spoken_chunks - c
            take = max(1, rem_words // rem_chunks if c == 0 and rem_chunks > 1 else (rem_words + rem_chunks - 1) // rem_chunks)
            parts.append(" ".join(words[idx:idx + take]))
            idx += take

    prefix, suffix = prompt[:m.start()], prompt[m.end():]
    # Base scene prompt without the quoted line for any trailing chunks after dialogue finishes
    silent_prefix = re.sub(r'[^.!?\n]*\b(?:says?|speaks?|shouts?|whispers?|asks?|replies?|states?)\b[^.!?\n]*$', '', prefix, flags=re.IGNORECASE).strip()
    ambient_prompt = f"{silent_prefix} {suffix.strip()}".strip() or prompt

    out = []
    for c in range(total_chunks):
        if c < len(parts):
            out.append(f'{prefix}"{parts[c]}"{suffix}')
        else:
            out.append(ambient_prompt)
    return out


def decode_avi_b64(b64_data):
    """Decodes an AVI returned by sd-server into (RGB frames list, PCM16 stereo ndarray or None, sample_rate, channels)."""
    import cv2, imageio_ffmpeg, numpy as np
    if "," in b64_data[:80]:
        b64_data = b64_data.split(",", 1)[1]
    raw = base64.b64decode(b64_data)
    with tempfile.NamedTemporaryFile(suffix=".avi", delete=False) as tf:
        tf.write(raw)
        tmp_avi = tf.name
    tmp_wav = tmp_avi + ".wav"
    try:
        cap = cv2.VideoCapture(tmp_avi)
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if not frames:
            raise RuntimeError("No frames decoded from LTX-2.5 output")

        pcm, sr, ch = None, 48000, 2
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        res = subprocess.run(
            [ff, "-y", "-i", tmp_avi, "-vn", "-acodec", "pcm_s16le", tmp_wav],
            capture_output=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode == 0 and os.path.exists(tmp_wav) and os.path.getsize(tmp_wav) > 44:
            with wave.open(tmp_wav, "rb") as wf:
                sr, ch, nf = wf.getframerate(), wf.getnchannels(), wf.getnframes()
                if nf > 0:
                    pcm = np.frombuffer(wf.readframes(nf), dtype=np.int16).reshape(-1, ch).copy()
        return frames, pcm, sr, ch
    finally:
        for p in (tmp_avi, tmp_wav):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def stitch_audio(clips, frame_counts, fps, target_frames_24, out_wav):
    """Seamlessly stitches per-chunk PCM16 clips with 25 ms crossfades, matching exact 24 fps output duration."""
    import numpy as np
    valid = [(c, n) for c, n in zip(clips, frame_counts) if c[0] is not None]
    if not valid:
        return None
    sr, ch = valid[0][0][1], valid[0][0][2]
    xf = max(1, int(round(0.025 * sr)))
    step_off = int(round(sr / fps))

    chunks = []
    for (pcm, c_sr, c_ch), n_fr in valid:
        if c_sr != sr or c_ch != ch:
            continue
        chunks.append((pcm.astype(np.float32), n_fr))
    if not chunks:
        return None

    if len(chunks) == 1:
        out = chunks[0][0]
    else:
        p0, n0 = chunks[0]
        seam0 = min(len(p0), int(round((n0 - 1) / fps * sr)))
        out = p0[:seam0].copy()
        for pk, _nk in chunks[1:]:
            off = min(len(pk), step_off)
            ov = min(xf, len(out), off, max(0, len(pk) - off))
            if ov > 1:
                w_out = np.linspace(1.0, 0.0, ov, dtype=np.float32)[:, None]
                out[-ov:] = out[-ov:] * w_out + pk[off - ov:off] * (1.0 - w_out)
            out = np.concatenate([out, pk[off:]], axis=0)

    target_samples = int(round(target_frames_24 / 24.0 * sr))
    if len(out) > target_samples:
        out = out[:target_samples]
    elif len(out) < target_samples:
        pad = np.zeros((target_samples - len(out), ch), dtype=np.float32)
        out = np.concatenate([out, pad], axis=0)

    # Gentle 5 ms fade-out at the very end to avoid any loop/stop click
    fade = min(int(round(0.005 * sr)), len(out))
    if fade > 1:
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)[:, None]

    pcm16 = np.clip(np.rint(out), -32768, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return out_wav


def run_chunk(prompt, seed, chunk_idx, total_chunks, init_frame_rgb=None):
    import cv2
    if sd_proc is None or sd_proc.poll() is not None:
        start_sd()
    payload = {
        "prompt": prompt,
        "width": W,
        "height": H,
        "video_frames": CHUNK_FRAMES,
        "fps": FPS,
        "seed": seed,
        "sample_params": {
            "sample_method": "euler",
            "sample_steps": 4,
            "custom_sigmas": SIGMAS,
            "guidance": {"txt_cfg": 1.0, "img_cfg": 1.0},
        },
        "output_format": "avi",
    }
    if init_frame_rgb is not None:
        bgr = cv2.cvtColor(init_frame_rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if not ok:
            raise RuntimeError("Failed to encode continuity frame")
        payload["init_image"] = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        payload["strength"] = 0.95

    job = sd_post("/sdcpp/v1/vid_gen", payload)
    jid = job["id"]
    part_label = f"part {chunk_idx + 1} of {total_chunks}" if total_chunks > 1 else "LTX-2.5"
    while True:
        time.sleep(0.6)
        st = sd_get(f"/sdcpp/v1/jobs/{jid}")
        status = st.get("status")
        prog = st.get("progress") or {}
        stage = prog.get("stage") or ""
        comp, tot = prog.get("completed"), prog.get("total")
        if status in ("queued", "generating", "running", "loading"):
            if stage == "sampling" and comp is not None and tot:
                state["msg"] = f"Generating ({part_label}): step {comp} of {tot}..."
            elif stage in ("decoding", "vae_decode"):
                state["msg"] = f"Decoding video ({part_label}) with tiny decoder..."
            elif stage == "audio_decode":
                state["msg"] = f"Decoding audio ({part_label})..."
            elif stage in ("preparing", "conditioning"):
                state["msg"] = "Reading your prompt..." if chunk_idx == 0 else f"Preparing ({part_label})..."
            elif stage == "loading":
                state["msg"] = "Loading LTX-2.5..."
            elif stage:
                state["msg"] = f"Making video ({part_label}): {stage}..."
            continue
        if status in ("completed", "succeeded"):
            b64 = (st.get("result") or {}).get("b64_json")
            if not b64:
                raise RuntimeError("LTX-2.5 completed without video data")
            return decode_avi_b64(b64)
        err = st.get("error") or status
        raise RuntimeError(f"LTX-2.5 generation failed: {err}")


def make(req):
    from tools.video_finish import finish_power
    prompt = str(req.get("prompt", "")).strip()[:2000]
    if not prompt:
        raise ValueError("Describe the video first")
    pieces = int(req.get("pieces", 2))
    if not 1 <= pieces <= MAX_PIECES:
        raise ValueError(f"Length must be 1 to {MAX_PIECES} pieces of ~5 seconds")
    seed = int(req["seed"]) if str(req.get("seed", "")).strip().lstrip("-").isdigit() else random.randrange(2**31)

    total_chunks = pieces * CHUNKS_PER_PIECE
    chunk_prompts = split_dialogue_prompts(prompt, total_chunks)

    t0 = time.time()
    all_frames = []
    audio_clips = []
    frame_counts = []
    for i in range(total_chunks):
        state["msg"] = "Reading your prompt..." if i == 0 else f"Generating part {i + 1} of {total_chunks}..."
        init_rgb = None if i == 0 else all_frames[-1]
        fr, pcm, sr, ch = run_chunk(chunk_prompts[i], seed + i, i, total_chunks, init_frame_rgb=init_rgb)
        all_frames.extend(fr if i == 0 else fr[1:])            # drop duplicated anchor frame
        audio_clips.append((pcm, sr, ch))
        frame_counts.append(len(fr))

    OUT.mkdir(parents=True, exist_ok=True)
    name = f"opal_power_{time.strftime('%Y%m%d_%H%M%S')}_{seed}.mp4"
    state["msg"] = "Upscaling to 1080p with RTX Video Super Resolution..."

    def on_tick(stage, done, total):
        pct = 100 * done // max(total, 1)
        if stage == "upscale":
            state["msg"] = f"Upscaling to 1080p (RTX VSR): {pct}%"
        else:
            state["msg"] = f"Generating 24 fps frames (NVIDIA): {pct}%"

    metadata = {
        "comment": "AI-generated audio-video created with LTX-2.5 (Lightricks Ltd.) via Opal Video Power",
        "software": "Opal Video Power (LTX-2.5)",
        "artist": "AI-generated (LTX-2.5)",
    }

    target_frames_24 = (len(all_frames) - 1) * 2 + 1
    tmp_wav = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            wav_candidate = tf.name
        tmp_wav = stitch_audio(audio_clips, frame_counts, FPS, target_frames_24, wav_candidate)
        if tmp_wav is None and os.path.exists(wav_candidate):
            os.remove(wav_candidate)
        n = finish_power(all_frames, FPS, str(OUT / name), tick=on_tick, metadata=metadata, audio_path=tmp_wav)
    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass

    state["msg"] = "Ready"
    return {
        "file": name,
        "seconds": round(time.time() - t0, 1),
        "length": round(n / 24, 1),
        "seed": seed,
        "width": 1920,
        "height": 1080,
        "model": "power",
        "audio": bool(tmp_wav),
        "editable": False,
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
        if self.path == "/edit":
            return self.reply({"error": "Click-to-change editing is only available on Opal Video (not Opal Video Power)."}, 400)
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
    print(f"Opal Video Power engine on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
