"""Opal Flash 1 (Qwen3.5-2B) writes a detailed caption for every Opal Image training picture.
  python recaption.py            all of data/opal_image/pics -> data/opal_image/opal_captions.jsonl (resumes)
  python recaption.py --test 10  times 10 pictures and prints the captions, saves nothing
Runs its own llama-server on port 8091 (the picture reader on the GPU this time), 4 pictures at once.
  OPAL_CAPTION_API=qwen/qwen3.8-27b (or --api): NanoGPT writes them instead, 16 at once, key in NANOGPT_API_KEY"""
import argparse, base64, glob, json, os, subprocess, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from opal.progress import Progress

PICS, OUT, PORT, PAR = "data/opal_image/pics", "data/opal_image/opal_captions.jsonl", 8091, 4
PROMPT = ("Write a caption for this photo: one paragraph, at most 70 words, like a prompt for an image generator. "
          "Cover the main subjects, what people's hands are doing if hands are clearly visible, any clearly readable text copied exactly in "
          "double quotes, roughly how many people, the setting, the lighting and the camera angle. Describe only what "
          "is in the photo: never mention things that are absent, and skip text you cannot read. Start with the subject.")
a = argparse.ArgumentParser()
a.add_argument("--test", type=int, default=0)
a.add_argument("--key", default="image-caption")              # image_prep.py reports this as part of its own stage
a.add_argument("--at", type=int, default=0)
a.add_argument("--of", type=int, default=0)
a.add_argument("--model", default="qwen3.5-2b")                # 2B: ~0.64 s/picture, copies text far better than the 0.8B (which invents signs)
# a NanoGPT model id instead of the local server (user, 2026-11-15: qwen/qwen3.8-27b, Apache 2.0); key in NANOGPT_API_KEY
a.add_argument("--api", default=os.environ.get("OPAL_CAPTION_API", ""))
a = a.parse_args()
if a.api:
    PAR = 16

done = set()
if os.path.exists(OUT) and not a.test:
    done = {json.loads(l)["i"] for l in open(OUT, encoding="utf-8") if l.strip()}
todo = [i for i in range(len(glob.glob(f"{PICS}/*.jpg"))) if i not in done]
if a.test:
    todo = todo[::len(todo) // a.test][:a.test]                  # spread over the set (the text photos are at the end)

URL, HEAD, BY = f"http://127.0.0.1:{PORT}/v1/chat/completions", {"Content-Type": "application/json"}, a.model
server = None
if a.api:
    URL, BY = "https://nano-gpt.com/api/v1/chat/completions", a.api
    HEAD["Authorization"] = "Bearer " + os.environ["NANOGPT_API_KEY"]
else:
    server = subprocess.Popen([os.path.join("tools", "llama.cpp", "llama-server.exe"), "-m", f"models/{a.model}-q8_0.gguf",
                               "--mmproj", f"models/{a.model}-mmproj-f16.gguf", "-ngl", "99", "-fa", "on",
                               "-c", str(2048 * PAR), "-np", str(PAR), "--host", "127.0.0.1", "--port", str(PORT)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(0 if a.api else 120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
        except Exception:
            time.sleep(1)

    def caption(i):
        img = base64.b64encode(open(f"{PICS}/{i:05d}.jpg", "rb").read()).decode()
        body = {"messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}},
                    {"type": "text", "text": PROMPT}]}],
                "max_tokens": 140, "temperature": 0.6, "top_p": 0.9, "presence_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": False}}
        if a.api:
            body["model"] = a.api
        req = urllib.request.Request(URL, json.dumps(body).encode(), HEAD)
        for attempt in range(5 if a.api else 3):
            try:
                text = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]["content"]
                return i, " ".join(text.split())
            except Exception:
                if attempt == (4 if a.api else 2):
                    raise
                time.sleep(2 ** attempt)

    prog = None if a.test else Progress(a.key, a.of or len(todo) + len(done))
    lock, t0, n = threading.Lock(), time.time(), 0
    load = lambda f: json.load(open(f)) if os.path.exists(f) else []
    orig, kinds = load("data/opal_image/captions.json"), load("data/opal_image/kinds.json")
    out = None if a.test else open(OUT, "a", encoding="utf-8")
    with ThreadPoolExecutor(PAR) as pool:
        for i, text in pool.map(caption, todo):
            n += 1
            if a.test:
                print(f"\n[{i:05d}] {text}", flush=True)
                continue
            out.write(json.dumps({"i": i, "caption": text, "by": BY}) + "\n"); out.flush()   # which model wrote it, for the records
            st = prog.state["stages"][a.key]                   # the monitor shows the latest few, next to the originals
            st["captions"] = (st.get("captions", []) + [[i, text, orig[i][0] if i < len(orig) and orig[i] else "",
                                                          kinds[i] if i < len(kinds) else ""]])[-6:]
            st["caption_rate"] = round((time.time() - t0) / n, 2)
            if n % 4 == 0:
                prog.update(a.at + len(done) + n, task=f"Opal Flash 1 is writing detailed captions: {len(done) + n:,} of {len(done) + len(todo):,}")
    print(f"\n{n} pictures in {time.time() - t0:.1f} s = {(time.time() - t0) / max(n, 1):.2f} s each", flush=True)
    if prog and not a.of:
        prog.update(len(done) + n, done=True, task="Captions done")
finally:
    if server:
        server.terminate()
