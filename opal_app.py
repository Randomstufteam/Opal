"""Opal.exe: Opal in its own native window. It shows a loading screen while the model loads,
then the chat. Closing the window stops the chat server and frees the graphics card.
Usage: Opal.exe [code]      (built by build_app.py; also runs as  python opal_app.py)"""
import json, os, socket, subprocess, sys, threading, time
from pathlib import Path
import webview

HERE = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
BUNDLE = Path(getattr(sys, "_MEIPASS", HERE))            # files packed inside Opal.exe (server.py, opal/web.py)
CODE = "code" in sys.argv[1:]

if "--server" in sys.argv:
    # Opal.exe started as the chat server, in Opal's folder (the current directory), so no Python install is needed.
    # A project folder's own server.py wins over the packed copy, so edits there apply without a rebuild.
    import runpy
    root = Path.cwd()
    sys.path.insert(0, str(root if (root / "server.py").exists() else BUNDLE))
    if sys.stdout is None:                                 # a windowed .exe has no console to print to
        sys.stdout = sys.stderr = open(root / "checkpoints" / "server.log", "w", buffering=1, encoding="utf-8")
    else:                                                  # writing to opal_app.log: show lines as they happen
        sys.stdout.reconfigure(line_buffering=True)
    runpy.run_path(str(root / "server.py" if (root / "server.py").exists() else BUNDLE / "server.py"), run_name="__main__")
    sys.exit()


def opal_folder():
    """Opal's folder: a project folder next to this file or recorded by Opal Setup, else the install folder itself
    (a normal install, which Opal Setup filled with llama.cpp and the chat page)."""
    for p in (HERE, HERE.parent):
        if (p / "server.py").exists():
            return p
    f = HERE / "opal_home.txt"
    if f.exists():
        return Path(f.read_text(encoding="utf-8-sig").strip())   # -sig: a hand-edited file may start with a BOM
    return HERE if (HERE / "tools" / "llama.cpp" / "llama-server.exe").exists() else None


LOADING = """<!doctype html><html><head><meta charset="utf-8"><style>
:root { --bg:#faf9f6; --card:#fff; --fg:#1f1d1a; --muted:#77716a; --line:#e6e2da; --hover:#efece6; --accent:#1f6f68; --ease:cubic-bezier(.22,1,.36,1); }
@media (prefers-color-scheme: dark) { :root { --bg:#1f1e1c; --card:#2a2927; --fg:#eceae6; --muted:#9d978f; --line:#373531; --hover:#33322f; --accent:#6cc4b6; } }
* { box-sizing:border-box; }
body { margin:0; height:100vh; display:grid; place-items:center; background:var(--bg); color:var(--fg); user-select:none; overflow:hidden;
       font:15px/1.45 "Segoe UI Variable Text", "Segoe UI", sans-serif; text-align:center; -webkit-font-smoothing:antialiased; }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation:none !important; transition:none !important; } }
/* the one rich thing: a real opal, milky, with play of colour only inside the stone */
.stone { width:120px; height:98px; margin:0 auto; border-radius:50%;
         background:
           radial-gradient(ellipse 30% 20% at 34% 22%, #ffffffd8, #fff0 70%),
           radial-gradient(ellipse 44% 24% at 62% 56%, #2fb49bb3, #2fb49b00 70%),
           radial-gradient(ellipse 28% 34% at 36% 62%, #5b8fd89e, #5b8fd800 70%),
           radial-gradient(ellipse 28% 18% at 72% 34%, #9cc85a96, #9cc85a00 70%),
           radial-gradient(ellipse 26% 14% at 56% 82%, #e2884a80, #e2884a00 70%),
           radial-gradient(ellipse 20% 30% at 22% 42%, #39b7c996, #39b7c900 70%),
           radial-gradient(ellipse at 45% 35%, #f6f7f3, #e0e3de 55%, #c2c7c0);
         box-shadow:inset 0 -10px 18px #00000024, inset 0 2px 3px #fff, 0 18px 28px -14px #00000066; }
.rise { animation:rise .5s var(--ease) both; animation-delay:calc(var(--d, 0) * 60ms); }
@keyframes rise { from { opacity:0; transform:translateY(8px); } }
h1 { font:400 32px/1.2 "Iowan Old Style", Georgia, serif; margin:28px 0 8px; }
p { color:var(--muted); margin:0; }
.bar { width:200px; height:4px; border-radius:2px; background:var(--line); margin:24px auto 0; overflow:hidden; }
.bar i { display:block; width:40%; height:100%; border-radius:2px; background:var(--accent); animation:load 1.1s ease-in-out infinite; }
@keyframes load { from { transform:translateX(-100%); } to { transform:translateX(250%); } }
.err { color:#c4493f; max-width:460px; }

/* which Opal: one list, two rows */
.pick { width:440px; margin:28px auto 0; background:var(--card); border-radius:12px; overflow:hidden; text-align:left; box-shadow:0 0 0 1px var(--line); }
.pick button { width:100%; display:flex; gap:12px; align-items:flex-start; padding:16px; border:0; background:none; color:var(--fg);
               font:inherit; text-align:left; cursor:pointer; position:relative; transition:background-color .15s; }
.pick button + button::before { content:""; position:absolute; top:0; left:48px; right:0; border-top:1px solid var(--line); }
.pick button:hover:not(:disabled) { background:var(--hover); }
.pick button:focus-visible { outline:2px solid var(--accent); outline-offset:-2px; border-radius:12px; }
.pick button:disabled { cursor:default; color:var(--muted); }
.pick svg { width:20px; height:20px; flex:none; margin-top:1px; fill:none; stroke:var(--muted); stroke-width:1.5; stroke-linecap:round; stroke-linejoin:round; }
.text { flex:1; min-width:0; }
.text b { display:block; font-weight:500; }
.text small { display:block; color:var(--muted); font-size:13px; margin-top:2px; }
.tag { display:block; margin-top:6px; font:12px "Cascadia Code", Consolas, monospace; color:var(--muted); }
.note { font-size:13px; margin-top:16px; }
</style></head><body><main>
<div class="stone rise"></div><h1 class="rise" style="--d:1" id="h">%NAME%</h1><p class="rise" style="--d:2" id="s">Getting Opal ready…</p>
<div class="bar rise" style="--d:3" id="b"><i></i></div>
<div id="choose" hidden><div class="pick">
  <button id="v"><svg viewBox="0 0 24 24"><rect x="5" y="5" width="14" height="14" rx="2"/><path d="M9 9h6v6H9zM9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/></svg>
    <span class="text"><b>Your processor</b><small>Opal Nano 1 and Opal Flash Super 1 only. Replies are slower.</small><span class="tag">processor · training keeps going</span></span></button>
  <button id="n"><svg viewBox="0 0 24 24"><rect x="2" y="7" width="20" height="12" rx="2"/><path d="M6 11h4v4H6zM14 11h4M14 15h4M6 19v2M18 19v2"/></svg>
    <span class="text"><b>Graphics card</b><small>Every Opal. Pauses training until you close Opal.</small><span class="tag">graphics card · pauses training</span></span></button>
</div><p class="note">You'll be asked each time while training is running</p></div>
</main><script>
const $ = id => document.getElementById(id);
let msg = "Loading Opal…", t0 = Date.now();
function status(m) { msg = m; t0 = Date.now(); $("s").textContent = m; }
setInterval(() => { const s = Math.round((Date.now() - t0) / 1000); if (s > 4 && !window.failed) $("s").textContent = `${msg} ${s} s`; }, 1000);
status(msg);
function replay(el) { el.style.animation = "none"; void el.offsetWidth; el.style.animation = ""; }
function ask() {                  // training holds the graphics card: run on the processor, or pause training
  window.failed = true; $("b").hidden = true;
  $("h").textContent = "Run Opal on?"; $("s").textContent = "Training is using the graphics card";
  $("choose").hidden = false; [$("h"), $("s"), $("choose")].forEach(replay);
  $("choose").className = "rise"; $("choose").style.setProperty("--d", 2);
  const go = (v, m) => { $("choose").hidden = true; window.failed = false; $("b").hidden = false;
    $("h").textContent = "%NAME%"; status(m); window.pywebview.api.choose(v); };
  $("v").onclick = () => go("cpu", "Loading Opal…");
  $("n").onclick = () => go("gpu", "Waiting for training to save and pause…");
}
function fail(m) { window.failed = true; $("s").textContent = m; $("s").className = "err"; $("b").hidden = true; }
</script></body></html>"""


def up(port):
    try:
        socket.create_connection(("127.0.0.1", port), 0.3).close()
        return True
    except OSError:
        return False


state = {"server": None, "choice": threading.Event(), "version": "", "closed": False, "pause": None}


def hold():
    """Graphics card picked while training runs: keep PAUSE fresh (train_image.py saves and waits) until Opal closes."""
    while not state["closed"]:
        open(state["pause"], "a").close(); os.utime(state["pause"]); time.sleep(20)


class Api:
    def choose(self, version):
        state["version"] = version
        state["choice"].set()


def start(window):
    try:
        launch(window)
    except Exception as e:                             # otherwise the loading screen would spin forever
        window.evaluate_js(f"fail({json.dumps(f'Opal couldn’t start: {e}')})")


def launch(window):
    root = opal_folder()
    if not root:
        return window.evaluate_js(f"fail({json.dumps('Opal’s folder wasn’t found. Run Opal Setup again.')})")
    v, port = "", 8000                                 # training versions are retired: Opal now runs on Qwen3.5-4B
    if not up(port):                                   # if another Opal window already started it, just use it
        (root / "checkpoints").mkdir(exist_ok=True)
        os.chdir(root)                                 # opal.progress uses paths relative to Opal's folder
        try:
            sys.path.insert(0, str(root))
            from opal.progress import training, PAUSE
        except Exception:                              # a normal install has no trainer
            training = lambda: False
        env = dict(os.environ)
        if training():
            window.evaluate_js("ask()")
            state["choice"].wait()
            if state["closed"]:
                return
            if state["version"] == "cpu":
                env["OPAL_CPU"] = "1"                  # server.py: no graphics card, Nano and Flash Super only
            else:
                env["OPAL_HOLD"] = "1"                 # server.py leaves PAUSE to this window
                state["pause"] = PAUSE
                threading.Thread(target=hold, daemon=True).start()
                while training():                      # training saves and exits within a step (~3 s)
                    time.sleep(1)
                window.evaluate_js("status('Loading Opal…')")
        log = root / "checkpoints" / "opal_app.log"
        frozen = getattr(sys, "frozen", False)
        state["server"] = subprocess.Popen([sys.executable, "--server"] if frozen else [sys.executable, "-u", "server.py"],
                                           cwd=root, env=env,
                                           stdout=open(log, "w"), stderr=subprocess.STDOUT,
                                           creationflags=subprocess.CREATE_NO_WINDOW)
    while not up(port):
        if state["server"] and state["server"].poll() is not None:
            return window.evaluate_js(f"fail({json.dumps(f'Opal couldn’t start. Details are in {log}')})")
        time.sleep(0.4)
    window.set_title(f"Opal {v.title()}" if v else "Opal Code" if CODE else "Opal")
    window.load_url(f"http://127.0.0.1:{port}" + ("/code" if CODE else ""))


if __name__ == "__main__":
    name = "Opal Code" if CODE else "Opal"
    win = webview.create_window(name, html=LOADING.replace("%NAME%", name), width=1280, height=860, min_size=(760, 540),
                                background_color="#faf9f6", js_api=Api())
    try:
        # saved chats live in this folder, so they survive restarts and reinstalls
        webview.start(start, win, private_mode=False, storage_path=str(Path(os.environ["LOCALAPPDATA"]) / "Opal" / "webview"))
    finally:
        state["closed"] = True
        state["choice"].set()                          # free start() if it was still waiting for a choice
        if state["server"]:
            # /T also stops server.py's llama-server, which would otherwise keep holding the GPU
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(state["server"].pid)], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        if state["pause"] and os.path.exists(state["pause"]):
            os.remove(state["pause"])                  # training resumes
