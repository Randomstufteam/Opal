"""The training plan, progress reporting for the live monitor (monitor.py), and pausing for chat.

Opal is trained in three passes that upgrade the same model, so nothing is thrown away:
  Fast      backbone trained once (it can't be topped up later without breaking every group), light groups
  Balanced  every group continues training, selector refreshed
  Full      every group continues again, selector refreshed
The chat server pauses training while it runs (they can't share 8 GB); training resumes when it closes."""
import contextlib, json, os, threading, time

PATH = "checkpoints/progress.json"
PAUSE = "checkpoints/PAUSE"            # the chat server keeps this file fresh while it runs
TRAINING = "checkpoints/TRAINING"      # exists while a trainer holds the GPU

# (key, label, command, steps this entry adds). Group/selector --steps are totals, so later passes continue.
# data: counted in estimated seconds of work (data.py reports the real figure once it starts)
PLAN = [("data", "Download and prepare training data", ["data.py"], 10_000),
        ("vq", "Image tokenizer", ["train_vq.py", "--steps", "60000"], 60_000),
        ("stage0", "Backbone + group 0 (basic Opal ready)", ["train.py", "--stage", "0", "--steps", "18000"], 18_000)]
_prev_g = _prev_s = 0
for _p, (_name, _g, _s) in enumerate([("Fast", 2_600, 1_000), ("Balanced", 6_100, 2_000), ("Full", 12_200, 3_000)], 1):
    for _i in range(1, 11):
        _k = 4_000 / 12_200 if _i == 8 else 1          # seeing group: only ~3% of a picture chat is words to learn, so 1/3 the steps
        PLAN.append((f"group{_i}-p{_p}", f"{_name}: expert group {_i}",
                     ["train.py", "--stage", str(_i), "--steps", str(round(_g * _k)), "--key", f"group{_i}-p{_p}"],
                     round(_g * _k) - round(_prev_g * _k)))
    PLAN.append((f"select-p{_p}", f"{_name}: group selector (Opal {_name} ready)",
                 ["train.py", "--stage", "select", "--steps", str(_s), "--key", f"select-p{_p}"], _s - _prev_s))
    _prev_g, _prev_s = _g, _s
# after Full, the 256K-token upgrade (counted in percent): attention shares 2 sets of keys/values (a 5x smaller memory
# per token), then YaRN + long-document and recall practice, ending with a recall test at 32K-256K tokens
LONG = [("convert", "After Full: shrink Opal's memory per word (for 256K)", ["gqa.py", "--kv", "2", "--minutes", "240", "--unfreeze", "--live"], 100),
        ("long", "After Full: learn to read 256K tokens + recall test (Opal 256K ready)", ["long_context.py"], 100)]
PLAN += LONG


# the stage that finishes each version -> the name its frozen copy is kept under (checkpoints/versions/<name>)
VERSIONS = {"stage0": "basic", "select-p1": "fast", "select-p2": "balanced", "select-p3": "full"}


def keep_version(key):
    """Copies a just-finished version's files to checkpoints/versions/<name>, because the next pass retrains the same
    group files. `python server.py --version <name>` then runs that copy on the CPU while training continues."""
    import shutil
    if key not in VERSIONS:
        return
    dst = os.path.join("checkpoints", "versions", VERSIONS[key])
    tmp = dst + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    groups = [0] if key == "stage0" else range(11)
    for f in ["config.json", "vq.pt", "backbone.pt", "selector.pt"] + [f"group_{g}.pt" for g in groups]:
        if os.path.exists(os.path.join("checkpoints", f)):
            shutil.copy2(os.path.join("checkpoints", f), tmp)
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(tmp, dst)                                      # only a complete copy ever appears under its real name
    print(f"kept a copy of Opal {VERSIONS[key].title()} in {dst}", flush=True)


def read():
    try:
        return json.load(open(PATH))
    except (OSError, ValueError):
        return {"stages": {}}


def training():
    """True while a trainer holds the GPU. TRAINING holds train_all.py's process id, so a trainer that was killed
    (closed terminal, crash) doesn't leave chat waiting for a GPU nobody is using."""
    try:
        pid = int(open(TRAINING).read())
    except (OSError, ValueError):
        return False                                          # no file, or an old empty one
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(h)
    return code.value == 259                                  # STILL_ACTIVE


def pause_requested():
    """True while the chat server is running (it refreshes PAUSE every 20 s; a stale file is ignored)."""
    try:
        return time.time() - os.path.getmtime(PAUSE) < 90
    except OSError:
        return False


@contextlib.contextmanager
def borrow_gpu():
    """For a job that needs the GPU: training saves and waits (as for chat) until the job ends."""
    if os.environ.get("OPAL_TRAIN_ALL"):                      # a train_all step: train_all already holds the GPU for it
        yield
        return
    stop = threading.Event()
    def keep_fresh():
        while not stop.is_set():
            open(PAUSE, "a").close(); os.utime(PAUSE); stop.wait(20)
    threading.Thread(target=keep_fresh, daemon=True).start()
    try:
        while os.path.exists(TRAINING):
            print("waiting for training to save and pause...", flush=True); time.sleep(10)
        yield
    finally:
        stop.set()
        if os.path.exists(PAUSE):
            os.remove(PAUSE)                                  # training resumes


class Progress:
    def __init__(self, key, total, start=0):
        self.key, self.total, self.start, self.t0, self.last = key, total, start, None, 0
        self.state = read()
        self.state.setdefault("stages", {}).setdefault(key, {"history": []})
        self.state["current"] = key
        if os.name == "nt":                                   # keep Windows from sleeping mid-training (screen may still turn off)
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED

    def update(self, step, done=False, **metrics):
        """done=True only once the stage's result is saved. step/total are shown relative to this entry's start."""
        now = time.time()
        s = self.state["stages"][self.key]
        if self.t0 is None:                                   # speed is measured from this run's first report
            self.t0, self.step0 = now, step
        elif now - self.prev > 300:                           # PC was asleep: don't count the frozen time as slow training
            self.t0 += now - self.prev
        if step > self.step0:
            s["sec_per_step"] = (now - self.t0) / (step - self.step0)
        self.prev = now
        s.update(step=step - self.start, total=self.total - self.start, done=done, updated=now, **metrics)
        if "loss" in metrics:
            s["history"] = (s["history"] + [[step, round(metrics["loss"], 4)]])[-400:]
        try:
            import torch
            s["vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        except Exception:
            pass
        if now - self.last > 5 or done or not self.last:
            self.last = now
            os.makedirs(os.path.dirname(PATH), exist_ok=True)
            fresh = read()                                    # another stage may be running at the same time: keep its part
            fresh.setdefault("stages", {})[self.key] = s
            fresh["current"] = self.key
            self.state = fresh
            tmp = f"{PATH}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(fresh, f)
            for i in range(50):                               # Windows refuses while the monitor is reading the file
                try:
                    os.replace(tmp, PATH)
                    break
                except PermissionError:
                    if i == 49 and done:                      # only the final "stage finished" write must land
                        raise
                    time.sleep(0.1)                           # otherwise skip it: the next write comes in ~5 s
