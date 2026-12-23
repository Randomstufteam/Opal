"""Runs Opal's whole plan 24/7: data -> image tokenizer -> backbone -> Fast -> Balanced -> Full -> 256K window.
Finished steps are skipped, so after a stop or reboot just run it again. While the chat server runs, training
pauses (both can't fit in 8 GB) and picks up where it left off when you close it.
Watch it with: python monitor.py    Usage: python train_all.py"""
import json, os, subprocess, sys, time
from opal.progress import PATH, PLAN, TRAINING, pause_requested


def wait_for_chat():
    if pause_requested():
        print("paused: the chat server is using the GPU. Training resumes when it closes.", flush=True)
        while pause_requested():
            time.sleep(10)
        print("chat closed: resuming training", flush=True)


def run(cmd):
    while True:
        wait_for_chat()
        open(TRAINING, "w").write(str(os.getpid()))           # tells the chat server the GPU is busy (and who has it)
        try:
            code = subprocess.run([sys.executable] + cmd).returncode
        finally:
            os.remove(TRAINING)
        if code != 3:                                         # 3 = paused for chat: wait, then continue
            return code


os.makedirs("checkpoints", exist_ok=True)
os.environ["OPAL_TRAIN_ALL"] = "1"                           # steps that borrow the GPU (gqa.py, long_context.py) know train_all holds it
if os.path.exists(TRAINING):
    os.remove(TRAINING)                                       # left over from a crash or reboot
if subprocess.run([sys.executable, "data.py"]).returncode:
    sys.exit("stopped: data.py failed (fix the error above, then run train_all.py again)")
stages = json.load(open(PATH))["stages"] if os.path.exists(PATH) else {}
for key, label, cmd, _ in PLAN[1:]:                       # PLAN[0] is data.py, run above
    if stages.get(key, {}).get("done"):                     # skip without starting it: each start takes minutes
        print(f"{label}: already done", flush=True)
        continue
    print(f"\n=== {label} ===", flush=True)
    if run(cmd):
        sys.exit(f"stopped at '{label}' (fix the error above, then run train_all.py again)")
print("\nOpal is fully trained, with its 256K-token window. Start it with: python server.py")
