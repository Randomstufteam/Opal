"""Step 1: download public training data, learn Opal's text vocabulary, and tokenize everything into data/.
  data/raw/<domain>.jsonl   downloaded conversations           (domains: stories, chat, code, think, web)
  checkpoints/tokenizer.json Opal's own BPE vocabulary, learned here from that text
  data/<domain>.bin         uint16 token streams (each also holds "how hard is this?" lessons for Ultra)
  data/images.u8            256x256 RGB pictures (COCO + Flickr30k),  data/captions.json  their captions
Every step is skipped if its output already exists, so it is safe to stop and run again.
Usage: python data.py [--stories 1000000] [--chat 460000] [--code 500000] [--think 114000] [--web 2200000] [--images 150000]"""
import argparse, json, math, os, random, re
import numpy as np
from datasets import load_dataset
from opal import tokenizer as tk
from opal.vq import prep
from opal.progress import Progress

p = argparse.ArgumentParser()
p.add_argument("--stories", type=int, default=1_000_000)
p.add_argument("--chat", type=int, default=460_000)
p.add_argument("--code", type=int, default=500_000)
p.add_argument("--think", type=int, default=114_000)
p.add_argument("--web", type=int, default=2_200_000)   # ~2.5B tokens of general knowledge
p.add_argument("--images", type=int, default=150_000)
a = p.parse_args()
os.makedirs("data/raw", exist_ok=True)
DOMAINS = {"stories": a.stories, "chat": a.chat, "code": a.code, "think": 10_000 + a.think, "web": a.web}
WORDS = {"stories": "stories", "chat": "conversations", "code": "coding problems", "think": "worked problems", "web": "web pages"}

# ---- progress for the monitor, counted in estimated seconds of work so the countdown is steady across phases ----
# measured on this PC: text downloads ~20 MB/s, tokenizing ~2 MB/s, pictures ~190/s (download + resize)
MB_PER_ROW = {"stories": 970 / 1e6, "chat": 1862 / 460e3, "code": 888 / 500e3, "think": 2599 / 124e3, "web": 10764 / 2.2e6}
mb = lambda d: os.path.getsize(f"data/raw/{d}.jsonl") / 1e6 if os.path.exists(f"data/raw/{d}.jsonl") else MB_PER_ROW[d] * DOMAINS[d]
COST = {**{("download", d): mb(d) / 20 for d in DOMAINS}, **{("tokenize", d): mb(d) / 2 for d in DOMAINS},
        ("pictures", None): a.images / 190}
pictures_done = os.path.exists("data/images.u8") or os.path.exists("data/image_codes.npy")
done = sum(c for (kind, d), c in COST.items() if os.path.exists(f"data/{d}.bin") or pictures_done and kind == "pictures"
           or kind == "download" and os.path.exists(f"data/raw/{d}.jsonl"))
prog, phase = Progress("data", round(sum(COST.values()))), None

def report(kind, d, frac, task):
    """frac: how far through this phase (0-1). Speed is re-measured for each phase, since they run at different rates."""
    global phase
    if phase != (kind, d):
        phase, prog.t0 = (kind, d), None
    prog.update(round(done + COST[kind, d] * min(frac, 1)), task=task)

def finished(kind, d=None):
    global done
    done += COST[kind, d]
    prog.update(round(done))


def take(dataset, n, **kw):
    return load_dataset(dataset, streaming=True, **kw).take(n)


def download(domain, rows):
    """rows: iterator of (messages, difficulty_base). Writes data/raw/<domain>.jsonl once."""
    path = f"data/raw/{domain}.jsonl"
    if os.path.exists(path) or os.path.exists(f"data/{domain}.bin"):   # .bin: already tokenized, raw text deleted
        return
    report("download", domain, 0, f"Downloading {WORDS[domain]}")
    with open(path + ".part", "w", encoding="utf-8") as f:
        for i, (msgs, base) in enumerate(rows):
            f.write(json.dumps({"m": msgs, "b": base}) + "\n")
            if i % 50_000 == 0: print(domain, i)
            if i % 1000 == 0:
                report("download", domain, i / DOMAINS[domain], f"Downloading {WORDS[domain]}: {i:,} of {DOMAINS[domain]:,}")
    os.replace(path + ".part", path)
    finished("download", domain)                          # only a finished download counts


def stories():
    for r in take("roneneldan/TinyStories", a.stories, split="train"):
        yield [{"role": "text", "content": r["text"]}], None

def chat():
    for r in take("HuggingFaceTB/smol-smoltalk", a.chat, split="train"):
        msgs = [m for m in r["messages"] if m["role"] != "system"]
        if len(msgs) > 1 and all(m["role"] == ("user", "assistant")[j % 2] for j, m in enumerate(msgs)):
            yield [{"role": m["role"], "content": m["content"]} for m in msgs], 0

def code():
    for r in take("nvidia/OpenCodeInstruct", a.code, split="train"):
        yield [{"role": "user", "content": r["input"]}, {"role": "assistant", "content": r["output"]}], 3

THOUGHT = re.compile(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>\s*<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>", re.S)

def think():
    # worked math steps (short) and long step-by-step reasoning; the reasoning becomes Opal's thinking
    for r in take("openai/gsm8k", 10_000, name="main", split="train"):
        steps, ans = r["answer"].split("####")
        yield [{"role": "user", "content": r["question"]},
               {"role": "assistant", "thinking": re.sub(r"<<[^>]*>>", "", steps).strip(),
                "content": f"The answer is {ans.strip()}."}], 3
    for r in take("open-thoughts/OpenThoughts-114k", a.think, split="train"):
        q, ans = r["conversations"][0]["value"], r["conversations"][1]["value"]
        m = THOUGHT.search(ans)
        if m:
            yield [{"role": "user", "content": q},
                   {"role": "assistant", "thinking": m.group(1).strip(), "content": m.group(2).strip()}], 5

def web():
    # educational web pages (science, history, how things work): the general knowledge the other sets lack
    for r in take("HuggingFaceFW/fineweb-edu", a.web, name="sample-10BT", split="train"):
        yield [{"role": "text", "content": r["text"]}], None

for name, rows in [("stories", stories()), ("chat", chat()), ("code", code()), ("think", think()), ("web", web())]:
    download(name, rows)

# ---- Opal's own vocabulary, learned from a slice of every domain ----
if not os.path.exists(tk.PATH):
    def sample(limit=60_000_000):                             # ~60 MB of text per domain is plenty for 16k tokens
        for d in ["stories", "chat", "code", "think", "web"]:
            n = 0
            for line in open(f"data/raw/{d}.jsonl", encoding="utf-8"):
                for m in json.loads(line)["m"]:
                    for s in (m.get("thinking"), m.get("content")):
                        if s:
                            n += len(s)
                            yield s
                if n > limit:
                    break
    print("learning Opal's vocabulary...")
    report("tokenize", "stories", 0, "Learning Opal's vocabulary")
    tk.train(sample())


# ---- tokenize each domain ----
def rate_lesson(msgs, base):
    """Teaches Opal to judge difficulty (Ultra uses it to pick 1-10 agents).
    shortcut: difficulty = task type + length of a good answer; human-labelled ratings would be better."""
    answer = (msgs[1].get("thinking") or "") + msgs[1]["content"]
    d = min(9, base + int(math.log2(1 + len(answer) / 150)))
    return tk.encode_chat([{"role": "user", "content": tk.RATE.format(msgs[0]["content"][:2000])},
                           {"role": "assistant", "content": str(d)}])

for d in ["stories", "chat", "code", "think", "web"]:
    out = f"data/{d}.bin"
    if os.path.exists(out):
        continue
    n, read, size = 0, 0, os.path.getsize(f"data/raw/{d}.jsonl")
    with open(out + ".part", "wb") as f:
        for i, line in enumerate(open(f"data/raw/{d}.jsonl", encoding="utf-8")):
            read += len(line)
            r = json.loads(line)
            msgs = r["m"]
            ids = [tk.BOS] + tk.encode_text(msgs[0]["content"]) + [tk.EOS] if msgs[0]["role"] == "text" else tk.encode_chat(msgs)
            if r["b"] is not None and random.random() < 0.25:
                ids += rate_lesson(msgs, r["b"])
            f.write(np.array(ids, dtype=np.uint16).tobytes())
            n += len(ids)
            if i % 100_000 == 0: print(f"tokenizing {d}: {i:,} done, {n:,} tokens")
            if i % 1000 == 0:
                report("tokenize", d, read / size, f"Turning {WORDS[d]} into tokens: {i:,} of about {DOMAINS[d]:,}")
    os.replace(out + ".part", out)
    print(f"{out}: {n:,} tokens")
    finished("tokenize", d)

# ---- pictures: written to disk one at a time, so RAM use stays small ----
if not os.path.exists("data/images.u8") and not os.path.exists("data/image_codes.npy"):  # codes: pictures deleted
    caps, n = [], 0
    with open("data/images.u8.part", "wb") as f:
        # Flickr30k's loading script no longer runs in new `datasets` versions; Hugging Face's parquet copy does
        sources = [take("Multimodal-Fatima/COCO_captions_train", a.images, split="train"),
                   take("nlphuji/flickr30k", a.images, split="test", revision="refs/convert/parquet")]
        for src in sources:
            for r in src:
                if n >= a.images:
                    break
                f.write(np.asarray(prep(r["image"]), dtype=np.uint8).tobytes())
                caps.append(r.get("sentences_raw") or r["caption"])
                n += 1
                if n % 5_000 == 0: print("images", n)
                if n % 100 == 0: report("pictures", None, n / a.images, f"Downloading pictures: {n:,} of {a.images:,}")
    json.dump(caps, open("data/captions.json", "w"))
    os.replace("data/images.u8.part", "data/images.u8")
    print(f"data/images.u8: {n:,} pictures")
prog.update(prog.total, done=True)
