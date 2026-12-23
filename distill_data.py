"""Qwen3.5-2B writes replies for Opal to learn from, tokenized into data/distill.bin (same format as chat.bin).
  Prompts: the first user turn of smol-smoltalk conversations and English OpenAssistant (OASST2) questions.
  Qwen is told it is Opal; replies that name Qwen or Alibaba, or that hit the length cap, are dropped.
  It pauses training while it runs (training saves first) and gives the GPU back when it stops.
  Stop any time (Ctrl+C or close it): the next run continues where this one left off.
Usage: python distill_data.py [--hours 8] [--prompts 200000] [--batch 32]"""
import argparse, json, os, re, time
import numpy as np
from opal import tokenizer as tk
from opal.progress import borrow_gpu

p = argparse.ArgumentParser()
p.add_argument("--hours", type=float, default=8)
p.add_argument("--prompts", type=int, default=200_000)
p.add_argument("--batch", type=int, default=32)
a = p.parse_args()

TEACHER = "data/raw/teachers/Qwen3.5-2B"
PROMPTS, OUT, STATE = "data/raw/distill_prompts.jsonl", "data/distill.bin", "data/distill.json"
SYSTEM = "You are Opal, a helpful, friendly AI assistant. Answer clearly and naturally."
MAX_NEW = 768
bad = re.compile(r"\b(qwen|alibaba|tongyi)\b", re.I)
keep = lambda reply, n_tokens: n_tokens < MAX_NEW and not bad.search(reply) and len(reply.strip()) > 0


def build_prompts():
    from datasets import load_dataset
    from talk_data import oasst2
    seen = set()
    with open(PROMPTS + ".part", "w", encoding="utf-8") as f:
        def add(q):
            if q and len(q) < 4000 and q not in seen:
                seen.add(q)
                f.write(json.dumps(q) + "\n")
        for c in oasst2():
            add(c and c[0]["content"])
        for r in load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True):
            if len(seen) >= a.prompts:
                break
            add(next((m["content"] for m in r["messages"] if m["role"] == "user"), None))
    os.replace(PROMPTS + ".part", PROMPTS)
    print(f"{len(seen):,} prompts")


if __name__ == "__main__":
    assert keep("Sure, here you go.", 10) and not keep("I am Qwen, made by Alibaba.", 10) and not keep("ok", MAX_NEW)
    if not os.path.exists(PROMPTS):
        build_prompts()
    prompts = [json.loads(l) for l in open(PROMPTS, encoding="utf-8")]
    state = json.load(open(STATE)) if os.path.exists(STATE) else {"done": 0, "kept": 0, "bytes": 0}
    if os.path.exists(OUT):                                   # drop anything written after the last recorded batch
        with open(OUT, "r+b") as f:
            f.truncate(state["bytes"])
    if state["done"] >= len(prompts):
        raise SystemExit(f"all {len(prompts):,} prompts done: {state['bytes'] // 2 / 1e6:.1f}M tokens in {OUT}")

    with borrow_gpu():
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        qt = AutoTokenizer.from_pretrained(TEACHER); qt.padding_side = "left"
        model = AutoModelForImageTextToText.from_pretrained(TEACHER, dtype=torch.bfloat16).to("cuda").eval()
        end, t0 = time.time() + a.hours * 3600, time.time()
        with open(OUT, "ab") as f:
            while state["done"] < len(prompts) and time.time() < end:
                qs = prompts[state["done"]:state["done"] + a.batch]
                text = [qt.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                               tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in qs]
                x = qt(text, return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    out = model.generate(**x, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.7, top_p=0.8)[:, x.input_ids.shape[1]:]
                for q, o in zip(qs, out):
                    n = int((o != qt.pad_token_id).sum())
                    reply = qt.decode(o, skip_special_tokens=True).strip()
                    if keep(reply, n):
                        f.write(np.array(tk.encode_chat([{"role": "user", "content": q}, {"role": "assistant", "content": reply}]),
                                         dtype=np.uint16).tobytes())
                        state["kept"] += 1
                f.flush()
                state["done"] += len(qs); state["bytes"] = f.tell()
                json.dump(state, open(STATE, "w"))
                print(f"{state['done']:,}/{len(prompts):,} prompts, {state['kept']:,} kept, {state['bytes'] // 2 / 1e6:.2f}M tokens, "
                      f"{(time.time() - t0) / 3600:.1f}h", flush=True)
