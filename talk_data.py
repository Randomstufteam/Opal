"""Natural conversation for expert group 1: everyday dialogues written by people, tokenized into data/talk.bin.
  DailyDialog (CC BY-NC-SA 4.0), PersonaChat and Blended Skill Talk (ParlAI), OpenAssistant OASST2 (Apache-2.0, English,
  human-written replies only). The files are fetched into data/raw/talk_src/ the first time.
Usage: python talk_data.py"""
import ast, io, os, re, zipfile
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from opal import tokenizer as tk

SRC = "data/raw/talk_src"
FILES = {"oasst2": ("OpenAssistant/oasst2", "data/train-00000-of-00001-88ba0162028a73fc.parquet"),
         "dailydialog": ("roskoN/dailydialog", "train.zip"),
         "persona-chat": ("AlekseyKorshuk/persona-chat", "data/train-00000-of-00001.parquet"),
         "blended_skill_talk": ("ParlAI/blended_skill_talk", "data/train-00000-of-00001.parquet")}
lit = lambda v: v if isinstance(v, list) else ast.literal_eval(v)       # some columns arrive as text
get = lambda k: hf_hub_download(FILES[k][0], FILES[k][1], repo_type="dataset", local_dir=f"{SRC}/{k}")


def tidy(s):
    """These sets were written as 'how are you ? i'm fine .': rejoin punctuation and restore capitals."""
    s = re.sub(r" ([.,!?;:%)])", r"\1", s.strip()).replace("( ", "(").replace(" n't", "n't").replace(" '", "'").replace(" ’ ", "’")
    s = re.sub(r"\bi\b", "I", s)
    return re.sub(r"(^|[.!?] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)


def turns(lines):
    """One person is the user, the other the assistant, taking turns."""
    lines = [l for l in lines if l.strip() and "SILENCE" not in l]
    return [{"role": ("user", "assistant")[i % 2], "content": l} for i, l in enumerate(lines)] if len(lines) > 1 else None


def dailydialog():
    text = zipfile.ZipFile(get("dailydialog")).read("train/dialogues_train.txt").decode("utf-8")
    for line in text.splitlines():
        yield turns([tidy(u) for u in line.split("__eou__")])


def personachat():
    for r in pq.read_table(get("persona-chat")).to_pylist():
        last = lit(r["utterances"])[-1]           # each row grows turn by turn; the last holds it all
        yield turns([tidy(u) for u in last["history"] + [last["candidates"][-1]]])   # the real reply is the last candidate


def blended():
    for r in pq.read_table(get("blended_skill_talk")).to_pylist():
        free, guided = lit(r["free_messages"]), lit(r["guided_messages"])
        yield turns([m for pair in zip(free, guided) for m in pair])


def oasst2():
    """Each tree: start at the English question, then always follow the best-ranked human reply."""
    t = pq.read_table(get("oasst2"), columns=["message_id", "parent_id", "text", "role", "lang", "rank", "deleted",
                                               "review_result", "synthetic"]).to_pylist()
    ok = [m for m in t if m["lang"] == "en" and not m["deleted"] and m["review_result"] and not m["synthetic"]]
    kids = {}
    for m in ok:
        kids.setdefault(m["parent_id"], []).append(m)
    rank = lambda m: 99 if m["rank"] is None else m["rank"]
    for root in kids.get(None, []):
        path, m = [root["text"]], root
        while kids.get(m["message_id"]):
            m = min(kids[m["message_id"]], key=rank)
            path.append(m["text"])
        yield turns(path)


if __name__ == "__main__":
    n = 0
    with open("data/talk.bin.part", "wb") as f:
        for name, rows in [("DailyDialog", dailydialog()), ("PersonaChat", personachat()),
                           ("Blended Skill Talk", blended()), ("OASST2", oasst2())]:
            start, count = n, 0
            for msgs in rows:
                if msgs:
                    ids = tk.encode_chat(msgs)
                    f.write(np.array(ids, dtype=np.uint16).tobytes())
                    n, count = n + len(ids), count + 1
            print(f"{name}: {count:,} conversations, {(n - start) / 1e6:.1f}M tokens")
    os.replace("data/talk.bin.part", "data/talk.bin")
    assert tidy("say , jim , i don 't know . how are you ?") == "Say, jim, I don't know. How are you?"
    assert tidy("i ’ ve gone") == "I’ve gone"
    print(f"wrote data/talk.bin: {n / 1e6:.1f}M tokens")
