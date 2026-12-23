"""Opal's own tokenizer: a byte-level BPE vocabulary learned from Opal's training text (by `data.py`),
plus chat specials and image codes from Opal's own VQ image model. Nothing is borrowed from another model."""
import os

N_TEXT = 16000                   # BPE text tokens: ids 0..15999 (byte-level, so any text can be written)
BOS, EOS, USER, ASSISTANT, THINK, END_THINK, IMAGE, END_IMAGE = range(N_TEXT, N_TEXT + 8)
IMG0 = N_TEXT + 8                # image code c is token IMG0 + c
N_CODES = 4096                   # VQ codebook size
IMG_SIZE = 256                   # images are 256x256 RGB: the largest that still trains in 8 GB with a 4096-token window
IMG_TOKENS = 1024                # one 32x32 grid of codes per image
VOCAB_SIZE = 20160               # 20104 used, padded to a multiple of 64 for GPU speed
PATH = "checkpoints/tokenizer.json"
DRAW = ["Draw {}", "Make a picture of {}", "Generate an image of {}", "Can you draw {}?", "{}"]
RATE = "How hard is this task? Answer with one digit, 0 (easy) to 9 (very hard).\n\nTask: {}"
SEE = ["What is in this picture?", "Describe this image.", "What do you see?", "What's happening here?"]

_tok, _bytes = None, None


def _byte_chars():
    """The byte <-> printable-character table byte-level BPE uses (the standard GPT-2 scheme)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    rest = [b for b in range(256) if b not in bs]              # unprintable bytes map to chr(256), chr(257), ...
    return {**{chr(b): b for b in bs}, **{chr(256 + i): b for i, b in enumerate(rest)}}


def train(texts):
    """Learns Opal's text vocabulary from an iterator of strings and saves it to checkpoints/tokenizer.json."""
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=N_TEXT, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                     show_progress=True))
    assert t.get_vocab_size() <= N_TEXT
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    t.save(PATH)
    global _tok, _bytes
    _tok = _bytes = None


def _load():
    global _tok, _bytes
    if _tok is None:
        from tokenizers import Tokenizer
        if not os.path.exists(PATH):
            raise FileNotFoundError(f"{PATH} missing: run data.py first (it learns Opal's vocabulary)")
        _tok = Tokenizer.from_file(PATH)
        m = _byte_chars()
        _bytes = [bytes(m[ch] for ch in _tok.id_to_token(i)) if _tok.id_to_token(i) else b"" for i in range(N_TEXT)]
    return _tok


def encode_text(s):
    return _load().encode(s).ids if s else []


def encode_many(texts):
    return [e.ids for e in _load().encode_batch(texts)]


def token_bytes(t):
    """Raw bytes of one text token (may be part of a UTF-8 character; decode with an incremental decoder)."""
    _load()
    return _bytes[t]


def decode_text(ids):
    _load()
    return b"".join(_bytes[t] for t in ids if t < N_TEXT).decode("utf-8", "replace")


def encode_chat(messages, think=False):
    """messages: [{"role": "user"|"assistant", "content": str, "thinking": str?, "image": [1024 codes]?}].
    If the last message is the user's, ends with an open assistant turn ready for generation."""
    ids = [BOS]
    for m in messages:
        img = [IMAGE] + [IMG0 + c for c in m["image"]] + [END_IMAGE] if m.get("image") is not None else []
        if m["role"] == "user":
            ids += [USER] + img + encode_text(m.get("content") or "") + [EOS]
        else:
            ids += [ASSISTANT, THINK] + encode_text(m.get("thinking") or "") + [END_THINK]
            ids += img + encode_text(m.get("content") or "") + [EOS]
    if messages and messages[-1]["role"] == "user":
        ids += [ASSISTANT, THINK] + ([] if think else [END_THINK])   # thinking off = empty thought, as in non-reasoning data
    return ids
