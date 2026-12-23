"""Opal Image data prep (run once, before train_image.py):
  data/opal_image/pics/NNNNN.jpg   512x512 public-domain photos chosen by caption: hands, crowds, text, all three, general
  data/opal_image/kinds.json       which of those groups each picture is in;  sources.json  each photo's Flickr link
  data/opal_image/captions.json    empty lists (no human captions are trained on)
  data/opal_image/train_captions.json   Opal Flash 1's detailed caption, then its first sentence as a short one
  data/opal_image/latents.npy      FLUX.2 klein VAE latents, bf16 (N, 128, 32, 32)
  data/opal_image/text.u16 + text_index.json   klein's text embeddings, bf16, unpadded (tokens, 7680)
  data/opal_image/preview.pt       embeddings of the fixed before/after prompts + the empty prompt
Text embeddings are stored without the 512-token padding (only the prompt's real tokens): ~60x less disk, no prompt
length limit, and the same unpadded form is used when Opal draws, so training and drawing match."""
import argparse, json, os, random, re, subprocess, sys
import numpy as np, torch
from PIL import Image
from opal.progress import Progress

BASE = "models/flux2-klein-base-4b"
OUT = "data/opal_image"
LAYERS = (9, 18, 27)                    # klein reads these 3 hidden layers of its text reader
PREVIEW = ["a close-up photo of two hands tying the laces of a red sneaker",
           "a shop sign that says \"OPAL BAKERY\" above a small storefront at dusk",
           "a crowded city street market on a sunny afternoon, many people walking",
           "portrait photo of an old fisherman with a grey beard, soft window light",
           "a golden retriever puppy running through autumn leaves in a park",
           "a mountain lake at sunrise with mist over the water"]

# the targeted mix (user, 2026-11-13): klein's weak spots, plus ordinary photos so normal pictures don't drift
MIX = {"all3": 2_000, "hands": 6_000, "crowds": 6_000, "text": 6_000, "general": 4_000}
# Photos: Megalith-10m, Flickr photos marked CC0 / Public Domain Mark / no known copyright restrictions (US Government
# work is dropped by scan_photos.py: public domain only in the US), so nothing to credit (user, 2026-11-15: no COCO/TextCaps, no credit file). Picked by CaptionEmporium's short
# captions, which are CC BY-SA: used only to choose photos, never trained on. Opal Flash 1 writes the training captions.
SRC, KEY, ROWS = "CaptionEmporium/flickr-megalith-10m-internvl2-multi-caption", "caption_internlm2_short", 1_500_000
OLD = re.compile(r"\b(black[- ]and[- ]white|monochrome|sepia|grayscale|greyscale|vintage|historic\w*|antique|painting|drawing|"
                 r"illustration|engraving|etching|sketch|lithograph|woodcut|manuscript|map|sculpture|statue)\b")   # old archive scans, art
CROWD = re.compile(r"\b(crowds?|crowded|group of (people|men|women|kids|children|students|players)|many people|lots of "
                   r"people|large group|busy (street|market|sidewalk|city|intersection)|audience|spectators|marketplace|"
                   r"parade|festival|protest\w*|rally|marathon|fans|throng|people (walking|standing|gathered|lined))\b")
HAND = re.compile(r"\b(hands?|fingers?|thumbs?|fist|palm)\b")
HOLD = re.compile(r"\b(holding|holds|gripping|grabbing|typing|texting|peeling|knitting|writing|cutting|clapping|waving)\b")
SIGN = re.compile(r"\b(signs?|banners?|posters?|billboards?|placards?|reads|says|written|words?|letters|logo|label)\b")

a = argparse.ArgumentParser()
a.add_argument("--scale", type=float, default=1.0)            # e.g. 0.001 for a quick test run
a.add_argument("--download-only", action="store_true")        # stop after the photos, so they can be license-checked first
a = a.parse_args()
MIX = {k: max(1, round(v * a.scale)) for k, v in MIX.items()}
os.makedirs(f"{OUT}/pics", exist_ok=True)
N = sum(MIX.values())
prog = Progress("image-prep", 4 * N)


META = {}                                                      # url -> (Flickr page, exif, short caption), for the scan


def choose():
    """Pass 1, captions only (fast): sort every photo into one group by what its captions mention.
    Returns {url: group}, 80% spare per group for dead links and photos that fail the scan. Priority all3 > hands > crowds > text > general, each photo once."""
    from datasets import load_dataset
    rows = {}                                                  # url -> (crowd, hand, hold, sign)
    rejected = set(json.load(open(f"{OUT}/rejected.json"))) if os.path.exists(f"{OUT}/rejected.json") else set()
    prog.update(0, task="Sorting public-domain photos by their captions")
    for r_i, r in enumerate(load_dataset(SRC, streaming=True, split="train", columns=[KEY, "url_highres", "url_source", "exif", "width", "height"])):
        if r_i >= ROWS:
            break
        t = (r[KEY] or "").lower()
        if min(r["width"] or 0, r["height"] or 0) < 512 or OLD.search(t) or r["url_highres"] in rejected:
            continue                                           # too small for 512, not a modern photo, or failed scan_photos.py
        META[r["url_highres"]] = (r["url_source"], r["exif"], r[KEY] or "")   # exif kept as text: parsed only if picked
        rows[r["url_highres"]] = (bool(CROWD.search(t)), bool(HAND.search(t)), bool(HOLD.search(t)), bool(SIGN.search(t)))
    rnd, used, pick = random.Random(0), set(), {}
    def take(group, tiers):                                    # fill a group tier by tier, best matches first
        for tier in tiers:
            got = [k for k, f in rows.items() if k not in used and tier(*f)]
            rnd.shuffle(got)
            for k in got[:int(MIX[group] * 1.8) - sum(g == group for g in pick.values())]:   # spares: ~30% fail the scan or are gone
                pick[k] = group; used.add(k)
    take("all3", [lambda c, h, o, s: c and s and (h or o),                    # all three
                  lambda c, h, o, s: (c and s) or (s and h),                  # then the closest pairs
                  lambda c, h, o, s: c + s + (h or o) >= 2])
    take("hands", [lambda c, h, o, s: h, lambda c, h, o, s: o])
    take("crowds", [lambda c, h, o, s: c])
    take("text", [lambda c, h, o, s: s])
    take("general", [lambda c, h, o, s: not (c or h or o or s)])
    return pick


def square(img, size=512):
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return img.resize((size, size), Image.LANCZOS)


# ---- 1. pictures ----
if not os.path.exists(f"{OUT}/captions.json"):
    import io, urllib.request
    from concurrent.futures import ThreadPoolExecutor
    pick = choose()
    from scan_photos import oembed, problems
    def get(url):                                              # pass 2: fetch a chosen photo; None if dead or it fails the scan
        page, exif, cap = META[url]
        try:
            if problems(oembed(page), json.loads(exif or "{}"), cap):
                return None
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "OpalImagePrep/1.0"}), timeout=30) as r:   # Flickr refuses "Mozilla/5.0"
                img = Image.open(io.BytesIO(r.read()))
            return square(img) if min(img.size) >= 512 else None
        except Exception:
            return None
    urls, kinds, n = [], [], 0
    with ThreadPoolExecutor(16) as pool:
        for group in MIX:
            want = [u for u, g in pick.items() if g == group]
            for u, img in zip(want, pool.map(get, want)):
                if kinds.count(group) >= MIX[group]:
                    break                                      # full: the spares it already fetched are dropped
                if img is None:
                    continue
                img.save(f"{OUT}/pics/{n:05d}.jpg", quality=95)
                urls.append(u); kinds.append(group); n += 1
                if n % 50 == 0:
                    prog.update(n, task=f"Downloading the chosen public-domain photos: {n:,} of {N:,}")
            assert kinds.count(group) == MIX[group], f"only {kinds.count(group)} {group} photos downloaded"
    json.dump(kinds, open(f"{OUT}/kinds.json", "w"))
    json.dump(urls, open(f"{OUT}/sources.json", "w"))         # where each photo came from (public domain: no credit needed)
    json.dump([[] for _ in urls], open(f"{OUT}/captions.json", "w"))   # no human captions: Opal Flash 1 writes them
if a.download_only:
    sys.exit(print("photos downloaded:", len(json.load(open(f"{OUT}/kinds.json")))))
caps = json.load(open(f"{OUT}/captions.json"))
N = len(caps)
print("groups:", {k: json.load(open(f"{OUT}/kinds.json")).count(k) for k in MIX}, flush=True)

# ---- 2. latents (VAE, ~0.2 GB) ----
if not os.path.exists(f"{OUT}/latents.npy"):
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline
    vae = AutoencoderKLFlux2.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.bfloat16).cuda().eval()
    pipe = Flux2KleinPipeline(scheduler=None, vae=vae, text_encoder=None, tokenizer=None, transformer=None)
    out = np.lib.format.open_memmap(f"{OUT}/latents.part.npy", "w+", np.uint16, (N, 128, 32, 32))
    with torch.no_grad():
        for i in range(0, N, 8):
            x = torch.stack([torch.from_numpy(np.asarray(Image.open(f"{OUT}/pics/{j:05d}.jpg"))).permute(2, 0, 1)
                             for j in range(i, min(i + 8, N))]).cuda().to(torch.bfloat16) / 127.5 - 1
            z = pipe._encode_vae_image(x, generator=None)          # patchified + normalized, as the pipeline does
            out[i:i + len(z)] = z.cpu().view(torch.uint16).numpy()
            if i % 200 == 0:
                prog.update(N + i, task=f"Turning pictures into FLUX latents: {i:,} of {N:,}")
    out.flush(); del out, vae, pipe
    os.replace(f"{OUT}/latents.part.npy", f"{OUT}/latents.npy")
    torch.cuda.empty_cache()

# ---- 3. Opal Flash 1 writes a detailed caption for each picture (recaption.py resumes if stopped) ----
if not os.path.exists(f"{OUT}/train_captions.json"):
    subprocess.run([sys.executable, "recaption.py", "--key", "image-prep", "--at", str(2 * N), "--of", str(4 * N)], check=True)
    prog = Progress("image-prep", 4 * N)                      # re-read: recaption.py wrote progress meanwhile
    opal = {}
    for line in open("data/opal_image/opal_captions.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line); opal[r["i"]] = r["caption"]
    assert len(opal) == N, f"only {len(opal)} of {N} pictures captioned"
    # detailed caption + its first sentence as the short one (train_image.py uses short ones 40% of the time)
    short = lambda c: re.split(r"(?<=[.!?])\s", c.strip(), maxsplit=1)[0]
    json.dump([[opal[i]] + ([short(opal[i])] if short(opal[i]) != opal[i].strip() else []) + cs for i, cs in enumerate(caps)],
              open(f"{OUT}/train_captions.json", "w"))
caps = json.load(open(f"{OUT}/train_captions.json"))           # [Opal's caption, then the original human ones]

# ---- 4. text embeddings (klein's Qwen3 reader, cut to 28 of 36 layers: layer 27 is the last one read) ----
if not os.path.exists(f"{OUT}/text_index.json"):
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    tok = AutoTokenizer.from_pretrained(BASE, subfolder="tokenizer")
    # 28 layers so hidden_states[27] is a plain layer output, not the final-norm one; fits 8 GB in bf16
    te = Qwen3ForCausalLM.from_pretrained(BASE, subfolder="text_encoder", num_hidden_layers=28,
                                          torch_dtype=torch.bfloat16, device_map="cuda").eval()

    @torch.no_grad()
    def embed(prompt):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt", truncation=True, max_length=512).input_ids.cuda()
        hs = te.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        return torch.cat([hs[k][0] for k in LAYERS], dim=-1).cpu()     # (L, 3*2560), same layout as the pipeline

    torch.save({"prompts": PREVIEW, "embeds": [embed(p) for p in PREVIEW], "empty": embed("")}, f"{OUT}/preview.pt")
    index, pos = [], 0                                        # index[pic][cap] = [start, length] in text.u16
    with open(f"{OUT}/text.part", "wb") as f:
        for i, cs in enumerate(caps):
            row = []
            for c in cs:
                e = embed(c)
                f.write(e.view(torch.uint16).numpy().tobytes())
                row.append([pos, len(e)]); pos += len(e)
            index.append(row)
            if i % 100 == 0:
                prog.update(3 * N + i, task=f"Reading captions with klein's text reader: {i:,} of {N:,}")
    os.replace(f"{OUT}/text.part", f"{OUT}/text.u16")
    json.dump(index, open(f"{OUT}/text_index.json", "w"))

prog.update(4 * N, done=True, task=f"Ready: {N:,} pictures")
print("Opal Image data ready:", N, "pictures")
