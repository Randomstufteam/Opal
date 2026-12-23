"""Opal Video training clips: real, colour, CC0 video from the Internet Archive, cut into 5-second pieces.
  python video_prep.py list       data/opal_video/list.json: every candidate item (search only, nothing downloaded)
  python video_prep.py clips      data/opal_video/clips/*.mp4 + clips.jsonl: 5-second colour, moving, single-shot pieces
                                  (one per ~10 s of video, up to 12 per video)
  python video_prep.py check      checked.jsonl: vision check (real footage, no logos, safe) + hands/physics tags + captions
  python video_prep.py latents    data/opal_video/train/*.pt: Wan latents + umT5 caption reading, what train_video.py reads
Progress shows in the Opal Video monitor (python monitor.py, then /video).

Licenses (user, 2026-11-17: nothing with any license conditions; Commons blocked our downloads, so the Internet Archive):
only items whose license is exactly CC0 1.0. Not the "public domain mark" (mostly old film and government work, both
excluded by the user). Archive licenses are set by the uploader, so collections of TV, films, trailers, games, government
and broadcast footage are skipped, and so are titles that look like copies of someone else's work. The later vision check
drops anything showing broadcast graphics, logos or watermarks."""
import json, os, re, sys, time, urllib.error, urllib.parse, urllib.request
from opal.progress import Progress

OUT = "data/opal_video"
IA = "https://archive.org"
UA = {"User-Agent": "OpalVideoPrep/1.0 (training data collection)"}
# only the http:// spelling: the https:// one (~76K more items, 2026-11-17) is mostly reposts and rips even after every
# filter (Blu-ray movie rips, TV episodes, kids' shows, AI-made clips), so it's left out entirely
CC0 = {"http://creativecommons.org/publicdomain/zero/1.0/"}
SKIP_COLLECTIONS = {"usgovfilms", "FedFlix", "us_congress", "nasa", "television", "tvarchive", "classic_tv", "vhsvault",
                    "moviesandfilms", "feature_films", "feature_films_unsorted", "movie_trailers", "gamevideos", "deemphasize",
                    "newsandpublicaffairs", "community_media", "shawneecountyks", "bronxnetarchives", "audio_religion",
                    "audio_sermons", "audio_islamic", "spiritualityandreligion", "opensource_religionvideo", "mirrortube",
                    "television_inbox", "anime", "animationandcartoons", "music_videos", "podcasts-video", "prelinger"}
COPY = re.compile(r"\b(trailer|episode|season|full movie|movie|film|official|music video|vevo|lyrics?|anime|cartoon|"
                  r"disney|pixar|marvel|netflix|hbo|bbc|cnn|fox|nbc|abc|cbs|espn|nfl|nba|fifa|minecraft|fortnite|roblox|"
                  r"gameplay|let'?s play|walkthrough|screen ?record\w*|tutorial|webinar|lecture|sermon|meeting|podcast|"
                  r"karaoke|remix|cover|concert|live at|vhs|dvd|tv|s\d\de\d\d|maxpelis|saban|pbs|nickelodeon|airing|premiere|"
                  r"broadcast|recorded|videoplayback|xfire|y2mate|among us|gta|call of duty|mario|pok[eé]mon|sonic|"
                  r"transformers|power rangers|merrie melodies|looney|family guy|simpsons|full set|edc|amv|mmd|fan ?made|"
                  r"compilation|re-?upload|clip from|scene from|ost|soundtrack|ep\.? ?\d+|part \d+ of|news|interview|"
                  r"speech|conference|church|bible|jesus|worship|preach\w*|government|gobierno|candidat\w*|campaign|"
                  r"election|commercial|ad|advert\w*|promo\w*|show|hour|animation|second life|demo|flag of|s\d+ ?e\d+|"
                  r"series|intro|tom and jerry|king kong|top gear|doctor who|top \d+|ranked|kids'? ?wb|qubo|game|parody|"
                  r"performance|subtitulado|subbed|dubbed|lip ?sync|stray kids|k-?pop|mariah|science nation|nsf|nasa|noaa|mayor|"
                  r"council|wag the dog|free will|causal will|discussion|seminar|18\d\d|19[0-7]\d)s?\b", re.I)
# positive selection (user, 2026-11-17: strictest filter): the title or subject has to describe real camera footage
REAL = re.compile(r"\b(footage|b-?roll|stock|time-?lapse|drone|aerial|nature|wildlife|birds?|animals?|ocean|beach|waves?|"
                  r"sea|river|lake|waterfall|forest|woods|mountains?|snow|rain|storm|clouds?|sunset|sunrise|sky|city|street|"
                  r"traffic|trains?|walk(ing)?|hik(e|ing)|travel|trip|vacation|holiday|garden|flowers?|dogs?|cats?|horses?|"
                  r"farm|park|market|cooking|kitchen|hands?|craft|woodwork\w*|pottery|dance|dancing|skat\w+|surf\w*|bike|"
                  r"cycling|cars?|boats?|ships?|planes?|airport|fire|water|experiment|physics|slow ?motion|gopro|camera|"
                  r"home ?video|family|kids|children|wedding|birthday|christmas|fish(ing)?|insects?|bees?|butterfl\w+|"
                  r"zoo|harbou?r|bridge|road|desert|island|volcano|ice|juggl\w+|sports?|playing|swimming|running)\b", re.I)
ADULT = re.compile(r"\b(sex\w*|nud\w*|naked|porn\w*|erotic\w*|masturbat\w*|ejaculat\w*|genital\w*|penis|vagina\w*|"
                   r"breast\w*|nipple\w*|fetish\w*|bdsm|orgasm\w*|semen|anal|intercourse|topless|xxx|onlyfans)\b", re.I)
VIDEO = re.compile(r"\.(mp4|m4v|mov|webm|mkv|avi|mpe?g|ogv|wmv|flv|3gp)$", re.I)


def get(url, **params):
    url += "?" + urllib.parse.urlencode(params) if params else ""
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return json.load(r)
        except Exception:
            if attempt == 5:
                raise
            time.sleep(10 * 2 ** attempt)


def keep(it):
    """The license and title checks for one search result."""
    cs = it.get("collection") or []
    cs = {cs} if isinstance(cs, str) else set(cs)
    words = str(it.get("title") or "") + " " + str(it.get("subject") or "")
    return (it.get("licenseurl") in CC0 and not cs & SKIP_COLLECTIONS and not COPY.search(words + " " + it["identifier"])
            and not ADULT.search(words) and bool(REAL.search(words)))


def list_files():
    found, cur, seen = [], None, 0
    prog = Progress("video-list", 40_000)
    while True:
        p = {"q": "mediatype:movies AND (" + " OR ".join(f'licenseurl:"{u}"' for u in sorted(CC0)) + ")", "fields": "identifier,title,collection,licenseurl,subject",
             "count": 5000}
        d = get(f"{IA}/services/search/v1/scrape", **(p | ({"cursor": cur} if cur else {})))
        seen += len(d["items"])
        found += [{"id": it["identifier"], "title": str(it.get("title") or "")} for it in d["items"] if keep(it)]
        prog.update(seen, task=f"Checking licenses on the Internet Archive: {seen:,} items, {len(found):,} kept")
        cur = d.get("cursor")
        if not cur:
            break
        time.sleep(1)
    os.makedirs(OUT, exist_ok=True)
    json.dump(found, open(f"{OUT}/list.json", "w", encoding="utf-8"), ensure_ascii=False)
    prog.total = seen
    prog.update(seen, done=True, task=f"{len(found):,} items kept of {seen:,}")
    print(f"kept {len(found):,} of {seen:,} items", flush=True)


def pick(meta):
    """The smallest video file that's really at least 640x352 and landscape: derivatives count at their original's size
    (the Archive upscales small originals)."""
    files = meta.get("files", [])
    orig = {f["name"]: f for f in files if f.get("source") == "original"}
    best = None
    for f in files:
        o = orig.get(f.get("original"), f) if f.get("source") == "derivative" else f
        try:
            w, h, dur, size = float(o["width"]), float(o["height"]), float(f["length"]), int(f["size"])
        except (KeyError, TypeError, ValueError):
            continue
        if VIDEO.search(f["name"]) and w >= 640 and h >= 352 and w / h >= 1.3 and 6 <= dur <= 3600 and size < 1.5e9:
            if best is None or size < best[0]:
                best = (size, f["name"], dur)
    return best


W, H, FPS, FRAMES, PER_VIDEO = 640, 352, 8, 41, 12              # Wan TI2V: 41 frames -> 11 latent frames; one piece per ~10 s, up to 12


def fetch(url, dst):
    """One file at a time; when Commons says slow down (429/503) it waits as long as it's told, then longer each time."""
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(dst, "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b)
            return
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == 7:
                raise
            wait = max(int(e.headers.get("Retry-After") or 0), 30 * 2 ** attempt)
        except OSError:
            if attempt == 7:
                raise
            wait = 30 * 2 ** attempt
        print(f"  Commons asked to slow down: waiting {wait} s", flush=True)
        time.sleep(wait)


def judge(f):
    """Keep a piece only if it's colour, it moves, and it's one shot. Returns (reason or None, motion)."""
    import numpy as np
    x = f.astype(np.float32) / 255
    mx, mn = x.max(-1), x.min(-1)
    sat = float(((mx - mn) / (mx + 1e-3)).mean())
    g = x.mean(-1)
    d = np.abs(np.diff(g, axis=0)).mean((1, 2))               # how much each frame changes from the one before
    if sat < 0.12:
        return "black and white", 0
    if g.mean() < 0.06:
        return "too dark", 0
    if np.median(d) < 0.002:
        return "still", 0
    if d.max() > 0.08 and d.max() > 5 * np.median(d):
        return "scene cut", int(d.argmax())                   # where the cut is: the caller retries just after it
    return None, float(d.mean())


def starts(dur):
    """Where the pieces of a video start: evenly spaced, one per ~10 s, up to PER_VIDEO."""
    n = max(1, min(PER_VIDEO, int(dur // 10)))
    return [max(0.0, dur * (k + 0.5) / n - FRAMES / FPS / 2) for k in range(n)]


def cut(src, rec, n0, have=()):
    """5-second pieces at starts(dur), scaled and centre-cropped to 640x352 at 8 fps, skipping any already cut
    (`have`: their start times). A piece with a scene cut in it is tried once more, starting just after the cut."""
    import numpy as np, imageio_ffmpeg
    kept, dropped = [], []
    for t in starts(rec["dur"]):
        if any(abs(t - h) < 3 for h in have):
            continue
        for attempt in range(2):
            frames = imageio_ffmpeg.read_frames(src, input_params=["-ss", f"{t:.2f}"], output_params=[
                "-vf", f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}", "-frames:v", str(FRAMES)])
            next(frames)
            f = np.stack([np.frombuffer(b, np.uint8).reshape(H, W, 3) for b in frames])
            if len(f) < FRAMES:
                why, motion = "too short", 0
                break
            why, motion = judge(f)
            if why != "scene cut" or attempt:
                break
            t += (motion + 1) / FPS + 0.05                    # motion holds the cut's frame here
        if why:
            dropped.append(why); continue
        name = f"{n0 + len(kept):06d}.mp4"
        w = imageio_ffmpeg.write_frames(f"{OUT}/clips/{name}", (W, H), fps=FPS, codec="libx264", quality=None,
                                        output_params=["-crf", "18"], macro_block_size=1)
        w.send(None)
        for fr in f:
            w.send(fr.tobytes())
        w.close()
        kept.append({"clip": name, "id": rec["id"], "file": rec["file"], "title": rec["title"], "license": "CC0-1.0",
                     "t": round(t, 2), "motion": round(motion, 4)})
    return kept, dropped


def clips():
    """Download each listed video, cut its pieces, delete the download. Resumable: data/opal_video/done12.txt.
    Videos cut in the first run (4 pieces each, done.txt) get only their missing pieces; ones that gave nothing are skipped."""
    from collections import Counter
    recs = json.load(open(f"{OUT}/list.json", encoding="utf-8"))
    os.makedirs(f"{OUT}/clips", exist_ok=True)
    read = lambda p: set(open(p, encoding="utf-8").read().splitlines()) if os.path.exists(p) else set()
    done, first = read(f"{OUT}/done12.txt"), read(f"{OUT}/done.txt")
    have = {}
    if os.path.exists(f"{OUT}/clips.jsonl"):
        for r in map(json.loads, open(f"{OUT}/clips.jsonl", encoding="utf-8")):
            have.setdefault(r["id"], []).append(r["t"])
    log = open(f"{OUT}/clips.jsonl", "a", encoding="utf-8")
    n0 = len(os.listdir(f"{OUT}/clips"))
    why = Counter()
    prog = Progress("video-clips", len(recs))
    for i, rec in enumerate(recs):
        if rec["id"] in done:
            continue
        tmp, h = f"{OUT}/download.tmp", have.get(rec["id"], [])
        try:
            meta = {} if rec["id"] in first and not h else get(f"{IA}/metadata/{rec['id']}")
            best = pick(meta) if meta.get("metadata", {}).get("licenseurl") in CC0 else None   # re-checked: it may have changed
            if best and all(any(abs(t - x) < 3 for x in h) for t in starts(best[2])):
                kept, dropped = [], []                        # every piece already cut in the first run
            elif best:
                rec |= {"file": best[1], "dur": best[2]}
                fetch(f"{IA}/download/{rec['id']}/{urllib.parse.quote(best[1])}", tmp)
                kept, dropped = cut(tmp, rec, n0, h)
            elif rec["id"] in first:
                kept, dropped = [], []                        # gave nothing in the first run: not tried again
            else:
                kept, dropped = [], ["no usable video file"]
        except Exception as e:                                # a broken or vanished file: skip it, note why
            kept, dropped = [], [f"failed: {type(e).__name__}"]
        for k in kept:
            log.write(json.dumps(k, ensure_ascii=False) + "\n")
        log.flush()
        n0 += len(kept)
        why.update(dropped)
        with open(f"{OUT}/done12.txt", "a", encoding="utf-8") as f:
            f.write(rec["id"] + "\n")
        prog.update(i + 1, task=f"Cutting clips: video {i + 1:,} of {len(recs):,}, {n0:,} clips kept",
                    dropped=dict(why.most_common(6)))
        time.sleep(1)                                         # polite: never more than one download a second
    if os.path.exists(f"{OUT}/download.tmp"):
        os.remove(f"{OUT}/download.tmp")
    prog.update(len(recs), done=True, task=f"{n0:,} clips cut from {len(recs):,} videos")


CHECK = ("These are 4 frames, in order, from one 5-second video clip. Answer with JSON only, no other text:\n"
         '{"real": true if it is real camera footage (false for animation, cartoons, video games, screen recordings, slides, '
         'title cards or still photos), "animated": true if any of it is stop-motion, cut-out, cartoon, CGI or drawn, '
         '"moves": true if something in the scene clearly moves or the camera clearly moves, "talking": true if it is mostly '
         'a person sitting or standing and talking to the camera or an interviewer, "clean": true if there are no logos, watermarks, TV channel graphics, subtitles or '
         'captions burned in, "safe": true if there is no nudity, sexual content or gore, "hands": true if a person\'s hands '
         'are clearly visible doing something, "physics": true if something falls, pours, splashes, bounces, rolls, '
         'collides, flows or breaks, "caption": one paragraph of at most 60 words, like a prompt for a video generator: the '
         'subject, what moves and how, the camera movement, the setting and the lighting}')


def nanogpt_key():
    """The user's NanoGPT key: this process's environment, else their saved Windows one (jobs started earlier lack it)."""
    k = os.environ.get("NANOGPT_API_KEY")
    if not k and os.name == "nt":
        import winreg
        try:
            k = winreg.QueryValueEx(winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment"), "NANOGPT_API_KEY")[0]
        except OSError:
            pass
    return k


def check(port=8093, par=4, model="qwen3.5-4b"):
    """Opal's picture reader looks at 4 frames of every clip: drops animation, screen recordings, slides, logos and
    watermarks, broadcast graphics and anything unsafe; tags hands and physics; writes the caption. Resumable."""
    import base64, io, subprocess, imageio_ffmpeg
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    recs = [json.loads(x) for x in open(f"{OUT}/clips.jsonl", encoding="utf-8")]
    path = f"{OUT}/checked.jsonl"
    done = {json.loads(x)["clip"] for x in open(path, encoding="utf-8")} if os.path.exists(path) else set()
    todo = [r for r in recs if r["clip"] not in done]
    key = nanogpt_key()
    # with the key: NanoGPT's Qwen3.8-27B (Apache 2.0, the user's captioning pick 2026-11-15), 16 at once; else the local 4B
    api = os.environ.get("OPAL_CAPTION_API", "qwen/qwen3.8-27b") if key else ""
    url = "https://nano-gpt.com/api/v1/chat/completions" if api else f"http://127.0.0.1:{port}/v1/chat/completions"
    head = {"Content-Type": "application/json"} | ({"Authorization": "Bearer " + key} if api else {})
    par = 16 if api else par
    server = None if api else subprocess.Popen([os.path.join("tools", "llama.cpp", "llama-server.exe"), "-m", f"models/{model}-q8_0.gguf",
                               "--mmproj", f"models/{model}-mmproj-f16.gguf", "-ngl", "99", "-fa", "on", "-c", str(4096 * par),
                               "-np", str(par), "--host", "127.0.0.1", "--port", str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def ask(r):
        fr = list(imageio_ffmpeg.read_frames(f"{OUT}/clips/{r['clip']}"))[1:]
        imgs = []
        for b in (fr[0], fr[13], fr[27], fr[-1]):
            buf = io.BytesIO()
            Image.frombytes("RGB", (W, H), b).save(buf, "JPEG", quality=88)
            imgs.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
        body = {"messages": [{"role": "user", "content": imgs + [{"type": "text", "text": CHECK}]}], "max_tokens": 220,
                "temperature": 0.3, "chat_template_kwargs": {"enable_thinking": False}} | ({"model": api} if api else {})
        for attempt in range(5 if api else 3):
            try:
                req = urllib.request.Request(url, json.dumps(body).encode(), head)
                text = json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]["content"]
                v = json.loads(text[text.index("{"):text.rindex("}") + 1])
                return r, {k: v.get(k) for k in ("real", "animated", "moves", "talking", "clean", "safe", "hands", "physics")} | {"caption": " ".join(str(v.get("caption", "")).split())}
            except Exception:
                if attempt == (4 if api else 2):
                    return r, None                            # unreadable answer: the clip is left out
                time.sleep(2 ** attempt)

    try:
        for _ in range(0 if api else 180):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
            except Exception:
                time.sleep(1)
        prog = Progress("video-check", len(recs))
        from collections import Counter
        why, n = Counter(), len(done)
        with open(path, "a", encoding="utf-8") as out, ThreadPoolExecutor(par) as pool:
            for r, v in pool.map(ask, todo):
                why_not = ("unreadable" if not v else "not real footage" if v["real"] is not True or v["animated"] is not False
                           else "nothing moves" if v["moves"] is not True else "talking head" if v["talking"] is not False
                           else "logo or graphics" if v["clean"] is not True else "unsafe" if v["safe"] is not True
                           else "no caption" if len(v["caption"]) < 20 else None)
                ok = why_not is None
                why.update([why_not] if why_not else [])
                out.write(json.dumps({"clip": r["clip"], "ok": ok, **(v or {})}, ensure_ascii=False) + "\n"); out.flush()
                n += 1
                if n % 4 == 0:
                    prog.update(n, task=f"{'NanoGPT Qwen3.8-27B' if api else 'Opal'} is checking and captioning clips: {n:,} of {len(recs):,}", dropped=dict(why.most_common(5)))
        prog.update(n, done=True, task=f"{n:,} clips checked")
    finally:
        if server:
            server.terminate()


WAN = "models/fastwan2.2-ti2v-5b"                               # its compressor and text reader are the same as plain Wan 2.2's
PREVIEW_PROMPTS = ["A golden retriever runs across a sunny park and catches a red ball in its mouth, the camera tracking alongside.",
                   "Close-up of a person's hands kneading bread dough on a floured wooden table, then folding it over.",
                   "A glass of water tips over on a kitchen counter and the water splashes and spreads across the surface.",
                   "A surfer rides a large wave at sunset, spray flying, filmed from the beach with a slow pan."]


def latents():
    """What training reads: each passed clip as Wan latents (48 x 11 x 22 x 40) + its caption read by umT5, one file per
    clip in data/opal_video/train/. The text reader is stored unpadded; training pads with zeros to 512 as Wan does."""
    import numpy as np, torch, imageio_ffmpeg
    from diffusers import AutoencoderKLWan
    from transformers import AutoTokenizer, UMT5EncoderModel
    from torchao.quantization import Int8WeightOnlyConfig
    from transformers import TorchAoConfig
    os.makedirs(f"{OUT}/train", exist_ok=True)
    checked = [json.loads(x) for x in open(f"{OUT}/checked.jsonl", encoding="utf-8")]
    motion = {r["clip"]: r["motion"] for r in map(json.loads, open(f"{OUT}/clips.jsonl", encoding="utf-8"))}
    todo = [c for c in checked if c["ok"] and not os.path.exists(f"{OUT}/train/{c['clip'][:-4]}.pt")]
    prog = Progress("video-latents", 2 * len(todo) + 1)
    vae = AutoencoderKLWan.from_pretrained(WAN, subfolder="vae", torch_dtype=torch.bfloat16).to("cuda").eval()
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).cuda()
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).cuda()
    lat = {}
    for n, c in enumerate(todo):
        fr = np.stack([np.frombuffer(b, np.uint8).reshape(H, W, 3) for b in list(imageio_ffmpeg.read_frames(f"{OUT}/clips/{c['clip']}"))[1:]])
        x = torch.from_numpy(fr).cuda().permute(3, 0, 1, 2)[None].to(torch.bfloat16) / 127.5 - 1     # 1, 3, 41, 352, 640
        with torch.no_grad():
            z = vae.encode(x).latent_dist.mode()
        lat[c["clip"]] = ((z.float() - mean) / std)[0].to(torch.bfloat16).cpu()
        if n % 8 == 0:
            prog.update(n, task=f"Compressing clips for training: {n:,} of {len(todo):,}")
    del vae; torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(WAN, subfolder="tokenizer")
    te = UMT5EncoderModel.from_pretrained(WAN, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="cuda",
                                          quantization_config=TorchAoConfig(Int8WeightOnlyConfig())).eval()

    def embed(text):
        t = tok([text], padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_tensors="pt")
        with torch.no_grad():
            e = te(t.input_ids.cuda(), t.attention_mask.cuda()).last_hidden_state[0]
        return e[:int(t.attention_mask.sum())].to(torch.bfloat16).cpu()

    torch.save({"empty": embed(""), "prompts": PREVIEW_PROMPTS, "embeds": [embed(p) for p in PREVIEW_PROMPTS]}, f"{OUT}/train_extra.pt")
    for n, c in enumerate(todo):
        torch.save({"lat": lat[c["clip"]], "emb": embed(c["caption"]), "caption": c["caption"], "hands": bool(c["hands"]),
                    "physics": bool(c["physics"]),
                    "motion": motion.get(c["clip"], 0.0)}, f"{OUT}/train/{c['clip'][:-4]}.pt")
        if n % 16 == 0:
            prog.update(len(todo) + n, task=f"Reading captions for training: {n:,} of {len(todo):,}")
    prog.update(2 * len(todo) + 1, done=True, task=f"{len(os.listdir(f'{OUT}/train')):,} clips ready for training")


if __name__ == "__main__":
    # self-check of the license and file rules on hand-made records
    ok = {"identifier": "x", "title": "Waves at the beach", "collection": ["opensource_movies"], "licenseurl": min(CC0)}
    assert keep(ok)
    assert not keep({**ok, "licenseurl": "http://creativecommons.org/publicdomain/mark/1.0/"})
    assert not keep({**ok, "collection": ["opensource_movies", "usgovfilms"]})
    assert not keep({**ok, "title": "Nude beach"}) and not keep({**ok, "title": "Movie trailer 2"})
    assert not keep({**ok, "title": "Bach Magnificat"}) and not keep({**ok, "title": "Transformers beach episode"})
    small = {"files": [{"name": "a.3gp", "source": "original", "width": "320", "height": "176", "length": "60", "size": "5"},
                       {"name": "a.mp4", "source": "derivative", "original": "a.3gp", "width": "655", "height": "360",
                        "length": "60", "size": "9"}]}
    assert pick(small) is None                                     # an upscaled copy of a tiny original
    assert pick({"files": [{"name": "b.mov", "source": "original", "width": "1920", "height": "1080", "length": "60",
                            "size": "900"}, {"name": "b.mp4", "source": "derivative", "original": "b.mov", "width": "640",
                            "height": "360", "length": "60", "size": "90"}]})[1] == "b.mp4"
    {"list": list_files, "clips": clips, "check": check, "latents": latents}[sys.argv[1]]()
