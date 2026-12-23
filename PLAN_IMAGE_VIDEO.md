# Opal Image and Opal Video: the agreed plan

Decided 2026-11-11. Opal Image starts **as soon as Opal 1 is done** (Full, then 256K); it doesn't wait for Opal 1.5
and isn't built from it. Order: **Opal 1** → **Opal Image** → **Opal Video** → **Opal 1.5** → **Opal Code**.

**Changed 2026-11-13 (user): Opal's chat model is now built on Qwen3.5-4B** (Apache 2.0, run at Q8, 262K context
reportedly native), branded Opal, fine-tuned on the 4060. The from-scratch Opal training was stopped; its saved
versions stay on disk. "Opal" as the text reader for Image and Video below now means this Qwen-based Opal.
Every built-on model (Qwen3.5-4B, FLUX klein, Wan, add-ons) ships with its license, its NOTICE/copyright text and a
note that it was modified; the Qwen name and logo aren't used as branding.

**Two chat models (user, 2026-11-13):**
- **Opal (everyone): Qwen3.5-4B at Q8, 64K context.** Test on the 4060: 3.9 GB of VRAM loaded, ~32 KB more per
  token of context (4.97 GB at 32K, so ~6 GB at 64K), good answers. Speed was ~9 tokens/s only because the fast
  Gated DeltaNet kernels (flash-linear-attention, causal-conv1d) weren't installed; fix that or run via llama.cpp next.
- **Opal Pro (later, paid tier): Ternary Bonsai 2 27B** (PrismML, Apache 2.0, from Qwen3.8-27B; ~5.9 GB file,
  reported ~95% of the full 27B's scores), 64K context or more if it fits. Needs its own fit/speed test on the 4060
  (community estimates 7–10 GB, so 64K may be tight). Swapped in instead of the 4B: one chat model on the card at a time.
- Both keep web search, thinking levels (budgets are caps, not targets) and ultra agents.
- **Context stays 64K for both, memory at full precision (user, 2026-11-13).** No head sharing, no 4- or 8-bit
  memory. Runs through llama.cpp (b12366, `tools/llama.cpp`), 4B converted to Q8_0 GGUF (`models/qwen3.5-4b-q8_0.gguf`).
  Measured on the 4060: ~48 tokens/s short chats, ~37 at 32K, ~31 at 64K (was ~9 in plain PyTorch); found a hidden
  code in 56K tokens. (Tested and dropped: 128K with 8-bit memory, 22 tokens/s, 7.4 GB in use.)
- **Changed 2026-11-16 (user):** 128K with an 8-bit KV cache for Opal 1 / Flash / Flash Super (short chats: 42.2 tok/s,
  same as 64K full precision, which at 128K spills to 23.4); Opal Power 64K with a 4-bit cache (30.8 tok/s; at full
  precision it spilled off the card, 5.4); Nano 8K full precision. Extra High / Ultra thinking caps 120K.
- Bonsai 2 27B on 8 GB: the 5.95 GB PTQ1_0 file needs PrismML's llama.cpp fork (stock llama.cpp needs the 7.63 GB
  Q2_0, too big). 64 layers, ~75% linear attention; its context on 8 GB is probably well under 64K: test it.
- **Wired in (2026-11-13):** `server.py` starts llama-server (port 8090) with the 4B, its picture reader
  (`models/qwen3.5-4b-mmproj-f16.gguf`, on the CPU) and 64K; ~6.7 GB of VRAM in use. Thinking caps are enforced by
  llama.cpp (`thinking_budget_tokens`). "Opal" identity comes from a one-line system prompt: no training needed.
  Sampling is Qwen's own (temperature 1.0, presence penalty 1.5): lower settings looped for 20K thinking tokens.
  License files: `LICENSE-Qwen`, `NOTICE`, `tools/llama.cpp/LICENSE-llama.cpp`.
- **Opal Flash = Qwen3.5-2B, Opal Flash Super = Qwen3.5-0.8B** (user, 2026-11-13; picked over SmolLM2 1.7B/360M,
  which can't think or see pictures). Both Q8 with picture readers in `models/`; chosen in the chat box's model menu,
  one model on the card at a time (switching takes a few seconds). Opal and Opal Pro stay as they are.
- Long chats: past half the 64K window, older turns are replaced by Opal's own summary (server.py `compact`).

## Rules for both
- Built **on existing open AI models, not from scratch**. Free licenses only (Apache 2.0 or similar that allows commercial use); every add-on model's license is checked first.
- **15 days of training at most** for each, including data prep and testing. Whatever doesn't fit becomes a later update.
- **8-bit** for running. Training uses **LoRA** (a small add-on trained on top of the base model).
- Opal chat writes the description and **hands the job to** Opal Image or Opal Video. Only one big model sits on the
  graphics card at a time, and none of them run while training is using the card.
- GQA shared heads and YaRN are for token models (Opal 1, 1.5, Code). They don't apply here: FLUX and Wan are built differently.

## Before building each one: a short test
1. Does it fit on the 8 GB RTX 4060 (running in 8-bit, and LoRA training)? No cloud GPUs: if it's too tight, shrink the settings.
2. Measure the real speed (replaces the ~ estimates below).
3. Make a fixed set of sample pictures/videos **before** training, and again **after**, to compare side by side.

## Opal Image
| | |
|---|---|
| Built on | **FLUX.2 [klein] 4B** (Apache 2.0). Not the 9B: that one is non-commercial |
| Running | 8-bit |
| Text reader (decided 2026-11-12) | **Opal itself**, as for Opal Video: a small translator add-on turns Opal's numbers into the kind klein's own ~4 GB text reader gives, trained by copying that reader on thousands of prompts (text only, hours), then fine-tuned during the LoRA training. Opal reads the prompt on the processor. klein's reader is used only in training and isn't shipped. Same risk: long, detailed prompts may be followed less exactly; the before/after picture set checks it |
| Resolution | **Four quality levels (user, 2026-11-13): Fast 512² (0.25 MP), Standard 1024² (1 MP), High ~1440² (2 MP), Maximum 2048² (4 MP)**, all drawn natively by klein. Trained at 512 px only: the LoRA carries over to every size. Maximum needs a tiled picture decode on 8 GB. Time each level on the 4060 after training. **Plus upscaling up to 4K (user, 2026-11-13)**: an upscaler doubles a picture (e.g. 2048² → 4096², or 3840×2160 widescreen), run in tiles on 8 GB. Candidates: Real-ESRGAN (BSD-3) or SwinIR (Apache 2.0); confirm each license from its own repo; avoid non-commercial ones such as 4x-UltraSharp |
| Speed (est.) | ~5–15 s per picture at 512 px, ~15–40 s at 1024 px |
| Training | ~5–10 days of LoRA (within the 15): Opal's style, the user's preferences, real photos mixed in, plus extra pictures of klein's weak spots |
| Expected quality | About FLUX klein 4B level from day one, a bit better on its weak spots after training |

Weak spots trained on purpose, with real pictures that show each one: hands (photos of hands holding and doing things:
improves somewhat), small text inside pictures (signs, labels, posters, with the exact text in the description:
improves somewhat for short words, long sentences stay hard), crowded scenes (busy streets, groups of people: improves
a little). Checked with the same before/after picture set.

Dropped: the older idea of a token-based Opal Image trained from Opal 1 (64×64 tokens per 512 px picture, a new image
tokenizer, and days of FLUX-drawn example pictures).

## Opal Video
**Decided 2026-11-18 (user), replaces FastWan below:** runs on **plain Wan 2.2 TI2V-5B + NVIDIA's LongLive-Plug
add-ons** (few-step at 1.0 + guidance at 0.5, 4 steps, Wan's UniPC sampler, shift 5; Apache 2.0 weights and code,
`models/longlive-plug/` with LICENSE + THIRD_PARTY_NOTICES). They're built on the plain base, so our add-on stacks
on them without the FastWan mismatch. Tested at step 4,000 (`check_video_fast.py --fps 16 --plug`, 4 clips in 4 min,
same as FastWan): sharper, less blur on hands and legs, and water now spills over the glass (it still doesn't tip);
colours are punchier. Caveat: NVIDIA trained them on VidProM prompts, which are non-commercial (CC-BY-NC), though the
weights themselves are released as Apache 2.0. Next (user): the Opal Image recipe (train on the base, use on the
sped-up version), then maybe SVI-Pro 5B for long clips, then our own physics/hand-motion add-on.
**Kandinsky 5/6 Lite rejected (2026-11-18):** Tencent HunyuanVideo VAE + MMAudio (CC-BY-NC) inside. SkyReels-V2
(Skywork license) and LatentSync 1.6 (OpenRAIL++) aren't Apache either. 14B doesn't fit 8 GB + 15 GB RAM.

**Decided 2026-11-17 (user), these replace the table where they differ:**
- Built on **FastWan2.2-TI2V-5B-FullAttn** (FastVideo, Apache 2.0, from Wan 2.2 TI2V-5B, 3 rounds), pinned revision in
  `models/fastwan2.2-ti2v-5b/REVISION.txt`. **Runs in FP8** (~5 GB; the 4060 does FP8 maths natively). 6-bit only if
  training doesn't fit in 8 GB with the 8-bit base.
- **Text reader: Wan's own umT5, shipped** (8-bit, on the processor), as Opal Image ships klein's. No Opal translator.
- **Clips: public domain / CC0 only, no conditions of any kind (user): no credit, no share-alike, no dual-licensed
  files, no US Government work; mostly colour** (black-and-white old film, animations, screen recordings dropped).
  Source (user, 2026-11-17): **Internet Archive, CC0 1.0 only, strictest filter.** Commons blocked our video downloads
  (HTTP 429: its bot rules want contact details, which the user chose not to give). The Archive's licenses are set by
  uploaders and about a third of "CC0" items are rips, so `video_prep.py` keeps only items whose title or subject
  describes real camera footage and skips TV, film, game, music, government, news, lecture and church collections and
  titles (1,477 of 36,908 items kept). Not the "public domain mark". Opal's picture reader then drops any clip that
  isn't real footage, is animated, shows logos, watermarks or broadcast graphics, is a talking head, doesn't move, or is unsafe.
  Some risk remains (a mislabelled clip with no visible branding); the records (item id and file per clip) are kept.
  More clips (user, 2026-11-17: "find as many as you can", without memorising): up to 12 pieces per video (one per
  ~10 s) instead of 4, and a piece with a scene cut is retried just after the cut. The Archive's other CC0 spelling
  (https://, ~76K more items) was tried and left out: even after filtering it was Blu-ray rips, TV episodes, kids' shows
  and AI-made clips. Other clean sources would need the user's details: Commons (contact in the downloader's name),
  Flickr or Vimeo CC0 videos (a free API key).
- **Learning, not memorising (train_video.py):** steps follow the data (4 passes over the clips), mirrored clips,
  dropout in the add-on, a check score on held-back clips, and the best-scoring version is kept; training stops early
  once that score stops improving. So the 15-day budget shrinks with the data (estimate ~5–6 days for all parts).
- **Sound** stays as planned: ready-made sound-effect, voice, music and lip-sync models added after the video is made,
  no training, so the clips' own audio isn't kept. Each model's license is checked with the user before it's picked.
- **Test clips during training are made on FastWan at 3 rounds** (`check_video_fast.py`, between training runs: the
  two models don't fit on the card together). The "before" set (2026-11-17): good picture quality; the dog walks
  instead of running and the tipping glass stays upright, which are the fast-motion and physics weak spots.
- **Editing includes cutting things out**: select something in the video and remove it (filled with what's behind it)
  or change it; everything else untouched.
- **The add-on trains on plain Wan 2.2 TI2V-5B and is used on FastWan** (user, 2026-11-17), as Opal Image trained on
  klein base and runs on the 4-step klein: training a sped-up model directly undid its speed-up.
- **Fit test (2026-11-17, `video_fit_test.py`):** 8-bit base + rank-32 LoRA (80.6M) + 8-bit Adam, one 360p 5 s clip at
  8 fps: **6.66 GB peak, 4.7 s/step** (~18K steps a day).
- Speed target stays **8–12 min per minute of HD video**.
- Old training data deleted for space (2026-11-17); Opal Image's source records kept in `data/opal_image_records`.

| | |
|---|---|
| Built on | **Wan 2.2 TI2V-5B in 8-bit** (Apache 2.0; text and picture to video, 720p/24 fps native). |
| Text reader (decided 2026-11-12) | **Opal itself, not umT5.** Opal is already installed for chat, so a second ~6 GB language model is wasted space. Wan only understands umT5's numbers, so a small translator add-on (a few million numbers) turns Opal's numbers into umT5-like ones: first trained by copying umT5's output on thousands of prompts (text only, hours), then fine-tuned along with the main video training (no extra days). Opal reads the prompt on the processor, so it doesn't compete with Wan for the graphics card. umT5 is used only during training, as the thing to copy, and isn't shipped. Risk: Opal uses ~170M numbers per word (640 wide) vs umT5's ~5.7B (4,096 wide), so long, detailed prompts may be followed less exactly; the before/after test checks this |
| Fit on the 4060 | **Backup: Wan 2.1 T2V 1.3B** if 2.2 doesn't fit in 8 GB or is too slow. **No cloud GPU (user decision): everything trains on the RTX 4060.** Estimated LoRA training memory at 360p, 8 fps, 5 s clips: ~6.5–7 GB (8-bit weights ~5 GB, LoRA + optimizer ~0.3 GB, activations with checkpointing ~1 GB, overhead ~0.5 GB), with text embeddings and video latents prepared beforehand so the text reader and video compressor aren't on the card while training. If it doesn't fit: lower LoRA rank, or park some layers in system RAM (slower). **Stays 360p: no 240p fallback.** The few-round speed-up uses the same model with the add-on switched off as its teacher, so it costs no extra memory |
| Frame rate | **24 fps. Made at 16 fps by default, 8 fps as an option (user, 2026-11-18)**; the frame filler is **FILM** (Apache 2.0, PyTorch port dajes/frame-interpolation-pytorch) in both cases. Tested 2026-11-18 on the step-2,000 clips: at 8 fps both RIFE and FILM smear fast legs (too much motion between frames); FILM took ~11 s per 5-second clip at 352p. 30 and 60 fps options: later |
| Upscaler | A ready-made open video upscaler (looks across frames, so no flicker), no training: **FlashVSR** only (Apache 2.0, confirmed on its repo 2026-11-18). **SeedVR2 dropped (user, 2026-11-18)**: timed on the 4060 at ~20 min per 5-second 1080p clip (~4 h per minute of video), far past the 8–12 min target. FlashVSR still has to be timed on the 4060 and needs Block-Sparse-Attention built on Windows: the upscaling time in the estimates above is a guess |
| Picture-to-video | Each 5-second piece starts from the last frame of the one before, and a character picture from Opal Image keeps characters the same |
| How a video is made | Made small (~240–360p) at 16 frames/s (8 as an option), in **5-second pieces**, each continuing from the end of the last → a frame filler makes it smooth 24 fps → a video upscaler (one that looks across frames, so no flicker) takes it to 1080p, or 4K for short clips |
| Lengths | **Any length, to the second, up to 10 min** (e.g. 5:00, 8:42, 9:36): made in 5-second pieces, the last one trimmed to fit. The standout feature, see below |
| Speed-up (decided, updated 2026-11-14) | Made at **360p** in **3–4 rounds** instead of ~30–50. We don't do the speed training ourselves (too big for one 4060): start from an already sped-up Wan, **FastWan2.2-TI2V-5B** (FastVideo team, ~3 rounds), with lightx2v's 4-step Wan speed add-ons as the backup; confirm both exist, their licenses and round counts first. As with Opal Image (user, 2026-11-14), **our add-on trains directly on the sped-up model**, and previews are drawn at the app's round count. Upscaling then becomes the slowest part |
| Time to make (est., with the speed-up) | **~8–12 min per minute of HD video** (~2–3 min for 15 s) |
| Time to make (est., old) | With the 1.3B: ~2 min (5 s), ~4–5 min (15 s), ~8–10 min (30 s), ~15–20 min (1 min). With 2.2 5B probably somewhat longer (a guess: ~25–40 min per minute of video); the test decides |
| Sound (in the first version) | Ready-made models, mixed in after the video is made: sound effects matched to the video, voices (text-to-speech), optional music. Adds ~10–60 s per video. **Lip sync in the first version: LatentSync 1.5** (reported Apache 2.0; confirm). No training. After the voice is made, it redraws only the speaker's mouth area to match it, before upscaling; the story plan says who is speaking. Best on human faces turned roughly toward the camera; side views, cartoon/animal faces and tiny faces look worse. Adds ~1–3 min per minute of talking (a guess; time it on the 4060, and check it fits in 8 GB). 1.6 is skipped: it needs far more memory |
| Character memory | A reference picture of the character (from Opal Image) given with every piece. Started in the first version, improved in later updates |

**Up to 10 minutes of video (the standout feature).** Wan itself only ever sees one 5-second piece, so Opal Video's
memory lives outside it, in things that never fade:
1. **Story plan:** Opal chat first writes the whole video as a list of scenes (who, where, what happens, for every minute).
   Each piece is made from its line of the plan, so minute 9 still follows the story from minute 1.
2. **Character and place sheet:** Opal Image draws each character and location once. That picture goes with every piece,
   so faces, clothes and rooms at minute 9 match minute 1.
3. **One-minute chunks:** the video is made in 1-minute chunks of twelve 5-second pieces, each continuing from the last
   frame. At the start of each chunk, the sheet pictures re-anchor everything, so small drift never piles up.
4. **Drift check:** each new piece is compared with the sheet pictures; a piece where a character changed is made again.
Limits: small details that aren't on the sheet (a cup left on a table) can still change between scenes.
Time (est.): ~1.5–2 hours for 10 minutes of HD video, plus ~10–20% for remade pieces. Pieces are saved to disk as they're made.
Training note: following the sheet pictures is what the character-memory training teaches, so it gets ~2–3 of the 15 days.

**Editing without remaking the whole video.** The user names a time and a change ("at 2:15, make the red sports
car blue"). Only the frames involved are made again; everything else stays exactly as it was:
1. Every video keeps its 360p pieces on disk, so any piece can be reopened.
2. The user clicks the car once at 2:15 (exact), or just types it ("the red sports car") and a small open model that
   understands words finds it (handy, but can pick the wrong one if there are two). SAM 2 (Apache 2.0) then outlines
   the car pixel by pixel and follows it in every frame while it's on screen.
3. Only inside that outline, those frames are partly re-noised and cleaned up again with the new description ("a
   blue sports car"), so the car's shape, motion and lighting stay and only its colour changes.
4. The changed frames are upscaled again and swapped into the finished video; the sound is kept.
5. The user picks the reach: just those frames, from there to the end, or the whole video. "From there on" and "whole
   video" also update the character and place sheet, so the car stays blue in later pieces.
Time (est.): ~1–2 min for an edit inside one 5-second piece; longer edits scale with how many pieces they touch.
**Built 2026-11-19 (video_server.py edit(), Video tab "Change something here"):** pause, click the thing, type how it
should look; SAM 2.1 large outlines it through that 5-second piece; the outside is handed to the model as clean and kept
exactly; the inside is re-made from step 1 of 4. A colour named in the text becomes a tint hint first (without it the
old colour survives; from full noise the thing is removed instead). Measured: 94 s for a 5 s or 10 s video, saved as a
new file, original kept. Not yet: edits reach only the one piece (the thing reverts at the next join), "from here on" /
"whole video", changes other than colour, removal as its own option, and Videos\Opal\.pieces isn't cleaned up when a
video is deleted. Lip sync (LatentSync 1.5) turned out to be OpenRAIL++, not Apache, and took 5.5 min per 7 s of talking.

**Training (15 days):**
| Part | Days |
|---|---|
| Collect and shrink public video clips | 2 |
| Train an add-on on FastWan: 360p, 8 fps, continuing pieces, 3–4 rounds, plus extra clips of Wan's weak spots | 7 |
| Character memory (following the sheet pictures, for 10-minute videos) | 3 |
| Editing (changing only what's inside an outline, keeping shape and motion) | 2 |
| Before/after test | 1 |

Weak spots trained on purpose: things drifting in long clips (improves a lot), fast or complicated motion such as sports,
dancing and animals (noticeably), hands (somewhat), physics like falling and splashing (a little).

**Expected quality:** about Wan 2.2 5B level (clearly better than the 1.3B backup), sharpened by the upscaler. Good at
simple scenes, landscapes, camera moves and single subjects. 15–30 s clips hold together well; a full minute can still
drift a little. Below Wan 2.2's big 14B version and the top paid video AIs.

## Download sizes (approximate, stored in 8-bit; confirm when downloading)
| Part | Size |
|---|---|
| Wan 2.2 5B video model | ~5 GB |
| Text reader | 0 (Opal, already installed; translator add-on <0.1 GB) |
| Its video compressor | ~1–3 GB |
| FlashVSR upscaler | ~3 GB |
| SAM 2 object outliner + word-based object finder | ~1.5 GB |
| Frame filler (RIFE) | <0.1 GB |
| Sound: effects, voices, music | ~3–6 GB |
| Lip sync (LatentSync 1.5, part of the sound extra) | ~2–5 GB |
| Opal's trained add-ons (LoRA) | ~0.3 GB |
| **Opal Video total** | **~24 GB** |
| **Opal Image total** (FLUX klein 4B ~4 GB + add-ons; text reader is Opal, already installed) | **~4–5 GB** |

Each is **one download** in the app: one button, one progress bar; the parts are fetched and set up behind it.
Opal Video is **one download with no choices** (user decision 2026-11-12): everything is included (the upscaler,
sound with lip sync, editing), so nobody gets confused. Disk on this PC: ~347 GB free (2026-11-12).
