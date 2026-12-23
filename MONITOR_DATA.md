# Opal training monitor: the data

Opal is a ~3B mixture-of-experts language model trained on one laptop GPU. Training writes its progress to
`checkpoints/progress.json` about every 5 seconds. `monitor.py` serves it, read-only, at
**`GET http://127.0.0.1:8001/progress`** (JSON, no auth, localhost only). A monitor page polls that URL.

## Top level

| Field | Type | Meaning |
|---|---|---|
| `stages` | object | One entry per stage that has started, keyed by stage key (see `plan`) |
| `current` | string | Key of the stage that last reported |
| `plan` | array | The whole training plan, in order: `[key, label, command, steps]` |
| `now` | number | Server time (Unix seconds) when the response was made. Use it, not the browser clock, to judge freshness |

## `plan` entries: `[key, label, command, steps]`

- `key`: stage id, e.g. `"data"`, `"vq"`, `"stage0"`, `"group1-p1"` … `"group10-p1"`, `"select-p1"`, then the same
  with `-p2` (Balanced pass) and `-p3` (Full pass).
- `label`: human text, e.g. `"Balanced: expert group 1"`.
- `command`: the script it runs (ignore for display).
- `steps`: how many steps this entry adds. For `data` it is estimated seconds of work, not steps.

Versions finish at these stages: `stage0` → Opal Basic, `select-p1` → Opal Fast, `select-p2` → Opal Balanced,
`select-p3` → Opal Full.

## `stages[key]`

| Field | Type | Meaning |
|---|---|---|
| `step` / `total` | int | Progress within this entry (both relative to the entry's start) |
| `done` | bool | True once the stage's result is saved |
| `updated` | number | Unix seconds of the last report. If `now - updated` is more than ~60 s and not `done`, training is paused or stopped |
| `sec_per_step` | number | Seconds per step since this run started. Time left ≈ `(total - step) * sec_per_step` |
| `tok_per_s` | int | Training tokens per second |
| `vram_gb` | number | Peak GPU memory |
| `loss` | number | Latest loss (lower is better) |
| `history` | array | Up to 400 `[absolute_step, loss]` pairs, for a loss chart |
| `kinds` | object | Loss per data kind over the last 500 steps: `{kind: [[absolute_step, mean_loss, count], ...]}`. Kinds: `stories`, `chat`, `talk`, `code`, `think`, `web`, `see`. Compare kinds over the same step window; don't compare loss values across kinds (code is naturally low, web naturally ~3.4) |
| `now_kind` | string | Human name of the kind of data in the latest batch |
| `now_read` | string | A slice of the text Opal just read |
| `now_guess` | string | Opal's next-word guess at each position of that slice |
| `now_right` | number | Fraction of those guesses that were right (0–1) |
| `now_loss`, `now_level` | number, int | Latest batch loss, and how hard it was vs the recent average: 0 easy, 1 medium, 2 hard |
| `levels` | `[easy, medium, hard]` | Counts of recent batches at each level |
| `sample` | `[step, text]` | Opal's reply to "Tell me a short story." (written every 500 steps) |
| `task` | string | Only on `data`: what it is doing, e.g. "Downloading pictures: 144,300 of 150,000" |
| `codes_used`, `pics`, `pics_total` | | Only on `vq` (the image tokenizer) |

Not every field exists on every stage. Treat everything except `step`, `total`, `done` and `updated` as optional.

## Expert groups (for labels)

| Group | Specialty |
|---|---|
| 0 | Everything (the base, trained in `stage0`) |
| 1 | Everyday conversation |
| 2 | Code |
| 3, 7, 9 | General knowledge (web pages) |
| 4, 5 | Thinking (step-by-step reasoning) |
| 6 | Following instructions |
| 8 | Seeing pictures |
| 10 | A mix of everything |

## How the estimates are worked out

Training only reports steps and timing. Every time and token figure on the monitor is computed in the page from
`plan` and `stages`:

- **Tokens per step:** every training step reads 16 × 4,096 = **65,536 tokens** (micro-batch 1, 16 accumulated
  micro-batches, 4,096-token window). Tokens done in a stage = `step × 65,536`. Tokens left = `(total − step) × 65,536`.
  (`tok_per_s` is the trainer's own measurement of the same thing per second.)
- **Speed of the running stage:** the page keeps its own list of `(updated, step)` readings for the current stage
  and uses the **last 10 minutes**: `sec_per_step = (newest updated − oldest updated) / (newest step − oldest step)`.
  It needs 2 minutes of readings first. The list starts over when the stage changes or there's a gap of over 300 s
  (a pause). Until then it uses the stage's own `sec_per_step`.
- **Speed of a stage that hasn't run yet:** borrowed from a finished stage of the same type (any `group…` stage for
  a group, any `select…` for a selector). With none to borrow from, these measured defaults: image tokenizer
  0.41 s/step, backbone 6.0, group 5.65, selector 21.
- **This stage ends in:** `(total − step) × sec_per_step`, minus the seconds since the last report so it counts down
  smoothly between reports.
- **Time left / estimated finish:** walk `plan` in order and add `(total − step) × speed` for every stage not `done`
  (unstarted stages use the plan's `steps` as `total`). Finish time = now + that sum.
- **When each version is ready:** the same running sum, read off at `stage0` (Basic), `select-p1` (Fast),
  `select-p2` (Balanced) and `select-p3` (Full).
- **Overall progress bar:** time-weighted, so a slow selector step counts for more than a fast group step:
  `Σ step × speed / Σ total × speed` over all stages.
- **Live or paused:** live if `now − updated` is under 90 s or 3 steps' worth of time (whichever is larger) and the
  stage isn't `done`. Otherwise it's paused (the chat app is open, or training is stopped). While paused, the
  finish times keep moving later.

## Sample response (trimmed: long arrays cut to a few items, `plan` shortened)

```json
{
  "current": "group1-p2",
  "now": 1794368230.1,
  "plan": [
    ["data", "Download and prepare training data", ["data.py"], 10000],
    ["vq", "Image tokenizer", ["train_vq.py", "--steps", "60000"], 60000],
    ["stage0", "Backbone + group 0 (basic Opal ready)", ["train.py", "--stage", "0", "--steps", "18000"], 18000],
    ["group1-p1", "Fast: expert group 1", ["train.py", "--stage", "1", "--steps", "2600", "--key", "group1-p1"], 2600],
    ["select-p3", "Full: group selector (Opal Full ready)", ["train.py", "--stage", "select", "--steps", "3000", "--key", "select-p3"], 1000]
  ],
  "stages": {
    "select-p1": {
      "step": 1000, "total": 1000, "done": true, "updated": 1794353199.98,
      "sec_per_step": 34.16, "tok_per_s": 1758, "vram_gb": 7.42, "loss": 3.477,
      "history": [[998, 1.3625], [999, 3.4007], [1000, 3.4771]]
    },
    "group1-p2": {
      "step": 841, "total": 3500, "done": false, "updated": 1794368228.33,
      "sec_per_step": 6.41, "tok_per_s": 10147, "vram_gb": 5.67, "loss": 2.557,
      "history": [[3439, 2.6339], [3440, 1.1245], [3441, 2.5569]],
      "kinds": {
        "chat": [[3440, 1.837, 13], [3441, 1.698, 12]],
        "talk": [[3440, 2.584, 3], [3441, 2.434, 4]],
        "web": [[3434, 3.384, 1], [3436, 3.327, 1]],
        "code": [[3415, 0.773, 1], [3429, 0.682, 1]]
      },
      "now_kind": "Everyday talk",
      "now_read": " in the airport?Yes, I have.Hi, Sarah. The results of questionnaire have come out.",
      "now_guess": " the same.I, I have to IHi, how. I weather are thenaire are been to.",
      "now_right": 0.479, "now_loss": 2.557, "now_level": 2,
      "levels": [219, 1067, 314],
      "sample": [3000, "Hello!"]
    }
  }
}
```

Get the live, untrimmed version while `monitor.py` runs:

```
curl http://127.0.0.1:8001/progress
```
