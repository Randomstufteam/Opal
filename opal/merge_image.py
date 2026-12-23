"""Bakes the Opal Image add-on into the 4-step FLUX.2 [klein] 4B's weights -> models/opal-image-4b/transformer.
image_server.py runs it once on first use (the add-on ships with Opal; klein is downloaded from Black Forest Labs), then
loads the result like the plain model and compresses it to FP8: the add-on costs no extra memory or time (attached as
separate layers it made 4 MP drawings ~130 s instead of ~47 s). After new training, refresh the shipped add-on and rerun:
  copy checkpoints\\opal_image\\lora.safetensors models\\opal-image-addon.safetensors
  rmdir /s models\\opal-image-4b  &  python -m opal.merge_image"""
import os, shutil

SRC, ADDON, DST = "models/flux2-klein-4b/transformer", "models/opal-image-addon.safetensors", "models/opal-image-4b/transformer"
WEIGHTS = "diffusion_pytorch_model.safetensors"


def merge(drop_original=False):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    lora = load_file(ADDON)
    pairs = {k[:-len(".lora_A.weight")] for k in lora if k.endswith(".lora_A.weight")}
    out, hit = {}, 0
    with safe_open(f"{SRC}/{WEIGHTS}", "pt") as f:
        meta = {**(f.metadata() or {}), "notice": "FLUX.2 [klein] 4B by Black Forest Labs (Apache License 2.0), modified "
                "by the Opal team: Opal Image's trained add-on merged into these weights. See Opal's NOTICE."}   # Apache 2.0 sec. 4(b)
        for k in f.keys():
            w = f.get_tensor(k)
            base = k[:-len(".weight")]
            if k.endswith(".weight") and base in pairs:        # r=32, alpha=32: scale 1, as in train_image.py
                w = (w.float() + lora[f"{base}.lora_B.weight"].float() @ lora[f"{base}.lora_A.weight"].float()).to(w.dtype)
                hit += 1
            out[k] = w
    assert hit == len(pairs), f"merged {hit} of {len(pairs)} add-on layers"
    tmp = DST + ".tmp"                                         # a half-written model is never mistaken for a finished one
    os.makedirs(tmp, exist_ok=True)
    save_file(out, f"{tmp}/{WEIGHTS}", metadata=meta)
    shutil.copy(f"{SRC}/config.json", tmp)
    del out
    os.replace(tmp, DST)
    if drop_original:                                          # a user's PC: the plain copy is 7.7 GB nothing else uses
        os.remove(f"{SRC}/{WEIGHTS}")
    return hit


if __name__ == "__main__":
    print(f"merged {merge()} layers -> {DST}", flush=True)
