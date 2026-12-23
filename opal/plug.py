"""NVIDIA's LongLive-Plug add-ons for Wan 2.2 TI2V-5B (Apache 2.0, models/longlive-plug/): few-step and guidance LoRAs."""

PLUG = (("few-step", 1.0), ("cfg", 0.5))                       # NVIDIA's recommended mix


def wan_names(sd):
    """LongLive-Plug keys use Wan's own layer names; diffusers calls them attn1/attn2/to_q/ffn.net..."""
    out = {}
    for k, v in sd.items():
        k = k[k.index("blocks."):].replace(".default", "")
        for a, b in (("self_attn.", "attn1."), ("cross_attn.", "attn2."), (".o.", ".to_out.0."), (".q.", ".to_q."),
                     (".k.", ".to_k."), (".v.", ".to_v."), ("ffn.0.", "ffn.net.0.proj."), ("ffn.2.", "ffn.net.2.")):
            k = k.replace(a, b)
        out[k] = v
    return out


assert wan_names({"base_model.model.blocks.3.cross_attn.o.lora_A.weight": 0, "blocks.0.ffn.2.lora_B.weight": 1}) == \
    {"blocks.3.attn2.to_out.0.lora_A.weight": 0, "blocks.0.ffn.net.2.lora_B.weight": 1}


def bake(src, dst, adapters):
    """Write a copy of a diffusers transformer folder (src) with the add-ons added to its full-precision weights, saved in
    bf16. Use this, not merge(), before 8-bit: Plug's changes (~0.1-0.6 per layer) are smaller than one 8-bit rounding
    step (~0.6-1.3), so merging into already-8-bit weights loses most of Plug (found 2026-11-18). One shard at a time."""
    import json, os, shutil, torch
    from safetensors.torch import load_file, save_file
    os.makedirs(dst, exist_ok=True)
    idx = json.load(open(f"{src}/diffusion_pytorch_model.safetensors.index.json"))
    n = 0
    for shard in sorted(set(idx["weight_map"].values())):
        sd = load_file(f"{src}/{shard}")
        for k in list(sd):
            name = k[:-len(".weight")]
            for ad, s in adapters:
                if f"{name}.lora_A.weight" in ad:
                    sd[k] = sd[k].float() + s * (ad[f"{name}.lora_B.weight"].float() @ ad[f"{name}.lora_A.weight"].float())
                    n += 1
            sd[k] = sd[k].to(torch.bfloat16)
        save_file(sd, f"{dst}/{shard}")
        del sd
    idx["metadata"] = {"total_size": idx.get("metadata", {}).get("total_size", 0) // 2}
    json.dump(idx, open(f"{dst}/diffusion_pytorch_model.safetensors.index.json", "w"))
    shutil.copy(f"{src}/config.json", dst)
    assert n == sum(len({k.rsplit(".lora_", 1)[0] for k in ad}) for ad, _ in adapters), n   # every add-on layer found
    return n


def merge(tr, adapters):
    """Bake LoRA add-ons into an 8-bit (torchao) Wan transformer, one layer at a time on the card: unpack the layer,
    add strength * B @ A from each add-on, pack it again. No extra memory or time per step afterwards.
    adapters: [(state_dict in diffusers names, strength), ...]"""
    import torch
    from torchao.quantization import Int8WeightOnlyConfig, quantize_
    mods = dict(tr.named_modules())
    names = {k.rsplit(".lora_", 1)[0] for sd, _ in adapters for k in sd}
    for name in sorted(names):
        lin = mods[name]
        w = lin.weight.dequantize().float()
        for sd, s in adapters:
            if f"{name}.lora_A.weight" in sd:
                A = sd[f"{name}.lora_A.weight"].to(w.device, torch.float32)
                B = sd[f"{name}.lora_B.weight"].to(w.device, torch.float32)
                w += s * (B @ A)                                    # alpha == rank for all of these, so scale 1
        lin.weight = torch.nn.Parameter(w.to(torch.bfloat16), requires_grad=False)
        quantize_(lin, Int8WeightOnlyConfig())
    return len(names)
