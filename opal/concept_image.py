"""One-shot Text-to-3D and Reference-Image-to-3D concept image generator using FLUX.2 [klein] 4B.
Invoked as a subprocess by model3d_server.py / model3d_power_server.py so all VRAM is freed on exit.
Usage: python -m opal.concept_image "<prompt>" "<out.png>" [seed] [--ref "<ref.png>"]"""
import argparse
import os
import sys


def generate_concept(
    prompt: str, out_path: str, seed: int = 0, ref_image_path: str | None = None,
    width: int = 768, height: int = 768, world: bool = False,
) -> None:
    import torch
    from PIL import Image
    from diffusers import (
        AutoencoderKLFlux2,
        FlowMatchEulerDiscreteScheduler,
        Flux2KleinPipeline,
        Flux2Transformer2DModel,
        TorchAoConfig,
    )
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, Int8WeightOnlyConfig
    from transformers import AutoTokenizer, Qwen3ForCausalLM, TorchAoConfig as TextAoConfig
    from opal.chunked_flux2 import use as chunked

    fast = "models/flux2-klein-4b"
    tuned = "models/opal-image-4b"
    base = fast if os.path.isdir(f"{fast}/text_encoder") else "models/flux2-klein-base-4b"
    if not os.path.isdir(base) or not os.path.isdir(fast):
        raise FileNotFoundError("Opal Image models are not downloaded yet; open Image once or upload an image for 3D.")

    ref_img = None
    if ref_image_path:
        ref_img = Image.open(ref_image_path).convert("RGB")
        if max(ref_img.size) > 768:
            s = 768.0 / max(ref_img.size)
            ref_img = ref_img.resize(
                (max(1, int(ref_img.width * s)), max(1, int(ref_img.height * s))),
                Image.Resampling.LANCZOS,
            )

    bf = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(base, subfolder="tokenizer")
    te = Qwen3ForCausalLM.from_pretrained(
        base, subfolder="text_encoder", num_hidden_layers=28, torch_dtype=bf,
        device_map="cpu", quantization_config=TextAoConfig(Int8WeightOnlyConfig()),
    ).eval()

    user_prompt = (prompt or "").strip()
    if world:
        styled = (
            f"First-person camera perspective inside an open world environment, photorealistic, sharp detail, "
            f"no UI, no HUD, no text: {user_prompt}"
        )
    elif ref_img is not None:
        if user_prompt:
            styled = (
                f"Turn the exact subjects from the reference image into a realistic full-body 3D figurine character render: {user_prompt}. "
                "Preserve their exact faces, hair, outfits, colors, and poses with full 3D sculptural depth and smooth PBR 3D lighting, "
                "standing cleanly on a plain solid white studio background, no flat 2D comic outlines, no background scenery, no text."
            )
        else:
            styled = (
                "Turn the exact subjects from the reference image into a realistic full-body 3D figurine character render. "
                "Preserve their exact faces, hair, outfits, colors, and poses with full 3D sculptural depth and smooth PBR 3D lighting, "
                "standing cleanly on a plain solid white studio background, no flat 2D comic outlines, no background scenery, no text."
            )
    else:
        styled = (
            f"{user_prompt}, single isolated 3D object, centered, full view, "
            "clean plain solid white studio background, soft even studio lighting, no text, no watermark"
        )

    text = tok.apply_chat_template(
        [{"role": "user", "content": styled}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    x = tok(text, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
    with torch.no_grad():
        hs = te(input_ids=x.input_ids, attention_mask=x.attention_mask, output_hidden_states=True, use_cache=False).hidden_states
    emb = torch.stack([hs[k] for k in (9, 18, 27)], 1).permute(0, 2, 1, 3).reshape(1, 512, -1).to("cuda", bf)
    del te, tok

    tr = Flux2Transformer2DModel.from_pretrained(
        tuned if os.path.isdir(tuned) else fast, subfolder="transformer", torch_dtype=bf, device_map="cuda",
        quantization_config=TorchAoConfig(Float8DynamicActivationFloat8WeightConfig()),
    )
    chunked(tr)
    vae = AutoencoderKLFlux2.from_pretrained(base, subfolder="vae", torch_dtype=bf).to("cuda").eval()
    pipe = Flux2KleinPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(fast, subfolder="scheduler"),
        vae=vae, text_encoder=None, tokenizer=None, transformer=tr, is_distilled=True,
    )
    pipe.set_progress_bar_config(disable=True)
    call_kwargs = dict(
        prompt_embeds=emb, height=int(height), width=int(width), num_inference_steps=4, guidance_scale=1.0,
        generator=torch.Generator("cuda").manual_seed(int(seed)), output_type="latent",
    )
    if ref_img is not None:
        call_kwargs["image"] = ref_img
    with torch.no_grad():
        lat = pipe(**call_kwargs).images
        torch.cuda.empty_cache()
        img = pipe.image_processor.postprocess(
            pipe.vae.decode(lat.to(bf), return_dict=False)[0], output_type="pil"
        )[0]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate a studio 3D concept image with FLUX.2 [klein] 4B.")
    ap.add_argument("prompt", help="Text prompt (can be empty when --ref is provided)")
    ap.add_argument("out_path", help="Output PNG path")
    ap.add_argument("seed", nargs="?", type=int, default=0, help="Random seed")
    ap.add_argument("--ref", dest="ref_image_path", default=None, help="Optional reference image path")
    ap.add_argument("--width", type=int, default=768, help="Output width")
    ap.add_argument("--height", type=int, default=768, help="Output height")
    ap.add_argument("--world", action="store_true", help="Use first-person open-world framing instead of studio 3D object")
    args = ap.parse_args()
    generate_concept(
        args.prompt, args.out_path, args.seed,
        ref_image_path=args.ref_image_path, width=args.width, height=args.height, world=args.world,
    )
