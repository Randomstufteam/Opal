"""What the app will draw: the 6 preview prompts on the 4-step klein with the current add-on, at 4 steps.
Run by start_image_training.ps1 when train_image.py exits with code 4 (every --fast-every steps), while training is stopped:
both models don't fit in 8 GB together. Writes checkpoints/opal_image/fast/SSSSSS_K.jpg and "fast" in progress.json."""
import json, os, time, torch
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel, TorchAoConfig
from torchao.quantization import Int8WeightOnlyConfig
from peft import LoraConfig, set_peft_model_state_dict
from safetensors.torch import load_file
from opal.progress import PATH, read

BASE, FAST, OUT, bf = "models/flux2-klein-base-4b", "models/flux2-klein-4b", "checkpoints/opal_image", torch.bfloat16
step = torch.load(f"{OUT}/state.pt")["step"]
prev = torch.load("data/opal_image/preview.pt")
os.makedirs(f"{OUT}/fast", exist_ok=True)
tr = Flux2Transformer2DModel.from_pretrained(FAST, subfolder="transformer", torch_dtype=bf, device_map="cuda",
                                             quantization_config=TorchAoConfig(Int8WeightOnlyConfig()))
tr.add_adapter(LoraConfig(r=32, lora_alpha=32, target_modules=r".*(attn\.(to_q|to_k|to_v|add_[qkv]_proj|to_add_out|to_qkv_mlp_proj)"
                                     r"|transformer_blocks\.\d+\.attn\.to_out\.0|single_transformer_blocks\.\d+\.attn\.to_out"
                                     r"|ff(_context)?\.linear_(in|out))"))   # same as train_image.py
set_peft_model_state_dict(tr, load_file(f"{OUT}/lora.safetensors"))
vae = AutoencoderKLFlux2.from_pretrained(BASE, subfolder="vae", torch_dtype=bf).to("cuda").eval()
pipe = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(FAST, subfolder="scheduler"),
                          vae=vae, text_encoder=None, tokenizer=None, transformer=tr, is_distilled=True)
pipe.set_progress_bar_config(disable=True)
with torch.no_grad():
    for k, e in enumerate(prev["embeds"]):
        lat = pipe(prompt_embeds=e[None].to("cuda", bf), height=512, width=512, num_inference_steps=4, guidance_scale=1.0,
                   generator=torch.Generator("cuda").manual_seed(1000 + k), output_type="latent").images
        pipe.image_processor.postprocess(vae.decode(lat.to(bf), return_dict=False)[0], output_type="pil")[0] \
            .save(f"{OUT}/fast/{step:06d}_{k}.jpg", quality=92)
st = read()
s = st["stages"]["image"]
s["fast"] = sorted(set(s.get("fast", [])) | {step})
json.dump(st, open(PATH + ".tmp", "w"))
for i in range(50):                                           # Windows refuses while the monitor is reading the file
    try:
        os.replace(PATH + ".tmp", PATH); break
    except PermissionError:
        time.sleep(0.1)
print("4-step check drawn at step", step, flush=True)
