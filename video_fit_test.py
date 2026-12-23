"""Does Wan 2.2 TI2V-5B LoRA training fit the 8 GB RTX 4060? Base in 8-bit, LoRA + 8-bit Adam, gradient checkpointing,
one 5-second 360p clip at 8 fps (41 frames -> latents 48 x 11 x 22 x 40), random numbers in place of real data.
  python video_fit_test.py [model folder] [steps] [rank]      prints peak memory and seconds per step"""
import sys, time, torch
import bitsandbytes as bnb
from diffusers import TorchAoConfig, WanTransformer3DModel
from torchao.quantization import Int8WeightOnlyConfig
from peft import LoraConfig

path = sys.argv[1] if len(sys.argv) > 1 else "models/fastwan2.2-ti2v-5b"
steps, rank = int(sys.argv[2]) if len(sys.argv) > 2 else 6, int(sys.argv[3]) if len(sys.argv) > 3 else 32
dev, bf = "cuda", torch.bfloat16
t = time.time()
tr = WanTransformer3DModel.from_pretrained(path, subfolder="transformer", torch_dtype=bf, device_map=dev,
                                           quantization_config=TorchAoConfig(Int8WeightOnlyConfig()))
tr.requires_grad_(False)
tr.enable_gradient_checkpointing()
tr.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                          target_modules=r".*blocks\.\d+\.(attn[12]\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.(0\.proj|2))"))
params = [p for p in tr.parameters() if p.requires_grad]
opt = bnb.optim.AdamW8bit(params, lr=1e-4)
print(f"loaded in {time.time() - t:.0f} s, {torch.cuda.memory_allocated() / 1e9:.2f} GB; LoRA {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)

x0 = torch.randn(1, 48, 11, 22, 40, device=dev, dtype=bf)
emb = torch.randn(1, 120, 4096, device=dev, dtype=bf)
torch.cuda.reset_peak_memory_stats()
tr.train()
for s in range(steps):
    t = time.time()
    sig = torch.rand(1, device=dev)
    noise = torch.randn_like(x0)
    xt = ((1 - sig) * x0 + sig * noise).to(bf)
    pred = tr(hidden_states=xt, timestep=(sig * 1000).to(bf), encoder_hidden_states=emb, return_dict=False)[0]
    loss = torch.nn.functional.mse_loss(pred.float(), (noise - x0).float())
    loss.backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(f"step {s}: {time.time() - t:.2f} s, loss {loss.item():.3f}, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, "
          f"reserved {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)
