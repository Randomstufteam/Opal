"""Step 2: train Opal's image tokenizer on data/images.u8, then turn every picture into codes.
Resumes from checkpoints/vq.pt; --steps is the total to reach.  Usage: python train_vq.py [--steps 60000]"""
import argparse, os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from opal.vq import VQ, critic
from opal.tokenizer import IMG_SIZE, N_CODES
import sys
from opal.progress import Progress, pause_requested

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=60_000)
p.add_argument("--batch", type=int, default=8)   # 12 peaked at 7.3 GB: too close to 8 GB with Windows using some
p.add_argument("--gan-start", type=int, default=20_000)
a = p.parse_args()
dev = "cuda"
os.makedirs("checkpoints", exist_ok=True)
for d in ["stories", "chat", "code", "think", "web"]:                # raw text is in data/<d>.bin now: free the disk space
    if os.path.exists(f"data/{d}.bin") and os.path.exists(f"data/raw/{d}.jsonl"):
        os.remove(f"data/raw/{d}.jsonl")
if os.path.exists("data/image_codes.npy"):
    print("image tokenizer already trained"); raise SystemExit
# plain reads, not a memory map: Windows counted every mapped picture as RAM "in use" (99% on a 16 GB PC);
# read pictures land in the file cache instead, which Windows frees the moment anything else needs memory
PIC = IMG_SIZE * IMG_SIZE * 3
n_imgs = os.path.getsize("data/images.u8") // PIC
img_file = open("data/images.u8", "rb")

def pictures(idx):
    out = np.empty((len(idx), IMG_SIZE, IMG_SIZE, 3), np.uint8)
    for j, i in enumerate(idx):
        img_file.seek(int(i) * PIC)
        img_file.readinto(out[j])
    return out

to_t = lambda b: torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1

vq, D = VQ().to(dev), critic().to(dev)
opt = torch.optim.AdamW(vq.parameters(), 2e-4, betas=(0.5, 0.9))
dopt = torch.optim.AdamW(D.parameters(), 2e-4, betas=(0.5, 0.9))
step = 0
if os.path.exists("checkpoints/vq.pt"):
    ck = torch.load("checkpoints/vq.pt", weights_only=True)
    vq.load_state_dict(ck["vq"]); D.load_state_dict(ck["D"]); step = ck["step"]
    print("resumed at step", step)

save = lambda: torch.save({"vq": vq.state_dict(), "D": D.state_dict(), "step": step}, "checkpoints/vq.pt")
end = a.steps
prog = Progress("vq", end)
used = torch.zeros(N_CODES, device=dev)
# how hard the pictures being reviewed are to draw, by edge strength (0-255 scale); the cut-offs split
# a 3,000-picture sample of the training set into equal thirds: easy / medium / hard
CUTS = torch.tensor([15.9, 23.4], device=dev)
seen, seen_all = torch.zeros(3, device=dev), torch.zeros(3, device=dev)
while step < end:
    if pause_requested():                                     # the chat server wants the GPU
        save(); print("image tokenizer paused for chat"); sys.exit(3)
    x = to_t(pictures(np.sort(np.random.choice(n_imgs, a.batch, replace=False))))
    if np.random.rand() < 0.5:
        x = x.flip(3)
    g = x.mean(1) * 127.5
    seen += torch.bincount(torch.bucketize(g.diff(dim=1).abs().mean((1, 2)) + g.diff(dim=2).abs().mean((1, 2)), CUTS), minlength=3)
    with torch.autocast(dev, torch.bfloat16):
        xr, idx, qloss = vq(x)
        rec = (x - xr).abs().mean() + F.mse_loss(xr.float(), x)
        gan = step >= a.gan_start
        loss = rec + qloss + (0.1 * -D(xr).mean() if gan else 0)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if gan:                                                   # hinge loss for the critic
        with torch.autocast(dev, torch.bfloat16):
            dl = F.relu(1 - D(x)).mean() + F.relu(1 + D(xr.detach())).mean()
        dopt.zero_grad(set_to_none=True); dl.backward(); dopt.step()
    step += 1
    used[idx.flatten()] += 1
    if step % 100 == 0:                                       # codes nobody picked restart at real encoder outputs
        dead = (used == 0).nonzero()[:, 0]
        if len(dead):
            with torch.no_grad():
                z = F.normalize(vq.enc(x).permute(0, 2, 3, 1).reshape(-1, vq.codebook.shape[1]).float(), dim=1)
                vq.codebook.data[dead] = z[torch.randint(len(z), (len(dead),), device=dev)]
        print(f"step {step} rec {rec.item():.4f} codes used {N_CODES - len(dead)}/{N_CODES}")
        seen_all += seen
        prog.update(step, loss=rec.item(), codes_used=N_CODES - len(dead),
                    pics=[int(v) for v in seen], pics_total=[int(v) for v in seen_all])
        seen.zero_()
        used.zero_()
    if step % 1000 == 0 or step == end:
        save()
        pair = torch.cat([x[:8], xr[:8].float().clamp(-1, 1)], 2)  # originals over reconstructions
        grid = ((pair.permute(2, 0, 3, 1).reshape(2 * IMG_SIZE, -1, 3) + 1) * 127.5).byte().cpu().numpy()
        Image.fromarray(grid).save("checkpoints/vq_sample.png")

vq.eval()
codes = np.concatenate([vq.encode(to_t(pictures(range(i, min(i + 8, n_imgs))))).cpu().numpy() for i in range(0, n_imgs, 8)])
np.save("data/image_codes.npy", codes.astype(np.uint16))
print("data/image_codes.npy:", codes.shape)
prog.update(end, done=True)
img_file.close()                                              # Windows can't delete a file that is still open
os.remove("data/images.u8")                                   # every picture is in image_codes.npy now (~29 GB freed)
