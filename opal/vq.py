"""Opal's own image tokenizer (VQ-VAE + small GAN critic), trained from scratch.
Turns a 256x256 picture into 1024 codes (a 32x32 grid) and back, so the language model can read and draw images."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .tokenizer import N_CODES, IMG_SIZE

CH = [64, 128, 256, 256]


class Res(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.GroupNorm(32, a), nn.SiLU(), nn.Conv2d(a, b, 3, padding=1),
                               nn.GroupNorm(32, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1))
        self.skip = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        return self.skip(x) + self.f(x)


class VQ(nn.Module):
    def __init__(self, code_dim=8):
        super().__init__()
        enc = [nn.Conv2d(3, CH[0], 3, padding=1)]
        for i in range(3):   # 256 -> 128 -> 64 -> 32
            enc += [Res(CH[i], CH[i + 1]), nn.Conv2d(CH[i + 1], CH[i + 1], 4, stride=2, padding=1)]
        enc += [Res(CH[3], CH[3]), nn.GroupNorm(32, CH[3]), nn.SiLU(), nn.Conv2d(CH[3], code_dim, 1)]
        dec = [nn.Conv2d(code_dim, CH[3], 3, padding=1), Res(CH[3], CH[3])]
        for i in reversed(range(3)):
            dec += [nn.Upsample(scale_factor=2), nn.Conv2d(CH[i + 1], CH[i + 1], 3, padding=1), Res(CH[i + 1], CH[i])]
        dec += [nn.GroupNorm(32, CH[0]), nn.SiLU(), nn.Conv2d(CH[0], 3, 3, padding=1)]
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)
        # small l2-normalized codes keep most of the codebook in use without dead-code tricks
        self.codebook = nn.Parameter(torch.randn(N_CODES, code_dim))

    def quantize(self, z):
        B, D, H, W = z.shape
        z = F.normalize(z.permute(0, 2, 3, 1).reshape(-1, D).float(), dim=1)
        cb = F.normalize(self.codebook.float(), dim=1)
        idx = (z @ cb.T).argmax(1)
        zq = cb[idx]
        loss = F.mse_loss(zq, z.detach()) + 0.25 * F.mse_loss(z, zq.detach())
        zq = z + (zq - z).detach()   # straight-through gradient
        return zq.reshape(B, H, W, D).permute(0, 3, 1, 2), idx.reshape(B, H * W), loss

    def forward(self, x):            # x: (B,3,256,256) in [-1,1]
        zq, idx, qloss = self.quantize(self.enc(x))
        return self.dec(zq), idx, qloss

    @torch.no_grad()
    def encode(self, x):
        return self.quantize(self.enc(x))[1]

    @torch.no_grad()
    def decode(self, idx):           # idx: (B,1024) long
        cb = F.normalize(self.codebook.float(), dim=1)
        s = IMG_SIZE // 8
        return self.dec(cb[idx].reshape(-1, s, s, cb.shape[1]).permute(0, 3, 1, 2)).clamp(-1, 1)


def prep(im):
    """Any PIL image -> center-cropped IMG_SIZE square RGB."""
    from PIL import Image
    im = im.convert("RGB")
    s = min(im.size)
    im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
    return im.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)


def critic():
    """Patch discriminator: pushes decoded images to look sharp instead of blurry."""
    return nn.Sequential(
        nn.Conv2d(3, 64, 4, 2, 1), nn.LeakyReLU(0.2),
        nn.Conv2d(64, 128, 4, 2, 1), nn.GroupNorm(32, 128), nn.LeakyReLU(0.2),
        nn.Conv2d(128, 256, 4, 2, 1), nn.GroupNorm(32, 256), nn.LeakyReLU(0.2),
        nn.Conv2d(256, 1, 3, 1, 1))
