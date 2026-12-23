"""Draws Opal's icon (ui/opal.png, ui/opal.ico): the same opal stone as the pages' CSS (.stone), so they match.
Run after changing the stone's colours:  .venv\\Scripts\\python ui\\make_icon.py"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

N = 1024                                              # drawn large, then scaled down for clean edges
HERE = Path(__file__).parent
# the CSS layers, top first: (centre x, y, radius x, y as fractions of the stone's box, colour, alpha)
FLASHES = [(.34, .22, .30, .20, "#ffffff", .85), (.62, .56, .44, .24, "#2fb49b", .70), (.36, .62, .28, .34, "#5b8fd8", .62),
           (.72, .34, .28, .18, "#9cc85a", .59), (.56, .82, .26, .14, "#e2884a", .51), (.22, .42, .20, .30, "#39b7c9", .59)]


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def stone(w, h):
    y, x = np.mgrid[0:h, 0:w]
    u, v = (x + .5) / w, (y + .5) / h
    r = np.hypot((u - .5) / .5, (v - .5) / .5)                         # 0 at the centre, 1 at the stone's edge
    # milky body: lighter up and left, where the light comes from
    t = np.clip(np.hypot((u - .45) / (np.sqrt(2) * .55), (v - .35) / (np.sqrt(2) * .65)), 0, 1)[..., None]
    a, b, c = rgb("#f6f7f3"), rgb("#e0e3de"), rgb("#c2c7c0")
    col = np.where(t < .55, a + (b - a) * (t / .55), b + (c - b) * ((t - .55) / .45))
    for cx, cy, rx, ry, hexc, alpha in reversed(FLASHES):                # paint bottom layer first
        d = np.hypot((u - cx) / rx, (v - cy) / ry)
        k = (alpha * np.clip(1 - d / .7, 0, 1))[..., None]
        col = col * (1 - k) + rgb(hexc) * k
    # the dome: darker toward the bottom rim, a thin bright rim on top
    rim = np.clip((r - .55) / .45, 0, 1)
    col *= (1 - .3 * rim * np.clip((v - .35) / .65, 0, 1))[..., None]
    col += (.25 * np.clip((r - .9) / .1, 0, 1) * np.clip((.4 - v) / .4, 0, 1))[..., None]
    col *= (1 - .18 * np.clip((r - .94) / .06, 0, 1))[..., None]         # a faint edge, so it reads on white too
    alpha = np.clip((1 - r) * w / 3, 0, 1)                             # smooth edge
    return np.dstack([np.clip(col, 0, 1) * 255, alpha * 255]).astype(np.uint8)


def icon():
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    w, h = int(N * .9), int(N * .74)
    x0, y0 = (N - w) // 2, int(N * .1)
    shadow = Image.new("L", (N, N), 0)                                # soft shadow under the stone
    s = Image.fromarray((np.clip(1 - np.hypot(*(np.mgrid[0:N, 0:N] - np.array([y0 + h * .62, N / 2])[:, None, None])
                                          / np.array([h * .42, w * .44])[:, None, None]), 0, 1) * 110).astype(np.uint8))
    shadow.paste(s.filter(ImageFilter.GaussianBlur(N * .03)), (0, 0))
    img.putalpha(shadow)
    st = Image.fromarray(stone(w, h), "RGBA")
    img.alpha_composite(st, (x0, y0))
    return img


if __name__ == "__main__":
    big = icon()
    small = big.resize((256, 256), Image.LANCZOS)
    small.save(HERE / "opal.png")
    small.save(HERE / "opal.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    assert small.getpixel((128, 100))[3] == 255 and small.getpixel((2, 2))[3] == 0     # stone is solid, corners clear
    print("wrote", HERE / "opal.png", "and opal.ico")
