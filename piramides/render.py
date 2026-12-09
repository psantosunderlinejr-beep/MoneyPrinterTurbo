"""Monta o Short das pirâmides (1080x1920, 30 fps, 50 s)."""
import math
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).parent
A = ROOT / "assets"
FONTS = ROOT.parent / "resource" / "fonts"
W, H, FPS, DUR = 1080, 1920, 30, 50.0
PREVIEW = "--preview" in sys.argv

WORDS = []
for line in (ROOT / "words.txt").read_text(encoding="utf-8").splitlines():
    w, s, e = line.rsplit(" ", 2)
    WORDS.append((w, float(s), float(e)))


def load(name):
    img = cv2.cvtColor(cv2.imread(str(A / name), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.resize(img, None, fx=1.4, fy=1.4, interpolation=cv2.INTER_LANCZOS4)


IMG = {k: load(f) for k, f in {
    "piramide": "01_piramide.png", "escavacao": "02_escavacao.png", "tumulos": "03_tumulos.png",
    "hieroglifos": "04_hieroglifos.png", "grafite": "05_grafite.png", "vila": "06_vila3d.png",
    "padaria": "07_padaria3d.png", "papiro": "08_papiro.png", "banquete": "09_banquete.png",
    "acougue": "10_acougue.png", "osso": "11_osso.png", "raiox": "12_raiox.png"}.items()}


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def lerp(a, b, x):
    return a + (b - a) * x


def camera(src, ow, oh, u, v, z, blur_y=0.0):
    """Recorta (u,v)=centro normalizado, z=zoom (1 = preenche a saída)."""
    hs, ws = src.shape[:2]
    s = max(ow / ws, oh / hs) * z
    hu, hv = ow / 2 / s / ws, oh / 2 / s / hs
    u = min(max(u, hu), 1 - hu)
    v = min(max(v, hv), 1 - hv)
    M = np.float32([[s, 0, ow / 2 - u * ws * s], [0, s, oh / 2 - v * hs * s]])
    out = cv2.warpAffine(src, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if blur_y >= 3:
        k = np.zeros((int(blur_y), 1), np.float32)
        k[:, 0] = 1 / int(blur_y)
        out = cv2.filter2D(out, -1, k)
    return out


# ---------------------------------------------------------------- brilho dourado
@lru_cache(maxsize=4)
def detail_mask(name):
    g = cv2.cvtColor(IMG[name], cv2.COLOR_RGB2GRAY).astype(np.float32)
    e = np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 2.0), cv2.CV_32F, ksize=3))
    e = np.clip(e / np.percentile(e, 97), 0, 1)
    e = cv2.GaussianBlur(e, (0, 0), 1.5)
    return e


def gold_glow(frame, name, u, v, z, p, path):
    """Realça os entalhes com brilho dourado sob um foco que percorre a imagem."""
    m = camera(np.dstack([detail_mask(name)] * 3), W, H, u, v, z)[..., 0]
    (x0, y0), (x1, y1) = path
    cx, cy = lerp(x0, x1, ease(p)) * W, lerp(y0, y1, ease(p)) * H
    yy, xx = np.ogrid[:H, :W]
    spot = np.exp(-(((xx - cx) / 330) ** 2 + ((yy - cy) / 420) ** 2)).astype(np.float32)
    glow = m * spot
    bloom = cv2.GaussianBlur(glow, (0, 0), 9)
    f = frame.astype(np.float32) * (0.62 + 0.38 * spot[..., None])
    gold = np.array([255, 196, 70], np.float32)
    lum = (f.mean(axis=2, keepdims=True) / 255)
    f += (glow[..., None] * 1.1 + bloom[..., None] * 1.0) * gold * 0.6 * (1.15 - lum)
    return np.clip(f, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- cortes (3–25 s, ~2 s cada)
class Cut:
    def __init__(self, t0, t1, img, a, b, glow=None):
        self.t0, self.t1, self.img, self.a, self.b, self.glow = t0, t1, img, a, b, glow

    def render(self, t):
        p = (t - self.t0) / (self.t1 - self.t0)
        u, v, z = (lerp(x, y, ease(p)) for x, y in zip(self.a, self.b))
        z *= 1 + 0.07 * (1 - ease((t - self.t0) / 0.22))  # impacto do corte
        fr = camera(IMG[self.img], W, H, u, v, z)
        if self.glow:
            fr = gold_glow(fr, self.img, u, v, z, p, self.glow)
        return fr


CUTS = [
    Cut(3.56, 5.45, "escavacao", (0.5, 0.55, 1.15), (0.5, 0.5, 1.3)),
    Cut(5.45, 7.4, "tumulos", (0.45, 0.45, 1.1), (0.5, 0.5, 1.25)),
    Cut(7.4, 9.4, "vila", (0.5, 0.35, 1.05), (0.5, 0.45, 1.2)),
    Cut(9.4, 11.0, "vila", (0.4, 0.7, 1.6), (0.45, 0.65, 1.8)),
    Cut(11.0, 13.6, "padaria", (0.5, 0.5, 1.05), (0.5, 0.55, 1.25)),
    Cut(13.6, 15.4, "hieroglifos", (0.5, 0.45, 1.1), (0.5, 0.5, 1.25), glow=((0.3, 0.25), (0.65, 0.7))),
    Cut(15.4, 17.5, "grafite", (0.55, 0.45, 1.1), (0.55, 0.5, 1.3), glow=((0.7, 0.3), (0.6, 0.6))),
    Cut(17.5, 19.6, "hieroglifos", (0.4, 0.65, 1.6), (0.45, 0.6, 1.85), glow=((0.3, 0.7), (0.7, 0.35))),
    Cut(19.6, 21.6, "papiro", (0.5, 0.5, 1.1), (0.5, 0.45, 1.3)),
    Cut(21.6, 23.4, "papiro", (0.45, 0.55, 1.7), (0.55, 0.5, 1.95)),
    Cut(23.4, 25.12, "piramide", (0.5, 0.72, 1.7), (0.5, 0.6, 1.9)),
]

# ---------------------------------------------------------------- split-screen (25–45 s)
SPLIT0, SPLIT1, SWITCH = 25.12, 45.2, 33.1
HALF = H // 2
F_TAG = str(FONTS / "BeVietnamPro-Bold.ttf")


@lru_cache(maxsize=4)
def tag(text, color):
    font = ImageFont.truetype(F_TAG, 58)
    w = int(font.getlength(text)) + 50
    im = Image.new("RGBA", (w, 92), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w - 1, 91), radius=16, fill=color + (235,))
    d.text((w / 2, 46), text, font=font, fill=(255, 255, 255, 255), anchor="mm")
    return np.asarray(im)


def split(t):
    p = (t - SPLIT0) / (SPLIT1 - SPLIT0)
    top_img = "banquete" if t < 29.2 or t >= SWITCH else "acougue"
    bot_img = "osso" if t < 37.6 else "raiox"
    top = camera(IMG[top_img], W, HALF, 0.5, 0.5, lerp(1.0, 1.15, p))
    bot = camera(IMG[bot_img], W, HALF, 0.5, 0.55, lerp(1.15, 1.0, p))
    # o lado da narração fica em destaque, o outro escurece
    k = ease((t - SWITCH + 0.2) / 0.4)
    top = (top * lerp(1.0, 0.45, k)).astype(np.uint8)
    bot = (bot * lerp(0.45, 1.0, k)).astype(np.uint8)
    # entrada: metades deslizam das laterais
    e = ease((t - SPLIT0) / 0.3)
    frame = np.zeros((H, W, 3), np.uint8)
    ox = int((1 - e) * W)
    frame[:HALF, ox:] = top[:, : W - ox]
    frame[HALF:, : W - ox] = bot[:, ox:]
    frame[HALF - 4:HALF + 4] = (230, 180, 60)
    paste(frame, tag("A DIETA", (190, 120, 20)), 40 + tag("A DIETA", (190, 120, 20)).shape[1] / 2 - ox, 90)
    tb = tag("REGISTROS MÉDICOS", (25, 95, 160))
    paste(frame, tb, 40 + tb.shape[1] / 2 + ox, H - 110)
    return frame


# ---------------------------------------------------------------- hook e subida final
@lru_cache(maxsize=1)
def red_x():
    S = 1000
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    d.line((120, 120, S - 120, S - 120), fill=255, width=150)
    d.line((S - 120, 120, 120, S - 120), fill=255, width=150)
    rng = np.random.default_rng(3)
    noise = rng.random((S // 4, S // 4)).astype(np.float32)
    noise = cv2.resize(noise, (S, S), interpolation=cv2.INTER_LINEAR)
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(2))).astype(np.float32) / 255
    a *= np.clip(0.55 + noise * 0.6, 0, 1)  # textura de tinta de carimbo
    rgba = np.zeros((S, S, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 225, 22, 22
    rgba[..., 3] = (a * 240).astype(np.uint8)
    return rgba


STAMP = 0.12


def hook(t):
    sh = 0
    if STAMP <= t < STAMP + 0.4:
        sh = 26 * (1 - (t - STAMP) / 0.4)
    fr = camera(IMG["piramide"], W, H, 0.5 + sh * math.sin(t * 95) / 4000,
                0.5 + sh * math.cos(t * 80) / 6000, lerp(1.0, 1.06, t / 3.56))
    if t >= STAMP:
        k = ease((t - STAMP) / 0.09)
        paste(fr, red_x(), W / 2, 880, lerp(2.4, 0.98, k))
        if t < STAMP + 0.07:
            fr[:] = np.clip(fr.astype(np.int16) + 90, 0, 255).astype(np.uint8)
    return fr


RISE0 = 45.2


def rise(t):
    p = ease((t - RISE0) / 2.9)
    v = lerp(0.82, 0.28, p)
    speed = abs(lerp(0.82, 0.28, ease((t + 1 / FPS - RISE0) / 2.9)) - v)
    z = lerp(1.7, 1.6, p) * (1 + 0.03 * max(0, t - RISE0 - 2.9))
    return camera(IMG["piramide"], W, H, 0.5, v, z, blur_y=speed * 2048 * 1.4 * 1.6)


def scene(t):
    if t < 3.56:
        return hook(t)
    for c in CUTS:
        if c.t0 <= t < c.t1:
            return c.render(t)
    if t < SPLIT1:
        return split(t)
    return rise(t)


# ---------------------------------------------------------------- legendas
F_CAP = str(FONTS / "BeVietnamPro-Bold.ttf")


def clean(w):
    return w.replace("...", "").replace("…", "").strip(".,:;").upper()


CHUNKS, cur = [], []
for i, (w, s, e) in enumerate(WORDS):
    cur.append(i)
    nxt = WORDS[i + 1][1] if i + 1 < len(WORDS) else None
    if w.endswith((".", ",", ":", "?", "...")) or len(cur) == 3 or (nxt and nxt - e > 0.35):
        CHUNKS.append(cur)
        cur = []
if cur:
    CHUNKS.append(cur)


@lru_cache(maxsize=512)
def caption_img(ci, active):
    idx = CHUNKS[ci]
    words = [clean(WORDS[i][0]) for i in idx]
    size = 104
    while True:
        font = ImageFont.truetype(F_CAP, size)
        space = font.getlength(" ")
        widths = [font.getlength(w) for w in words]
        if sum(widths) + space * (len(words) - 1) <= W - 140:
            break
        size -= 6
    tw = int(sum(widths) + space * (len(words) - 1)) + 60
    th = int(size * 2.0) + 40
    im = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    x = 30
    for j, (w, ww) in enumerate(zip(words, widths)):
        col = (255, 34, 34, 255) if idx[j] == active else (255, 255, 255, 255)
        dr.text((x + 5, th // 2 + 5), w, font=font, fill=(0, 0, 0, 150), anchor="lm",
                stroke_width=12, stroke_fill=(0, 0, 0, 150))
        dr.text((x, th // 2), w, font=font, fill=col, anchor="lm",
                stroke_width=10, stroke_fill=(0, 0, 0, 255))
        x += ww + space
    return np.asarray(im)


def paste(frame, rgba, cx, cy, scale=1.0):
    if scale != 1.0:
        rgba = cv2.resize(rgba, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = rgba.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    x1, y1, x2, y2 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if x2 <= x1 or y2 <= y1:
        return
    sub = rgba[y1 - y0:y2 - y0, x1 - x0:x2 - x0].astype(np.float32)
    a = sub[..., 3:4] / 255.0
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = (roi * (1 - a) + sub[..., :3] * a).astype(np.uint8)


def overlays(frame, t):
    y = 1480 if t < 3.56 else (HALF if SPLIT0 <= t < SPLIT1 else 1350)
    for ci, idx in enumerate(CHUNKS):
        s = WORDS[idx[0]][1]
        nxt = WORDS[CHUNKS[ci + 1][0]][1] if ci + 1 < len(CHUNKS) else DUR
        e = min(nxt, WORDS[idx[-1]][2] + 0.45)
        if s <= t < e:
            active = max([i for i in idx if WORDS[i][1] <= t], default=idx[0])
            paste(frame, caption_img(ci, active), W / 2, y, 0.82 + 0.18 * ease((t - s) / 0.09))
            break


NX, NY = np.meshgrid(np.linspace(0, 1, W, dtype=np.float32), np.linspace(0, 1, H, dtype=np.float32))
VIGNETTE = (1 - 0.45 * np.clip(((NX - 0.5) ** 2 + (NY - 0.5) ** 2 * 0.6) * 2.4, 0, 1))[..., None]
rng = np.random.default_rng(7)
GRAIN = [rng.normal(0, 5, (H // 2, W // 2)).astype(np.float32) for _ in range(6)]


def finish(frame, i):
    f = frame.astype(np.float32) * VIGNETTE
    f += cv2.resize(GRAIN[i % 6], (W, H))[..., None]
    return np.clip(f, 0, 255).astype(np.uint8)


def render_frame(t, i):
    fr = scene(t)
    if not fr.flags.writeable:
        fr = fr.copy()
    overlays(fr, t)
    return finish(fr, i)


def main():
    if PREVIEW:
        for t in [14.5, 16.5, 18.5, 30, 38]:
            Image.fromarray(render_frame(t, 0)).resize((360, 640)).save(
                ROOT / "preview" / f"f_{t:05.2f}.jpg")
        return
    ff = subprocess.Popen([
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
        "-crf", "16", "-pix_fmt", "yuv420p", str(ROOT / "video_sem_audio.mp4")], stdin=subprocess.PIPE)
    for i in range(int(DUR * FPS)):
        ff.stdin.write(render_frame(i / FPS, i).tobytes())
        if i % 150 == 0:
            print(f"{i / FPS:5.1f}s", flush=True)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
