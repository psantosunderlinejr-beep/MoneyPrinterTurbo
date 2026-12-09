"""Monta o Short do Mary Celeste (1080x1920, 30 fps, 55 s)."""
import math
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
A = ROOT / "assets"
FONTS = ROOT.parent / "resource" / "fonts"
W, H, FPS, DUR = 1080, 1920, 30, 55.0
PREVIEW = "--preview" in sys.argv  # renderiza só alguns quadros para conferir

# ---------------------------------------------------------------- narração
# (início original, fim original, deslocamento) — reposiciona cada trecho.
SEGMENTS = [
    (0.00, 3.84, 0.00),    # hook
    (3.84, 22.16, -0.76),  # convés
    (22.16, 39.08, -0.80),  # rota + carga + bote
    (39.08, 39.84, 1.20),  # Motim?
    (39.84, 40.76, 1.50),  # Piratas?
    (40.76, 43.24, 1.82),  # Vapores...
    (43.24, 45.66, 1.96),  # Ninguém nunca voltou...
    (45.66, 46.76, 2.14),  # E até hoje...
    (46.76, 49.48, 5.20),  # a única pista... (após o corte da música)
]


def out_time(t):
    for s, e, off in SEGMENTS:
        if s <= t < e:
            return t + off
    return t + SEGMENTS[-1][2]


WORDS = []
for line in (ROOT / "words.txt").read_text(encoding="utf-8").splitlines():
    w, s, e = line.rsplit(" ", 2)
    WORDS.append((w, out_time(float(s)), out_time(float(e))))


# ---------------------------------------------------------------- imagens
def load(name, scale=1.40625):
    img = cv2.imread(str(A / name), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if scale != 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    return img


IMG = {k: load(f) for k, f in {
    "mesa": "01_mesa.png", "conves": "02_conves.png", "leme": "03_leme.png",
    "deriva": "04_deriva.png", "barris": "06_barris.png", "bote": "07_bote.png",
    "oceano": "08_oceano.png"}.items()}
MAP = load("05_mapa.png", scale=1.0)

GX, GY = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
NX, NY = GX / W, GY / H


def depth(kind):
    if kind == "sea":
        d = NY ** 1.3
    elif kind == "tunnel":
        r = np.sqrt(((NX - 0.5) * 0.75) ** 2 + (NY - 0.45) ** 2) / 0.6
        d = 0.45 * NY + 0.65 * r
    else:  # table / deck
        d = 0.8 * NY + 0.25 * np.abs(NX - 0.5)
    d = np.clip(d, 0, 1).astype(np.float32)
    return cv2.GaussianBlur(d, (0, 0), 25) - 0.5


DEPTH = {k: depth(k) for k in ("sea", "tunnel", "table")}


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def lerp(a, b, x):
    return a + (b - a) * x


class Shot:
    def __init__(self, t0, t1, img, dkind, start, end, par=(50, 0, 0.05),
                 roll=0.0, punches=(), shake=None):
        self.t0, self.t1, self.img, self.d = t0, t1, IMG[img], DEPTH[dkind]
        self.start, self.end = start, end  # (u, v, zoom)
        self.par, self.roll, self.punches, self.shake = par, roll, punches, shake

    def zoom_mult(self, t):
        m = 1.0
        for on, off in self.punches:
            if on <= t < off:
                m = lerp(1.0, 1.15, ease((t - on) / 0.07))
        return m

    def render(self, t):
        src = self.img
        hs, ws = src.shape[:2]
        p = (t - self.t0) / (self.t1 - self.t0)
        e = ease(p)
        u = lerp(self.start[0], self.end[0], e)
        v = lerp(self.start[1], self.end[1], e)
        z = lerp(self.start[2], self.end[2], e) * self.zoom_mult(t)
        half_u, half_v = 0.5 / z, 0.5 / z
        u = min(max(u, half_u), 1 - half_u)
        v = min(max(v, half_v), 1 - half_v)
        k = ws / W / z
        px, py, kz = self.par
        prog = 2 * p - 1  # -1 → 1: câmera atravessa a cena
        dx, dy = GX - W / 2, GY - H / 2
        if self.roll:
            a = math.radians(self.roll * math.sin(2 * math.pi * t / 4.2))
            ca, sa = math.cos(a), math.sin(a)
            dx, dy = ca * dx - sa * dy, sa * dx + ca * dy
        s = 1 + kz * prog * self.d * 2
        ox, oy = px * prog * self.d * 2, py * prog * self.d * 2
        if self.shake and t - self.t0 < self.shake[1]:
            amp = self.shake[0] * (1 - (t - self.t0) / self.shake[1])
            ox = ox + amp * math.sin(t * 90)
            oy = oy + amp * math.cos(t * 77)
        mx = (u * ws + (dx / s - ox) * k).astype(np.float32)
        my = (v * hs + (dy / s - oy) * k).astype(np.float32)
        return cv2.remap(src, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# ---------------------------------------------------------------- mapa
INK = (58, 34, 18)
RED = (205, 22, 22)
F_MAP = ImageFont.truetype(str(FONTS / "Charm-Bold.ttf"), 64)
F_MAP_S = ImageFont.truetype(str(FONTS / "Charm-Bold.ttf"), 50)


def bezier(p0, p1, p2, n=120):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)


NYC, FOUND, GIB = (236, 416), (1327, 462), (1570, 524)
ROUTE = np.vstack([bezier(NYC, (700, 330), (1105, 452)),
                   np.linspace((1105, 452), FOUND, 40)[1:]])
seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ROUTE, axis=0), axis=1))]
ROUTE_LEN = seg / seg[-1]


class MapShot:
    def __init__(self, t0, t1, draw0, draw1):
        self.t0, self.t1, self.draw0, self.draw1 = t0, t1, draw0, draw1
        self.cam = None

    def render(self, t):
        p = (t - self.t0) / (self.t1 - self.t0)
        z = lerp(1.0, 1.18, ease(p))
        S = H / MAP.shape[0] * z  # px de saída por px do mapa
        q = ease((t - self.draw0) / (self.draw1 - self.draw0))
        n = max(2, int(np.searchsorted(ROUTE_LEN, q)) + 1)
        pts = ROUTE[:n]
        tip = pts[-1]
        hw, hh = W / 2 / S, H / 2 / S
        cx = min(max(tip[0] + 60, hw), MAP.shape[1] - hw)
        cy = min(max(450, hh), MAP.shape[0] - hh)
        M = np.float32([[S, 0, W / 2 - cx * S], [0, S, H / 2 - cy * S]])
        frame = cv2.warpAffine(MAP, M, (W, H), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REFLECT)
        im = Image.fromarray(frame)
        dr = ImageDraw.Draw(im, "RGBA")
        to = lambda xy: (xy[0] * S + M[0, 2], xy[1] * S + M[1, 2])
        lab = lambda xy, txt, f, dx=0, dy=0: dr.text(
            (to(xy)[0] + dx, to(xy)[1] + dy), txt, font=f, fill=INK + (235,), anchor="mm")
        lab(NYC, "Nova York", F_MAP, 20, -70)
        lab((1110, 470), "Açores", F_MAP, -10, 80)
        out = [to(xy) for xy in pts]
        if len(out) > 1:
            dr.line(out, fill=RED + (90,), width=26, joint="curve")
            dr.line(out, fill=RED + (255,), width=11, joint="curve")
        x, y = out[-1]
        dr.ellipse((x - 14, y - 14, x + 14, y + 14), fill=RED + (255,))
        if t >= self.draw1:  # X onde foi achado + rumo planejado
            k = ease((t - self.draw1) / 0.15)
            r = 34 * (2 - k)
            fx, fy = to(FOUND)
            dr.line((fx - r, fy - r, fx + r, fy + r), fill=RED + (255,), width=12)
            dr.line((fx - r, fy + r, fx + r, fy - r), fill=RED + (255,), width=12)
            gx, gy = to(GIB)
            for i in range(0, 10, 2):
                a, b = i / 10, (i + 1) / 10
                dr.line((lerp(fx, gx, a), lerp(fy, gy, a), lerp(fx, gx, b), lerp(fy, gy, b)),
                        fill=RED + (150,), width=7)
            lab(FOUND, "4 dez. 1872", F_MAP_S, 0, -85)
        return np.array(im)


# ---------------------------------------------------------------- plano de cortes
P = lambda on, off: (on, off)
SHOTS = [
    Shot(0.0, 3.3, "mesa", "table", (0.42, 0.70, 1.75), (0.44, 0.69, 1.90),
         par=(25, 10, 0.03), roll=1.4, shake=(14, 0.45)),
    Shot(3.3, 8.3, "deriva", "sea", (0.5, 0.78, 1.55), (0.5, 0.70, 1.40), par=(70, 0, 0.06), roll=0.8),
    Shot(8.3, 14.0, "deriva", "sea", (0.55, 0.44, 1.30), (0.55, 0.47, 1.55), par=(60, 0, 0.05), roll=0.6),
    Shot(14.0, 18.0, "conves", "table", (0.5, 0.55, 1.10), (0.5, 0.52, 1.30), par=(70, 20, 0.06), roll=0.7),
    Shot(18.0, 21.45, "leme", "table", (0.48, 0.52, 1.15), (0.50, 0.50, 1.35), par=(60, 0, 0.05), roll=0.6),
    MapShot(21.15, 25.05, 21.5, 24.6),
    Shot(25.05, 32.2, "barris", "tunnel", (0.5, 0.52, 1.05), (0.5, 0.50, 1.20), par=(40, 10, 0.09),
         punches=[P(25.9, 28.4), P(30.3, 32.2)]),
    Shot(32.2, 34.9, "mesa", "table", (0.5, 0.45, 1.10), (0.5, 0.47, 1.20), par=(50, 0, 0.05),
         roll=0.8, punches=[P(34.0, 34.9)]),
    Shot(34.9, 40.2, "bote", "table", (0.5, 0.45, 1.05), (0.52, 0.45, 1.18), par=(60, 0, 0.05),
         roll=0.7, punches=[P(36.8, 40.2)]),
    Shot(40.2, 47.9, "oceano", "sea", (0.5, 0.40, 1.20), (0.6, 0.30, 1.75), par=(60, 0, 0.05), roll=0.5),
    # termina no mesmo enquadramento do início → loop perfeito
    Shot(47.9, 55.0, "mesa", "table", (0.45, 0.62, 1.05), (0.42, 0.70, 1.75),
         par=(30, 10, 0.03), roll=1.4),
]
WHIP = (21.15, 21.45)


def motion_blur(img, size):
    size = int(size)
    if size < 3:
        return img
    k = np.zeros((1, size), np.float32)
    k[0, :] = 1.0 / size
    return cv2.filter2D(img, -1, k)


def scene(t):
    if WHIP[0] <= t < WHIP[1]:
        a = SHOTS[4].render(t)
        b = SHOTS[5].render(t)
        x = ease((t - WHIP[0]) / (WHIP[1] - WHIP[0]))
        off = int(x * W)
        frame = np.empty_like(a)
        frame[:, : W - off] = a[:, off:]
        frame[:, W - off:] = b[:, : off]
        return motion_blur(frame, 140 * math.sin(math.pi * x) + 1)
    for s in SHOTS:
        if s.t0 <= t < s.t1:
            return s.render(t)
    return SHOTS[-1].render(min(t, DUR - 1e-3))


# ---------------------------------------------------------------- textos
F_CAP = str(FONTS / "BeVietnamPro-Bold.ttf")


def clean(w):
    return w.replace("...", "").replace("…", "").strip(".,:;").upper()


CHUNKS = []
cur = []
for i, (w, s, e) in enumerate(WORDS):
    cur.append(i)
    brk = w.endswith((".", ",", ":", "?", "...")) or len(cur) == 3
    nxt = WORDS[i + 1][1] if i + 1 < len(WORDS) else None
    if brk or (nxt is not None and nxt - e > 0.35):
        CHUNKS.append(cur)
        cur = []
if cur:
    CHUNKS.append(cur)


@lru_cache(maxsize=512)
def caption_img(ci, active):
    idx = CHUNKS[ci]
    words = [clean(WORDS[i][0]) for i in idx]
    size = 104
    font = ImageFont.truetype(F_CAP, size)
    space = font.getlength(" ")
    widths = [font.getlength(w) for w in words]
    while sum(widths) + space * (len(words) - 1) > W - 140:
        size -= 6
        font = ImageFont.truetype(F_CAP, size)
        space = font.getlength(" ")
        widths = [font.getlength(w) for w in words]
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


@lru_cache(maxsize=1)
def title_img():
    lines = ["ELES SUMIRAM", "NO MEIO DO JANTAR"]
    size = 118
    font = ImageFont.truetype(F_CAP, size)
    while max(font.getlength(l) for l in lines) > W - 120:
        size -= 4
        font = ImageFont.truetype(F_CAP, size)
    im = Image.new("RGBA", (W, 330), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        dr.text((W / 2 + 6, 90 + i * 140 + 6), l, font=font, fill=(0, 0, 0, 160), anchor="mm",
                stroke_width=14, stroke_fill=(0, 0, 0, 160))
        dr.text((W / 2, 90 + i * 140), l, font=font, fill=(255, 214, 10, 255), anchor="mm",
                stroke_width=12, stroke_fill=(0, 0, 0, 255))
    return np.asarray(im)


def paste(frame, rgba, cx, cy, scale=1.0):
    if scale != 1.0:
        rgba = cv2.resize(rgba, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = rgba.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    x1, y1 = max(x0, 0), max(y0, 0)
    x2, y2 = min(x0 + w, W), min(y0 + h, H)
    if x2 <= x1 or y2 <= y1:
        return
    sub = rgba[y1 - y0:y2 - y0, x1 - x0:x2 - x0].astype(np.float32)
    a = sub[..., 3:4] / 255.0
    roi = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = (roi * (1 - a) + sub[..., :3] * a).astype(np.uint8)


def overlays(frame, t):
    if t < 3.25:  # título amarelo do hook
        sc = 1.0 + 0.35 * (1 - ease(t / 0.12))
        paste(frame, title_img(), W / 2, 430, sc)
    for ci, idx in enumerate(CHUNKS):
        s = WORDS[idx[0]][1]
        nxt = WORDS[CHUNKS[ci + 1][0]][1] if ci + 1 < len(CHUNKS) else DUR
        e = min(nxt, WORDS[idx[-1]][2] + 0.45)
        if s <= t < e:
            active = idx[0]
            for i in idx:
                if WORDS[i][1] <= t:
                    active = i
            sc = 0.82 + 0.18 * ease((t - s) / 0.09)
            paste(frame, caption_img(ci, active), W / 2, 1300, sc)
            break


# ---------------------------------------------------------------- acabamento
VIGNETTE = (1 - 0.55 * np.clip(((NX - 0.5) ** 2 + (NY - 0.5) ** 2 * 0.6) * 2.4, 0, 1))[..., None]
rng = np.random.default_rng(7)
GRAIN = [rng.normal(0, 7, (H // 2, W // 2, 1)).astype(np.float32) for _ in range(6)]


def finish(frame, i):
    f = frame.astype(np.float32) * VIGNETTE
    g = cv2.resize(GRAIN[i % len(GRAIN)], (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    f += g
    return np.clip(f, 0, 255).astype(np.uint8)


def main():
    out = ROOT / "video_sem_audio.mp4"
    if PREVIEW:
        for t in [0.1, 1.5, 5, 11, 16, 20, 21.3, 22.5, 24.9, 27, 31, 34.5, 38, 44, 50, 54.9]:
            fr = scene(t)
            overlays(fr, t)
            fr = finish(fr, 0)
            Image.fromarray(fr).resize((360, 640)).save(ROOT / "preview" / f"f_{t:05.1f}.jpg")
        return
    ff = subprocess.Popen([
        "ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
        "-crf", "17", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    n = int(DUR * FPS)
    for i in range(n):
        t = i / FPS
        fr = scene(t)
        overlays(fr, t)
        ff.stdin.write(finish(fr, i).tobytes())
        if i % 150 == 0:
            print(f"{t:5.1f}s", flush=True)
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    main()
