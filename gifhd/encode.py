"""Encodage : GIF (gifski, ffmpeg, encodeur maison) et formats à vraies couleurs (WebP, MP4)."""
import io
import tempfile
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, GifImagePlugin
from .ff import run, tool, raw_in, ROOT


def save_mp4(frames, path, fps, crf=18):
    f = frames[:, :frames.shape[1] // 2 * 2, :frames.shape[2] // 2 * 2]
    run([tool("ffmpeg"), "-v", "error", "-y", *raw_in(f, fps), "-c:v", "libx264", "-crf", crf, "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", path], f.tobytes())


def save_webp(frames, path, fps, quality=90, lossless=None):
    """WebP animé. `lossless=None` choisit seul : sans perte quand cela coûte moins de 4,5 fois le poids normal.

    Le WebP avec perte divise par deux la définition des couleurs. Invisible sur un film, mais un texte
    coloré ou un dessin en à-plats bave. Or c'est justement là que le mode sans perte reste léger.
    """
    im = [Image.fromarray(f) for f in frames]

    def put(images, out, sure):
        images[0].save(out, "WEBP", save_all=True, append_images=images[1:], duration=round(1000 / fps), loop=0,
                       quality=60 if sure else quality, method=2, lossless=sure)
        return out
    if lossless is None:
        a, b = [put(im[:3], io.BytesIO(), s).tell() for s in (True, False)]
        lossless = a < 4.5 * b
    put(im, path, lossless)
    return lossless


def gif_gifski(frames, path, fps, quality=100, extra=()):
    with tempfile.TemporaryDirectory() as d:
        for i, f in enumerate(frames):
            cv2.imwrite(f"{d}/{i:05d}.png", f[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
        run([tool("gifski"), "-q", "--fps", f"{fps:g}", "-W", frames.shape[2], "-Q", quality, *extra, "-o", path,
             *sorted(Path(d).glob("*.png"))])


def gif_ffmpeg(frames, path, fps, dither="sierra2_4a", colors=256):
    run([tool("ffmpeg"), "-v", "error", "-y", *raw_in(frames, fps), "-filter_complex",
         f"[0]split[a][b];[a]palettegen=max_colors={colors}[p];[b][p]paletteuse=dither={dither}", path], frames.tobytes())


def gifsicle(path, lossy=0):
    run([tool("gifsicle"), "-O3", *([f"--lossy={lossy}"] if lossy else []), "-b", path])


@lru_cache(None)
def blue_noise(n=64, sigma=1.9, seed=0):
    """Masque à bruit bleu par vides et amas (Ulichney). Calculé une fois, puis gardé sur disque."""
    p = ROOT / "data" / f"bluenoise_{n}.npy"
    if p.exists():
        return np.load(p)
    d = np.minimum(np.arange(n), n - np.arange(n)) ** 2
    g = np.exp(-np.add.outer(d, d) / (2 * sigma ** 2))
    rng, on, e = np.random.default_rng(seed), np.zeros((n, n), bool), np.zeros((n, n))

    def flip(i, j, s):
        nonlocal e
        on[i, j] = s > 0
        e += s * np.roll(np.roll(g, i, 0), j, 1)

    def pick(best):
        return np.unravel_index((np.where(on, e, -1e9)).argmax() if best else (np.where(on, 1e9, e)).argmin(), e.shape)

    for k in rng.choice(n * n, n * n // 10, replace=False):
        flip(k // n, k % n, 1)
    while True:
        a = pick(True)
        flip(*a, -1)
        b = pick(False)
        flip(*b, 1)
        if a == b:
            break
    start, e0, rank, m = on.copy(), e.copy(), np.zeros((n, n), int), int(on.sum())
    for r in range(m - 1, -1, -1):
        a = pick(True)
        rank[a] = r
        flip(*a, -1)
    on, e = start.copy(), e0.copy()
    for r in range(m, n * n):
        b = pick(False)
        rank[b] = r
        flip(*b, 1)
    out = ((rank + .5) / (n * n)).astype(np.float32)
    p.parent.mkdir(exist_ok=True)
    np.save(p, out)
    return out


def palette(frames, k=255, samples=600_000, seed=0, start=None, steps=16, fair=.75):
    """Palette par k-means pondéré dans Oklab, amorcée par k-means++ ou par la palette précédente.

    Chaque couleur pèse (nombre de pixels) ** fair : avec 1, un grand fond gris prend presque toutes
    les places et les petites zones vives perdent leur teinte. Mesuré : .75 est le meilleur compromis.
    """
    from scipy.spatial import cKDTree
    px = frames.reshape(-1, 3)
    px = px[np.linspace(0, len(px) - 1, min(samples, len(px))).astype(int)]
    q = (px >> 3).astype(int)
    key = q[:, 0] << 10 | q[:, 1] << 5 | q[:, 2]
    n = np.bincount(key, minlength=32768)
    used = np.flatnonzero(n)
    X = oklab(np.stack([np.bincount(key, px[:, d], 32768)[used] / n[used] for d in range(3)], 1)).astype(np.float64)
    w = n[used] ** fair
    if len(X) <= k:
        return np.unique(from_oklab(X), axis=0)
    if start is None:
        rng = np.random.default_rng(seed)
        C = [X[np.argmax(w)]]
        d = ((X - C[0]) ** 2).sum(1)
        for _ in range(k - 1):
            C.append(X[rng.choice(len(X), p=d * w / (d * w).sum())])
            d = np.minimum(d, ((X - C[-1]) ** 2).sum(1))
        C = np.array(C)
    else:
        C = oklab(np.array(start, np.float32).reshape(-1, 3)).astype(np.float64)
    for _ in range(steps):
        i = cKDTree(C).query(X)[1]
        m = np.bincount(i, w, len(C))
        s = np.stack([np.bincount(i, w * X[:, d], len(C)) for d in range(3)], 1)
        C = np.where(m[:, None] > 0, s / np.maximum(m, 1e-9)[:, None], C)
    return np.unique(from_oklab(C), axis=0)


M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566],
               [.0883024619, .2817188376, .6299787005]])
M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099],
               [.0259040371, .7827717662, -.8086757660]])


def to_linear(x):
    x = np.asarray(x, np.float32) / 255
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055) * 255


def oklab(rgb):
    return np.cbrt(to_linear(rgb) @ M1.T) @ M2.T


def from_oklab(lab):
    return to_srgb((lab @ np.linalg.inv(M2).T) ** 3 @ np.linalg.inv(M1).T).round().astype(np.uint8)


@lru_cache(None)
def _grid(bits):
    n, s = 1 << bits, 256 >> bits
    return (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) * s + s // 2) * NEAR


# distance pour choisir la couleur la plus proche : le mélange se fait en RVB, la mesurer là gagne 0,8 dB sur Oklab
NEAR = np.sqrt([2.0, 4.0, 3.0])


def _lut(pal, bits):
    """Couleur de palette la plus proche pour chaque couleur possible, à `bits` bits par canal."""
    from scipy.spatial import cKDTree
    return cKDTree(np.asarray(pal, float) * NEAR).query(_grid(bits), workers=-1)[1].astype(np.uint8)


def gif_blue(frames, path, fps, colors=255, plan=8, strength=.7, keep=2.0, lossy=0, local=.5):
    """Encodeur maison : plan de mélange de Knoll, masque à bruit bleu immobile, pixels stables réutilisés.

    Le masque ne bouge pas, donc une zone fixe donne exactement les mêmes couleurs : elle ne
    scintille pas et ne coûte presque rien. Pour chaque pixel, `plan` couleurs de palette dont la
    moyenne vaut la couleur voulue sont préparées, puis le masque choisit laquelle afficher.
    Si plus de `local` de l'image change, elle reçoit sa propre palette, calculée sur les seuls
    pixels redessinés : l'image affichée dépasse ainsi 256 couleurs. `local=1` garde une palette unique.
    """
    colors, bits = min(colors, 255), 6
    base = palette(frames, colors)
    base_lut = _lut(base, bits)
    t, h, w, _ = frames.shape
    m = blue_noise()
    m = np.tile(m, (h // 64 + 1, w // 64 + 1))[:h, :w]
    pick = (m * plan).astype(int)
    out, shown_src, shown, last = [], None, None, base
    for f in frames:
        c = f.astype(np.float32)
        if shown_src is None:
            todo = np.ones((h, w), bool)
        else:
            todo = np.abs(cv2.blur(c - shown_src, (3, 3))).max(-1) > keep
        src, pal, lut = c[todo], base, base_lut
        if local < 1 and todo.mean() > local:
            last = pal = palette(f[todo], colors, 120_000, start=last if len(last) > 200 else None, steps=5)
            lut = _lut(pal, bits)
        b = bits
        P = pal.astype(np.float32)
        order = np.argsort(np.argsort(P @ np.array([.299, .587, .114]))).astype(np.uint8)
        err, plans = 0, []
        for _ in range(plan):
            q = np.clip(src + err * strength, 0, 255).astype(int) >> (8 - b)
            i = lut[(q[:, 0] << 2 * b) | (q[:, 1] << b) | q[:, 2]]
            plans.append(i)
            err = err + src - P[i]
        pl = np.stack(plans, 1)
        pl = np.take_along_axis(pl, np.argsort(order[pl], 1, kind="stable"), 1)
        clear = len(pal)
        idx = np.full((h, w), clear, np.uint8)
        idx[todo] = pl[np.arange(len(pl)), pick[todo]]
        new = np.concatenate([pal, [[0, 0, 0]]]).astype(np.uint8)[idx]
        if shown is None:
            shown_src, shown = c.copy(), new
        else:
            same = todo & (new == shown).all(-1)
            shown[todo] = new[todo]
            shown_src[todo] = c[todo]
            idx[same] = clear
        out.append((idx, None if pal is base else pal))
    write_gif(out, base, path, fps)
    gifsicle(path, lossy)


def write_gif(images, base, path, fps):
    """Écrit des images indexées [(indices, palette locale ou None)] sans que Pillow ne touche aux indices.

    Dans chaque palette, l'indice qui suit la dernière couleur est transparent.
    """
    h, w = images[0][0].shape
    table = lambda p: (np.asarray(p, np.uint8).tobytes() + bytes(768))[:768]
    total = 0
    with open(path, "wb") as f:
        f.write(b"GIF89a" + w.to_bytes(2, "little") + h.to_bytes(2, "little") + b"\xf7\0\0" + table(base))
        f.write(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\0\0\0")
        for i, (idx, pal) in enumerate(images):
            due = round((i + 1) * 100 / fps)
            d, total = max(2, due - total), total + max(2, due - total)
            clear = len(base if pal is None else pal)
            f.write(b"\x21\xf9\x04\x05" + d.to_bytes(2, "little") + bytes([clear]) + b"\0")
            im = Image.fromarray(idx)
            im.encoderinfo = {"optimize": False, "include_color_table": False}
            blocks = GifImagePlugin.getdata(im, (0, 0))
            if pal is None:
                f.write(b"".join(blocks))
            else:                              # descripteur d'image réécrit avec une palette locale
                raw = b"".join(blocks)
                f.write(raw[:9] + bytes([0x87]) + table(pal) + raw[10:])
        f.write(b";")


def gif_bleu_qualite(frames, path, fps, quality=100):
    """Encodeur maison avec une qualité de 0 à 100 : plus elle baisse, plus on garde les pixels déjà affichés."""
    gif_blue(frames, path, fps, keep=2 + (100 - quality) / 10)


def fit(frames, path, fps, max_bytes, encoder=None, floor=40):
    """Cherche la meilleure qualité sous un poids maximal, puis réduit la taille si nécessaire."""
    encoder = encoder or gif_gifski
    scale = 1.0
    while True:
        f = frames if scale == 1 else np.stack(
            [cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for x in frames])
        lo, hi, best = floor, 100, None
        while lo <= hi:
            q = (lo + hi + 1) // 2
            encoder(f, path, fps, q)
            if Path(path).stat().st_size <= max_bytes:
                best, lo = q, q + 1
            else:
                hi = q - 1
        if best is not None:
            encoder(f, path, fps, best)
            return dict(quality=best, scale=round(scale, 3), bytes=Path(path).stat().st_size)
        scale *= .85
        if scale < .2:
            raise RuntimeError("Poids maximal trop petit pour ce GIF")
