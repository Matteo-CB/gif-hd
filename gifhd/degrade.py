"""Fabrique des paires (GIF abîmé, original) à partir d'images propres."""
import random
import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
import cv2
import numpy as np
from .ff import run, tool, raw_in
from .gifio import read_gif

DITHERS = ["sierra2_4a", "floyd_steinberg", "sierra2", "bayer:bayer_scale=1", "bayer:bayer_scale=2",
           "bayer:bayer_scale=3", "bayer:bayer_scale=4", "none"]
KERNELS = {"area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4, "linear": cv2.INTER_LINEAR}


@dataclass
class Spec:
    colors: int = 256
    dither: str = "sierra2_4a"
    per_frame: bool = False   # une palette par image
    kernel: str = "area"      # filtre de réduction
    lossy: int = 0            # gifsicle --lossy, 0 = désactivé
    generations: int = 1      # 2 = GIF réencodé, comme beaucoup de GIF d'internet

    dict = asdict


def random_spec(rng=random, hard=False):
    s = Spec(colors=rng.choice([32, 64, 96, 128, 192, 256, 256, 256]), dither=rng.choice(DITHERS),
             per_frame=rng.random() < .2, kernel=rng.choice(list(KERNELS)))
    if hard:
        s.lossy = rng.choice([0, 0, 0, 30, 60, 100])
        s.generations = rng.choice([1, 1, 1, 2])
    return s


def shrink(frames, scale, kernel="area"):
    if scale == 1:
        return frames
    h, w = frames.shape[1] // scale, frames.shape[2] // scale
    return np.stack([cv2.resize(f[:h * scale, :w * scale], (w, h), interpolation=KERNELS[kernel]) for f in frames])


def to_gif(frames, path, spec, fps=12.5):
    stats, new = ("single", ":new=1") if spec.per_frame else ("full", "")
    flt = (f"[0]split[a][b];[a]palettegen=max_colors={spec.colors}:stats_mode={stats}[p];"
           f"[b][p]paletteuse=dither={spec.dither}{new}")
    run([tool("ffmpeg"), "-v", "error", "-y", "-threads", "1", *raw_in(frames, fps), "-filter_complex", flt, path],
        frames.tobytes())
    if spec.lossy:
        run([tool("gifsicle"), "-O3", f"--lossy={spec.lossy}", "-b", path])


def degrade(hr, scale, spec):
    """[T,H,W,3] vers (petite version propre, images du GIF), toutes deux en uint8."""
    clean = shrink(hr, scale, spec.kernel)
    x = clean
    with tempfile.TemporaryDirectory() as d:
        for g in range(spec.generations):
            p = Path(d) / f"{g}.gif"
            to_gif(x, p, spec)
            x = read_gif(p).frames
    if len(x) != len(clean):   # ffmpeg fusionne les images identiques : on les répète
        x = np.concatenate([x, np.repeat(x[-1:], max(0, len(clean) - len(x)), 0)])[:len(clean)]
    return clean, x
