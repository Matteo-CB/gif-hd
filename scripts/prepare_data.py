"""Construit le banc de mesure (data/bench) et les paires d'entraînement (data/train)."""
import argparse
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gifhd.degrade import degrade, random_spec, to_gif, shrink, Spec      # noqa: E402
from gifhd.ff import run, tool, decode, ROOT                              # noqa: E402

RAW, BENCH, TRAIN = ROOT / "data/raw", ROOT / "data/bench", ROOT / "data/train"
# nom, fichier, départ (s), une image sur N, largeur, hauteur : jamais utilisés à l'entraînement
CLIPS = [("classe", "classroom", 5, 2, 1920, 1080), ("anime", "bigbuckbunny", 1, 2, 1280, 720),
         ("fruits", "fruit-and-vegetable-detection", 10, 4, 960, 536),
         ("visage", "head-pose-face-detection-female", 10, 1, 768, 432)]
TRAIN_VIDEOS = ["car-detection", "people-detection", "store-aisle-detection", "bottle-detection"]


def bench():
    BENCH.mkdir(parents=True, exist_ok=True)

    def one(c):
        name, src, start, step, w, h = c
        out = BENCH / f"{name}.mkv"
        run([tool("ffmpeg"), "-v", "error", "-y", "-ss", start, "-i", RAW / f"videos/{src}.mp4", "-vf",
             f"select='not(mod(n,{step}))',scale={w}:{h}:flags=lanczos,format=gbrp", "-fps_mode", "passthrough",
             "-frames:v", 24, "-c:v", "ffv1", out])
        hr = decode(out)
        for s in (2, 4):
            for tag, d in (("diffusion", "sierra2_4a"), ("bayer", "bayer:bayer_scale=3"), ("aucun", "none")):
                to_gif(shrink(hr, s), BENCH / f"{name}_x{s}_{tag}.gif", Spec(dither=d))
    with ThreadPoolExecutor(4) as e:
        list(e.map(one, CLIPS))


def train(variants, hard):
    TRAIN.mkdir(parents=True, exist_ok=True)
    jobs = []
    photos = sorted(p for p in (RAW / "bsds").rglob("*.jpg") if "images" in p.parts and not p.name.startswith("._")
                    and min(Image.open(p).size) >= 321)
    for i, p in enumerate(photos):
        jobs += [("photo", p, i * 10 + v) for v in range(variants)]
    for i, v in enumerate(TRAIN_VIDEOS):
        fr = decode(RAW / f"videos/{v}.mp4", (480, 272))
        k = np.linspace(0, len(fr) - 12, 40 * variants).astype(int)
        jobs += [("video", fr[[a, a + 2, a + 4]], 900000 + i * 1000 + j) for j, a in enumerate(k)]
    W, H, P = 384, 256, 24

    def one(job):
        kind, src, seed = job
        rng = random.Random(seed)
        if kind == "photo":   # un mouvement de caméra inventé transforme une photo en petite séquence
            a = np.array(Image.open(src).convert("RGB"))
            if a.shape[0] > a.shape[1]:
                a = np.rot90(a)
            still = rng.random() < .35
            vx, vy = (0, 0) if still else (rng.randint(-6, 6), rng.randint(-6, 6))
            x, y = rng.randint(P, a.shape[1] - W - P), rng.randint(P, a.shape[0] - H - P)
            seq = np.stack([a[y + k * vy:y + k * vy + H, x + k * vx:x + k * vx + W] for k in (-1, 0, 1)])
        else:
            x, y = rng.randint(0, 480 - W) // 2 * 2, rng.randint(0, 272 - H) // 2 * 2
            seq = src[:, y:y + H, x:x + W]
        clean, gif = degrade(np.ascontiguousarray(seq), 2, random_spec(rng, hard))
        return seq[1], clean[1], gif

    with ThreadPoolExecutor(4) as e:
        r = list(e.map(one, jobs))
    np.savez(TRAIN / "x2.npz", hr=np.stack([a for a, _, _ in r]), clean=np.stack([b for _, b, _ in r]),
             gif=np.stack([c for _, _, c in r]))
    print(len(r), "séquences")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=["bench", "train", "all"])
    a.add_argument("--variants", type=int, default=2)
    a.add_argument("--hard", action="store_true", help="ajoute gifsicle --lossy et les doubles encodages")
    o = a.parse_args()
    cv2.setNumThreads(1)
    if o.part != "train":
        bench()
    if o.part != "bench":
        train(o.variants, o.hard)
