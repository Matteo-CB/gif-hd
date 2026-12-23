"""Banc de mesure. python -m gifhd.bench restore --scale 1   |   encode   |   chaine"""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path
import cv2
import numpy as np
from . import encode as E, metrics as M
from .degrade import shrink
from .ff import ROOT, decode
from .gifio import Clip, read_gif
from .restore import Net, default_model, restore

BENCH = ROOT / "data/bench"
TYPES = {"film": ["film", "classe", "fruits"], "visage": ["visage", "portrait"], "couleurs vives": ["neon"],
         "animation 3D": ["anime", "conte"], "dessin et jeu": ["dessin", "toon", "jeu"], "ecran": ["ecran", "texte"]}
CLIPS = [c for v in TYPES.values() for c in v]
KINDS = ["diffusion", "bayer", "aucun"]


def show(rows, name):
    keys = list(rows[0])
    print("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()) + " |")
    p = ROOT / "logs" / f"bench_{name}.json"
    p.write_text(json.dumps(rows, indent=1, ensure_ascii=False, default=float))


def up(fr, s):
    return fr if s == 1 else np.stack([cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4) for f in fr])


def bench_restore(o):
    """Compare le GIF brut, la méthode sans IA et le réseau, avec et sans verrou."""
    s, rows, nets = o.scale, [], [Net(p) for p in (o.models or [default_model(o.scale)]) if p]
    for c in o.clips:
        hr = decode(BENCH / f"{c}.mkv")[:o.n]
        ref = shrink(hr, 2) if s == 1 else hr
        for k in o.kinds:
            clip = read_gif(BENCH / f"{c}_x2_{k}.gif")
            clip = Clip(clip.frames[:o.n], clip.delays[:o.n])
            jobs = [("GIF brut", lambda: up(clip.frames, s)), ("sans IA", lambda: restore(clip, None, s))]
            for n in nets:
                jobs += [(n.path.stem, lambda n=n: restore(clip, n, lock=False, steady=False)),
                         (n.path.stem + " + verrou", lambda n=n: restore(clip, n))]
            for name, f in jobs:
                t = time.time()
                y = f()
                h, w = min(y.shape[1], ref.shape[1]), min(y.shape[2], ref.shape[2])
                r = M.report(y[:, :h, :w], ref[:, :h, :w], max(1, o.n // 3))
                rows.append(dict(clip=c, tramage=k, methode=name, **{a: float(r[a]) for a in ("psnr", "vu", "ssim", "scint", "teinte", "vifs")},
                                 s=float(time.time() - t)))
    show(rows, f"restore_x{s}{o.tag}")


ENCODERS = {
    "gifski Q100": lambda f, p, r: E.gif_gifski(f, p, r, 100),
    "gifski Q90": lambda f, p, r: E.gif_gifski(f, p, r, 90),
    "gifski Q80": lambda f, p, r: E.gif_gifski(f, p, r, 80),
    "ffmpeg sierra": lambda f, p, r: E.gif_ffmpeg(f, p, r),
    "ffmpeg bayer": lambda f, p, r: E.gif_ffmpeg(f, p, r, "bayer:bayer_scale=3"),
    "bleu une palette": lambda f, p, r: E.gif_blue(f, p, r, keep=4, local=1),
    "bleu keep 2": lambda f, p, r: E.gif_blue(f, p, r),
    "bleu keep 4": lambda f, p, r: E.gif_blue(f, p, r, keep=4),
    "bleu keep 6": lambda f, p, r: E.gif_blue(f, p, r, keep=6),
}


def bench_encode(o):
    rows = []
    with tempfile.TemporaryDirectory() as d:
        for c in o.clips:
            hr = decode(BENCH / f"{c}.mkv")[:o.n]
            for name, f in ENCODERS.items():
                p, t = f"{d}/x.gif", time.time()
                f(hr, p, 12.5)
                t = time.time() - t
                r = M.report(read_gif(p).frames, hr, max(1, o.n // 3))
                rows.append(dict(clip=c, encodeur=name, Mo=os.path.getsize(p) / 1e6, **{k: float(v) for k, v in r.items()}, s=t))
    show(rows, "encode" + o.tag)


def bench_chain(o):
    """GIF abîmé, restauration, puis réencodage : le vrai résultat pour l'utilisateur."""
    s, rows, net = o.scale, [], Net((o.models or [default_model(o.scale)])[0])
    with tempfile.TemporaryDirectory() as d:
        for c in o.clips:
            hr = decode(BENCH / f"{c}.mkv")[:o.n]
            ref = shrink(hr, 2) if s == 1 else hr
            clip = read_gif(BENCH / f"{c}_x2_diffusion.gif")
            clip = Clip(clip.frames[:o.n], clip.delays[:o.n])
            y, raw = restore(clip, net), up(clip.frames, s)
            jobs = [("agrandi seul, gifski Q100", raw, ENCODERS["gifski Q100"], "gif")]
            jobs += [(f"restauré, {k}", y, ENCODERS[k], "gif") for k in ("gifski Q100", "gifski Q90", "bleu keep 2", "bleu keep 4")]
            jobs += [("restauré, WebP", y, E.save_webp, "webp"), ("restauré, MP4", y, E.save_mp4, "mp4")]
            for name, f, enc, ext in jobs:
                p = f"{d}/x.{ext}"
                enc(f, p, 12.5)
                b = decode(p) if ext == "mp4" else read_gif(p).frames
                h, w = min(b.shape[1], ref.shape[1]), min(b.shape[2], ref.shape[2])
                r = M.report(b[:, :h, :w], ref[:, :h, :w], max(1, o.n // 3))
                rows.append(dict(clip=c, sortie=name, Mo=os.path.getsize(p) / 1e6, **{k: float(v) for k, v in r.items()}))
    show(rows, f"chaine_x{s}{o.tag}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["restore", "encode", "chaine"])
    a.add_argument("--scale", type=int, default=1)
    a.add_argument("--models", nargs="*")
    a.add_argument("--clips", nargs="*", default=CLIPS)
    a.add_argument("--kinds", nargs="*", default=KINDS)
    a.add_argument("--n", type=int, default=12, help="images par clip")
    a.add_argument("--tag", default="")
    o = a.parse_args()
    {"restore": bench_restore, "encode": bench_encode, "chaine": bench_chain}[o.what](o)
