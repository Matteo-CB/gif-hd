"""Planche de comparaison : agrandi seul, restauré, GIF final, original. python scripts/comparer.py sortie.png"""
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gifhd import encode as E                              # noqa: E402
from gifhd.ff import ROOT, decode                          # noqa: E402
from gifhd.gifio import Clip, read_gif                     # noqa: E402
from gifhd.restore import default_model, restore           # noqa: E402

CROPS = [("portrait", "diffusion", 330, 90), ("neon", "diffusion", 430, 250), ("anime", "bayer", 180, 60),
         ("jeu", "diffusion", 190, 180), ("texte", "diffusion", 60, 190)]
S, Z = 210, 2


def row(c):
    name, kind, x, y = c
    hr = decode(ROOT / f"data/bench/{name}.mkv")[:4]
    g = read_gif(ROOT / f"data/bench/{name}_x2_{kind}.gif")
    out = restore(Clip(g.frames[:4], g.delays[:4]), default_model(2))
    with tempfile.TemporaryDirectory() as d:
        E.gif_blue(out, f"{d}/a.gif", 12.5, keep=4)
        final = read_gif(f"{d}/a.gif").frames[2]
    up = cv2.resize(g.frames[2], None, fx=2, fy=2, interpolation=cv2.INTER_LANCZOS4)
    return np.concatenate([cv2.resize(i[y:y + S, x:x + S], None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST)
                           for i in (up, out[2], final, hr[2])], 1)


with ThreadPoolExecutor(4) as e:
    body = np.concatenate(list(e.map(row, CROPS)))
im = Image.new("RGB", (body.shape[1], body.shape[0] + 44), "white")
im.paste(Image.fromarray(body), (0, 44))
fonts = [p for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc") if Path(p).exists()]
font = ImageFont.truetype(fonts[0], 22) if fonts else ImageFont.load_default(22)
d = ImageDraw.Draw(im)
for i, t in enumerate(["GIF agrandi seul", "Restauré par le réseau", "GIF final, encodeur maison", "Original"]):
    d.text((i * S * Z + 12, 10), t, fill="black", font=font)
im.save(sys.argv[1] if len(sys.argv) > 1 else ROOT / "logs/comparaison.png")
