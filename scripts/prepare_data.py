"""Construit le banc de mesure (data/bench) et les paires d'entraînement (data/train)."""
import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gifhd.degrade import degrade, random_spec, to_gif, shrink, Spec      # noqa: E402
from gifhd.ff import run, tool, decode, raw_in, ROOT                        # noqa: E402

RAW, BENCH, TRAIN = ROOT / "data/raw", ROOT / "data/bench", ROOT / "data/train"
# nom, fichier, départ (s), une image sur N, largeur, hauteur : jamais utilisés à l'entraînement
CLIPS = [("classe", "classroom", 5, 2, 1920, 1080), ("anime", "bigbuckbunny", 1, 2, 1280, 720),
         ("fruits", "fruit-and-vegetable-detection", 10, 4, 960, 536),
         ("visage", "head-pose-face-detection-female", 10, 1, 768, 432),
         ("film", "tearsofsteel", 297, 2, 1152, 480), ("portrait", "tearsofsteel", 315, 2, 1152, 480),
         ("neon", "tearsofsteel", 351, 2, 1152, 480), ("conte", "sintel", 324, 2, 1280, 544)]
SCENES = ["dessin", "toon", "jeu", "ecran", "texte"]       # fabriquées par scripts/scenes.mjs
TRAIN_VIDEOS = ["car-detection", "people-detection", "store-aisle-detection", "bottle-detection"]
# films : largeur, passages interdits à l'entraînement (secondes), car les mêmes plans servent au banc
FILMS = {"tearsofsteel": (1152, 480, [(258, 325), (345, 402), (534, 546), (585, 705)]), "sintel": (1024, 436, [(285, 352), (745, 888)])}
KINDS = ["photo", "video", "film", "dessin", "jeu", "ecran"]


def frames_of(scene, mode):
    files = {j["name"]: j["files"] for j in json.loads((RAW / f"scenes/{mode}/scenes.json").read_text())}[scene]
    return np.stack([cv2.imread(str(RAW / f"scenes/{mode}/{f}"))[..., ::-1] for f in files])


def film_triples(name):
    """Trois images espacées de deux, toutes les trois secondes, sans noirs, sans coupes, sans les passages du banc."""
    w, h, ban = FILMS[name]
    b = run([tool("ffmpeg"), "-v", "error", "-i", RAW / f"videos/{name}.mp4", "-vf",
             f"select='lt(mod(n,72),5)*not(mod(mod(n,72),2))',scale={w}:{h}:flags=lanczos", "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    x = np.frombuffer(b, np.uint8)
    x = x[:len(x) // (9 * w * h) * 9 * w * h].reshape(-1, 3, h, w, 3)
    for i, t in enumerate(x):
        s, g = i * 3, t[:, ::8, ::8].astype(np.float32)
        if not any(a <= s <= b for a, b in ban) and g.mean() > 14 and np.abs(g[0] - g[2]).mean() < 25:
            yield i, t


def bench(only=()):
    BENCH.mkdir(parents=True, exist_ok=True)

    def one(c):
        name, src, start, step, w, h = c
        out = BENCH / f"{name}.mkv"
        run([tool("ffmpeg"), "-v", "error", "-y", "-ss", start, "-i", RAW / f"videos/{src}.mp4", "-vf",
             f"select='not(mod(n,{step}))',scale={w}:{h}:flags=lanczos,format=gbrp", "-fps_mode", "passthrough",
             "-frames:v", 24, "-c:v", "ffv1", out])
        gifs(name, decode(out))

    def scene(name):
        out, hr = BENCH / f"{name}.mkv", frames_of(name, "banc")
        run([tool("ffmpeg"), "-v", "error", "-y", *raw_in(hr, 12.5), "-vf", "format=gbrp", "-c:v", "ffv1", out], hr.tobytes())
        gifs(name, hr)

    def gifs(name, hr):
        for s in (2, 4):
            for tag, d in (("diffusion", "sierra2_4a"), ("bayer", "bayer:bayer_scale=3"), ("aucun", "none")):
                to_gif(shrink(hr, s), BENCH / f"{name}_x{s}_{tag}.gif", Spec(dither=d))
    with ThreadPoolExecutor(4) as e:
        list(e.map(one, [c for c in CLIPS if not only or c[0] in only]))
        list(e.map(scene, [c for c in SCENES if not only or c in only]))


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
    for f in FILMS:
        jobs += [("film", t, 2000000 + 10 * i + v + 5 * (f == "sintel")) for i, t in film_triples(f) for v in range(variants)]
    man = json.loads((RAW / "scenes/train/scenes.json").read_text())
    for i, j in enumerate(man):
        jobs += [(j["kind"], j["files"], 3000000 + 10 * i + v) for v in range(variants)]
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
            if isinstance(src, list):
                src = np.stack([cv2.imread(str(RAW / "scenes/train" / f))[..., ::-1] for f in src])
            h, w = src.shape[1:3]
            # sur trois cadrages, garder le plus détaillé : évite les aplats sans intérêt
            tries = [(rng.randint(0, w - W) // 2 * 2, rng.randint(0, h - H) // 2 * 2) for _ in range(3 if kind != "video" else 1)]
            x, y = max(tries, key=lambda q: src[1, q[1]:q[1] + H:4, q[0]:q[0] + W:4].std())
            seq = src[:, y:y + H, x:x + W]
        clean, gif = degrade(np.ascontiguousarray(seq), 2, random_spec(rng, hard))
        if seq[1].std() < 3 and kind != "photo":
            return None                      # image vide : rien à apprendre
        return seq[1], clean[1], gif, KINDS.index(kind)

    with ThreadPoolExecutor(4) as e:
        r = [x for x in e.map(one, jobs) if x]
    if len(r) < .95 * len(jobs):
        print(f"ATTENTION : {len(jobs) - len(r)} séquences vides sur {len(jobs)}")
    np.savez(TRAIN / "x2.npz", **{k: np.stack([x[i] for x in r]) for i, k in enumerate(("hr", "clean", "gif", "kind"))})
    print({k: sum(x[3] == i for x in r) for i, k in enumerate(KINDS)})
    print(len(r), "séquences")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=["bench", "train", "all"])
    a.add_argument("--variants", type=int, default=2)
    a.add_argument("--only", nargs="*", default=[], help="banc : ces clips seulement")
    a.add_argument("--hard", action="store_true", help="ajoute gifsicle --lossy et les doubles encodages")
    o = a.parse_args()
    cv2.setNumThreads(1)
    if o.part != "train":
        bench(o.only)
    if o.part != "bench":
        train(o.variants, o.hard)
