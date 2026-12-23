"""Petites enveloppes autour de ffmpeg et des outils en ligne de commande."""
import shutil
import subprocess
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def tool(name):
    for p in (ROOT / "tools" / name, ROOT / "tools" / "cargo" / "bin" / name):
        if p.exists():
            return str(p)
    p = shutil.which(name)
    if not p:
        raise FileNotFoundError(f"{name} introuvable : lancer scripts/setup.sh")
    return p


def has(name):
    try:
        return bool(tool(name))
    except FileNotFoundError:
        return False


def run(cmd, data=None):
    r = subprocess.run([str(c) for c in cmd], input=data, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} : {r.stderr.decode(errors='replace')[-600:]}")
    return r.stdout


def raw_in(frames, fps):
    t, h, w, _ = frames.shape
    return ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", f"{fps:.4f}", "-i", "-"]


def decode(path, size=None):
    """Décode n'importe quelle vidéo ou animation en [T, H, W, 3] uint8, sans changer la cadence."""
    out = run([tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=width,height", "-of", "csv=p=0", path]).decode().strip().split("\n")[0]
    w, h = [int(x) for x in out.strip(",").split(",")[:2]]
    vf = []
    if size:
        w, h = size
        vf = ["-vf", f"scale={w}:{h}:flags=lanczos"]
    b = run([tool("ffmpeg"), "-v", "error", "-i", path, *vf, "-fps_mode", "passthrough",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    return np.frombuffer(b, np.uint8).reshape(-1, h, w, 3)
