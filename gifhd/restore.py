"""Restauration d'un GIF : réseau ou méthode sans IA, puis verrou de fidélité."""
import os
from pathlib import Path
import cv2
import numpy as np
from . import fidelity
from .ff import ROOT
from .gifio import detect_dither, gap_map


def stack(frames, i, n, gap, prior=False, kind=None):
    """Entrée du réseau pour l'image i : n images voisines, carte d'incertitude, et image lissée sans IA."""
    t = len(frames)
    x = [frames[min(max(i + k, 0), t - 1)] for k in range(-(n // 2), n // 2 + 1)]
    x = np.concatenate(x, -1).astype(np.float32).transpose(2, 0, 1) / 255
    if gap:
        x = np.concatenate([x, gap_map(frames[i])[None]])
    if prior:
        y = smooth(frames[i], 1, kind or detect_dither(frames[i]))
        x = np.concatenate([x, y.astype(np.float32).transpose(2, 0, 1) / 255])
    return x[None]


class Net:
    """Charge un .pth (PyTorch) ou un .onnx (ONNX Runtime, comme sur le téléphone)."""

    def __init__(self, path):
        self.path = Path(path)
        if self.path.suffix == ".onnx":
            import onnxruntime as ort
            o = ort.SessionOptions()
            o.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS", 0))
            self.s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
            m = self.s.get_modelmeta().custom_metadata_map
            self.scale, self.frames = int(m["scale"]), int(m["frames"])
            self.gap, self.prior = m["gap"] == "1", m.get("prior") == "1"
        else:
            from .models import load
            self.m = load(path)
            self.scale, self.frames, self.gap, self.prior = self.m.scale, self.m.frames, self.m.gap, self.m.prior

    def __call__(self, x):
        if self.path.suffix == ".onnx":
            return self.s.run(None, {"x": x})[0]
        import torch
        with torch.inference_mode():
            return self.m(torch.from_numpy(x)).numpy()

    def frame(self, frames, i, kind=None):
        y = self(stack(frames, i, self.frames, self.gap, self.prior, kind))[0].transpose(1, 2, 0)
        return (y * 255).clip(0, 255).round().astype(np.uint8)


def _tv_prox(x, w, p, steps=4):
    """Image la plus proche de x avec une variation totale pénalisée (dual de Chambolle, stable par construction)."""
    px, py = p
    for _ in range(steps):
        u = x + w * (px - np.roll(px, 1, 1) + py - np.roll(py, 1, 0))
        gx, gy = np.roll(u, -1, 1) - u, np.roll(u, -1, 0) - u
        gx[:, -1] = 0
        gy[-1] = 0
        px += gx / (8 * w)
        py += gy / (8 * w)
        n = np.maximum(1, np.sqrt((px ** 2 + py ** 2).sum(-1, keepdims=True)))
        px /= n
        py /= n
    return x + w * (px - np.roll(px, 1, 1) + py - np.roll(py, 1, 0))


def smooth(gif, scale=1, dither="diffusion", steps=12, weight=None):
    """Sans IA : l'image la plus lisse compatible avec le GIF (principe de jpeg2png, porté au GIF).

    Un GIF tramé n'est fiable qu'en moyenne locale : le rappel vers le GIF passe donc par un flou.
    """
    y = gif.astype(np.float32) / 255
    if weight is None:
        # réglé sur des photos d'entraînement, jamais sur le banc
        weight = {"diffusion": .0015, "ordered": .003, "none": .003}[dither]
    blur = (lambda a: cv2.GaussianBlur(a, (0, 0), .6)) if dither != "none" else (lambda a: a)
    x, p = y.copy(), (np.zeros_like(y), np.zeros_like(y))
    for _ in range(steps):
        x = _tv_prox(x + blur(blur(y - x)), weight, p)
    out = (x * 255).clip(0, 255).round().astype(np.uint8)
    if scale > 1:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
    return out


def still_mask(frames, i):
    """Pixels du GIF identiques à l'image précédente : le résultat doit y rester identique aussi."""
    return np.all(frames[i] == frames[i - 1], -1) if i else np.zeros(frames.shape[1:3], bool)


def restore(clip, model=None, scale=1, lock=True, steady=True):
    """Renvoie [T, H*scale, W*scale, 3]. `model=None` utilise la méthode sans IA."""
    fr, kind = clip.frames, detect_dither(clip.frames[0])
    net = None if model is None else model if isinstance(model, Net) else Net(model)
    s = net.scale if net else scale
    out = []
    for i in range(len(fr)):
        y = net.frame(fr, i, kind) if net else smooth(fr[i], s, kind)
        if lock:
            y = fidelity.lock(y, fr[i], s)
        if steady and i:
            # érosion : on ne fige que les zones immobiles assez grandes, jamais un pixel isolé
            m = cv2.erode(still_mask(fr, i).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
            if s > 1:
                m = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            m = cv2.GaussianBlur(m, (0, 0), 1)[..., None]
            y = (m * out[-1] + (1 - m) * y).round().astype(np.uint8)
        out.append(y)
    return np.stack(out)


def default_model(scale):
    name = {1: "couleurs_x1", 2: "restaure_x2"}.get(scale)
    for ext in (".onnx", ".pth"):
        p = ROOT / "weights" / f"{name}{ext}"
        if name and p.exists():
            return p
    return None
