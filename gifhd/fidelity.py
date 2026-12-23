"""Verrou de fidélité : ramène le résultat dans ce que le GIF d'origine autorise."""
import cv2
import numpy as np
from .gifio import palette_of


def _down(x, s):
    return x if s == 1 else cv2.resize(x, (x.shape[1] // s, x.shape[0] // s), interpolation=cv2.INTER_AREA)


def _up(x, s):
    return x if s == 1 else cv2.resize(x, (x.shape[1] * s, x.shape[0] * s), interpolation=cv2.INTER_CUBIC)


def lock_dither(out, gif, scale=1, sigma=2.0, margin=3.0):
    """GIF tramé : le tramage conserve la moyenne locale. On corrige l'écart de moyenne au-delà de `margin`."""
    x = out.astype(np.float32)
    d = cv2.GaussianBlur(gif.astype(np.float32) - _down(x, scale), (0, 0), sigma)
    d = np.sign(d) * np.maximum(np.abs(d) - margin, 0)
    return (x + _up(d, scale)).clip(0, 255).round().astype(np.uint8)


def lock_cell(out, gif, scale=1, chunk=65536):
    """GIF sans tramage : chaque couleur restaurée doit redonner la même couleur de palette.

    On recule vers la couleur du GIF jusqu'à la frontière exacte de sa cellule (formule fermée).
    """
    pal = palette_of(gif).astype(np.float32)
    y = _down(out.astype(np.float32), scale).reshape(-1, 3)
    p = gif.reshape(-1, 3).astype(np.float32)
    t = np.ones(len(y), np.float32)
    if len(pal) > 1:
        from scipy.spatial import cKDTree
        # un point plus proche que la moitié de l'écart à la couleur voisine est forcément dans sa cellule
        tree = cKDTree(pal)
        own = tree.query(p, workers=-1)[1]
        near = tree.query(pal, k=2)[0][:, 1]
        todo = np.flatnonzero(((y - p) ** 2).sum(1) > (near[own] / 2) ** 2)
        for i in range(0, len(todo), chunk):
            j = todo[i:i + chunk]
            v, q = y[j] - p[j], pal[None] - p[j, None]
            num, den = (q ** 2).sum(-1) / 2, (q * v[:, None]).sum(-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where((den > 1e-6) & (num > 1e-6), num / den, np.inf)
            t[j] = np.minimum(1, r.min(1))
    fix = ((p + t[:, None] * (y - p)) - y).reshape(gif.shape)
    return (out.astype(np.float32) + _up(fix, scale)).clip(0, 255).round().astype(np.uint8)


def lock(out, gif, scale=1):
    """Verrou par défaut. Valable pour tous les GIF : mesuré neutre sur le banc, et rattrape une couleur inventée.

    `lock_cell` est plus strict mais suppose un GIF sans aucun tramage, ce que l'on ne sait pas détecter à coup sûr.
    """
    return lock_dither(out, gif, scale)
