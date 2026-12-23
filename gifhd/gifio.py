"""Lecture d'un GIF, palettes, et détection du type de tramage."""
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageSequence


@dataclass
class Clip:
    frames: np.ndarray  # [T, H, W, 3] uint8, images recomposées
    delays: list        # durée de chaque image en ms, telle qu'affichée
    path: str = ""

    @property
    def fps(self):
        return 1000 * len(self.delays) / max(1, sum(self.delays))


def shown_delay(ms):
    """Les navigateurs ramènent les délais de 0 ou 1 centième à 100 ms (mesuré sur Chromium 159)."""
    return 100 if ms <= 10 else ms


def read_gif(path):
    im = Image.open(path)
    frames, delays = [], []
    for f in ImageSequence.Iterator(im):
        delays.append(shown_delay(f.info.get("duration", 100)))
        frames.append(np.array(f.convert("RGB")))
    return Clip(np.stack(frames), delays, str(path))


def pack(rgb):
    """RGB uint8 vers un entier unique par couleur."""
    a = rgb.astype(np.uint32)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


def palette_of(frame):
    """Couleurs réellement affichées sur une image, [K, 3]."""
    u = np.unique(pack(frame).ravel())
    return np.stack([(u >> 16) & 255, (u >> 8) & 255, u & 255], -1).astype(np.uint8)


def gap_map(frame):
    """Incertitude par pixel : demi-distance à la couleur de palette voisine, dans [0, 1].

    Une couleur isolée dans la palette a pu remplacer beaucoup de couleurs d'origine :
    le réseau sait ainsi où il a le droit de s'éloigner du GIF.
    """
    key = pack(frame)
    u, inv = np.unique(key.ravel(), return_inverse=True)
    pal = np.stack([(u >> 16) & 255, (u >> 8) & 255, u & 255], -1).astype(np.float32)
    if len(pal) < 2 or len(pal) > 4096:
        return np.zeros(frame.shape[:2], np.float32)
    from scipy.spatial import cKDTree
    d = cKDTree(pal).query(pal, k=2)[0][:, 1]
    return (d[inv].reshape(frame.shape[:2]) / 2 / 64).clip(0, 1).astype(np.float32)


def detect_dither(frame):
    """Renvoie 'none', 'ordered' (motif régulier de Bayer) ou 'diffusion' (Floyd-Steinberg, Sierra...).

    Motif régulier : le détail fin moyenné sur une grille 8x8 ne s'annule pas (rapport F, proche de 1 sinon).
    Entre 'none' et 'diffusion', une photo très texturée reste ambiguë : dans le doute, 'diffusion'.
    """
    import cv2
    g = frame.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    h, w = g.shape
    if h < 24 or w < 24:
        return "diffusion"
    hp = np.clip(g - cv2.blur(g, (3, 3)), -24, 24)
    a = hp[:h // 8 * 8, :w // 8 * 8].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    m = a.mean(0).reshape(8, 8)
    # on retire moyennes de lignes et de colonnes : la grille 8x8 des codecs vidéo disparaît, pas le motif de Bayer
    m = m - m.mean(0) - m.mean(1)[:, None] + m.mean()
    if len(a) * m.var() / max(1e-6, a.var()) > 3:
        return "ordered"
    n = [np.any(frame != np.roll(frame, s, ax), -1) for s, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1))]
    isolated = np.logical_and.reduce(n)
    b = cv2.GaussianBlur(g, (0, 0), 3)
    slope = np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1))
    return "none" if isolated[slope <= np.quantile(slope, .25)].mean() < .1 else "diffusion"
