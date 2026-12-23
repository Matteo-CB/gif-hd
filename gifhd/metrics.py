"""Mesures. Le PSNR brut punit le tramage : le PSNR perçu le filtre d'abord, comme l'oeil."""
import cv2
import numpy as np
from skimage.metrics import structural_similarity


def psnr(a, b):
    return float(10 * np.log10(65025 / max(1e-9, ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())))


def ssim(a, b):
    return float(structural_similarity(a, b, channel_axis=-1))


def _eye(x, sigma):
    y = cv2.GaussianBlur((x.astype(np.float32) / 255) ** 2.2, (0, 0), sigma)
    return 255 * np.clip(y, 0, 1) ** (1 / 2.2)


def seen_psnr(a, b, sigma=1.0):
    """PSNR après un flou léger en lumière linéaire : deux points tramés vus de loin font une couleur."""
    return psnr(_eye(a, sigma), _eye(b, sigma))


def _chroma(x):
    from .encode import oklab
    return cv2.GaussianBlur(oklab(x).astype(np.float32), (0, 0), 2)[..., 1:]


def hue_error(a, b):
    """Erreur de teinte en Oklab, x 1000, après flou : (toute l'image, 2 % de pixels les plus vifs de l'original)."""
    u, v = _chroma(a), _chroma(b)
    e, c = np.linalg.norm(u - v, axis=-1), np.linalg.norm(v, axis=-1)
    return 1000 * float(e.mean()), 1000 * float(e[c >= np.quantile(c, .98)].mean())


def flicker(seq, ref):
    """Mouvement parasite dans la moitié la plus calme de l'original (0 = parfait)."""
    s, r = [x[..., 1].astype(np.float32) for x in (seq, ref)]
    dr = np.abs(np.diff(r, axis=0))
    calm = dr.mean(0) <= np.median(dr.mean(0))
    return float(np.abs(np.diff(s, axis=0) - np.diff(r, axis=0))[:, calm].mean())


def colors(frame):
    from .gifio import palette_of
    return len(palette_of(frame))


def report(seq, ref, every=8):
    n = min(len(seq), len(ref))
    i = range(0, n, every)
    hue = np.mean([hue_error(seq[k], ref[k]) for k in i], 0)
    return dict(psnr=np.mean([psnr(seq[k], ref[k]) for k in i]), vu=np.mean([seen_psnr(seq[k], ref[k]) for k in i]),
                ssim=np.mean([ssim(seq[k], ref[k]) for k in i]), scint=flicker(seq[:n], ref[:n]),
                teinte=float(hue[0]), vifs=float(hue[1]),
                couleurs=np.mean([colors(seq[k]) for k in i]))
