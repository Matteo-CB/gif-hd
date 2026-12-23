"""Fonctions d'apprentissage. La fidélité passe avant la netteté : aucune perte générative."""
import torch
import torch.nn.functional as F


def charbonnier(a, b, eps=1e-3):
    return torch.sqrt((a - b) ** 2 + eps ** 2).mean()


def small_scale(out, target, scale):
    """Cohérence à la taille du GIF : les couleurs moyennes doivent être justes."""
    k = max(2, scale)
    return (F.avg_pool2d(out, k) - F.avg_pool2d(target, k)).abs().mean()


def oklab(x):
    """[N,3,H,W] sRGB 0..1 vers Oklab."""
    x = x.clamp(1e-4, 1)
    r, g, b = torch.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4).unbind(1)
    l = (.4122214708 * r + .5363325363 * g + .0514459929 * b) ** (1 / 3)
    m = (.2119034982 * r + .6806995451 * g + .1073969566 * b) ** (1 / 3)
    s = (.0883024619 * r + .2817188376 * g + .6299787005 * b) ** (1 / 3)
    return torch.stack([.2104542553 * l + .7936177850 * m - .0040720468 * s,
                        1.9779984951 * l - 2.4285922050 * m + .4505937099 * s,
                        .0259040371 * l + .7827717662 * m - .8086757660 * s], 1)


def hue(out, target, vivid=8.0, k=4):
    """Teinte moyenne par petite zone. Les couleurs vives, rares, comptent davantage : sinon le réseau les ignore."""
    a, b = [oklab(F.avg_pool2d(t, k))[:, 1:] for t in (out, target)]
    d = torch.sqrt(((a - b) ** 2).sum(1) + 1e-8)
    return (d * (1 + vivid * b.norm(dim=1))).mean()


def frequency(out, target):
    """Évite le flou : compare aussi les spectres (idée Focal Frequency Loss, version simple)."""
    return (torch.fft.rfft2(out, norm="ortho") - torch.fft.rfft2(target, norm="ortho")).abs().mean()


def temporal(out_a, out_b, tgt_a, tgt_b):
    """Une zone immobile dans l'original doit rester immobile."""
    return ((out_a - out_b) - (tgt_a - tgt_b)).abs().mean()


def total(out, target, scale, w):
    loss = charbonnier(out, target)
    if w.get("small", 0):
        loss = loss + w["small"] * small_scale(out, target, scale)
    if w.get("hue", 0):
        loss = loss + w["hue"] * hue(out, target)
    if w.get("freq", 0):
        loss = loss + w["freq"] * frequency(out, target)
    return loss
