"""Fonctions d'apprentissage. La fidélité passe avant la netteté : aucune perte générative."""
import torch
import torch.nn.functional as F


def charbonnier(a, b, eps=1e-3):
    return torch.sqrt((a - b) ** 2 + eps ** 2).mean()


def small_scale(out, target, scale):
    """Cohérence à la taille du GIF : les couleurs moyennes doivent être justes."""
    k = max(2, scale)
    return (F.avg_pool2d(out, k) - F.avg_pool2d(target, k)).abs().mean()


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
    if w.get("freq", 0):
        loss = loss + w["freq"] * frequency(out, target)
    return loss
