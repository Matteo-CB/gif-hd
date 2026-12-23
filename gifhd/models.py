"""Réseaux de restauration, pensés pour les puces IA des téléphones (convolutions 3x3 uniquement)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RepConv(nn.Module):
    """Conv 3x3 entraînée avec des branches en plus, fusionnées en une seule à l'export (idée ECBSR, RepVGG)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.c3 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c1 = nn.Conv2d(cin, cout, 1, bias=False)
        self.h = nn.Conv2d(cin, cout, (1, 3), padding=(0, 1), bias=False)
        self.v = nn.Conv2d(cin, cout, (3, 1), padding=(1, 0), bias=False)
        for m in (self.c1, self.h, self.v):
            nn.init.zeros_(m.weight)
        self.res = cin == cout

    def forward(self, x):
        y = self.c3(x) + self.c1(x) + self.h(x) + self.v(x)
        return y + x if self.res else y

    @torch.no_grad()
    def fuse(self):
        k = self.c3.weight.clone()
        k += F.pad(self.c1.weight, (1, 1, 1, 1)) + F.pad(self.h.weight, (0, 0, 1, 1)) + F.pad(self.v.weight, (1, 1, 0, 0))
        if self.res:
            i = torch.arange(k.shape[0])
            k[i, i, 1, 1] += 1
        c = nn.Conv2d(k.shape[1], k.shape[0], 3, padding=1)
        c.weight.copy_(k)
        c.bias.copy_(self.c3.bias)
        return c


class GifNet(nn.Module):
    """Entrée : `frames` images voisines (la centrale est restaurée), puis en option la carte d'incertitude
    et l'image lissée sans IA (`prior`), que le réseau n'a plus qu'à corriger."""

    def __init__(self, scale=1, channels=48, blocks=8, frames=3, gap=True, prior=False):
        super().__init__()
        self.cfg = dict(scale=scale, channels=channels, blocks=blocks, frames=frames, gap=gap, prior=prior)
        self.scale, self.frames, self.gap, self.prior = scale, frames, gap, prior
        cin = 3 * frames + int(gap) + 3 * int(prior)
        layers = [RepConv(cin, channels), nn.PReLU(channels)]
        for _ in range(blocks):
            layers += [RepConv(channels, channels), nn.PReLU(channels)]
        self.body = nn.Sequential(*layers)
        self.tail = nn.Conv2d(channels, 3 * scale * scale, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x):
        c = 3 * self.frames + int(self.gap) if self.prior else 3 * (self.frames // 2)
        base = x[:, c:c + 3]        # le réseau corrige l'image lissée si elle est fournie, sinon le GIF
        y = self.tail(self.body(x))
        if self.scale > 1:
            y = F.pixel_shuffle(y, self.scale)
            base = F.interpolate(base, scale_factor=self.scale, mode="bilinear", align_corners=False)
        return base + y

    def fuse(self):
        self.body = nn.Sequential(*[m.fuse() if isinstance(m, RepConv) else m for m in self.body])
        return self


def count(m):
    return sum(p.numel() for p in m.parameters())


def save(model, path):
    torch.save({"cfg": model.cfg, "state": model.state_dict()}, path)


def load(path, fuse=True):
    d = torch.load(path, map_location="cpu", weights_only=True)
    m = GifNet(**d["cfg"])
    m.load_state_dict(d["state"])
    return (m.fuse() if fuse else m).eval()
