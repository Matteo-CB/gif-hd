"""Entraînement : python -m gifhd.train configs/couleurs_x1.yaml [--set cle=valeur ...]"""
import argparse
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
import yaml
from .ff import ROOT
from .gifio import gap_map
from .losses import total
from .models import GifNet, count, save


def cached_prior(path, gifs):
    """Images lissées sans IA, calculées une fois puis gardées à côté des paires."""
    f = Path(path).with_suffix(".prior.npy")
    if f.exists() and f.stat().st_mtime > Path(path).stat().st_mtime:
        return np.load(f)
    from concurrent.futures import ThreadPoolExecutor
    from .gifio import detect_dither
    from .restore import smooth
    with ThreadPoolExecutor(4) as e:
        r = np.stack(list(e.map(lambda g: smooth(g, 1, detect_dither(g)), gifs))).transpose(0, 3, 1, 2)
    np.save(f, r)
    return r


class Pairs:
    """Paires en mémoire, découpées au hasard à chaque lot."""

    def __init__(self, path, scale, frames, gap, prior, mix=None):
        z = np.load(path)
        self.target = torch.from_numpy(z["clean"] if scale == 1 else z["hr"])
        g = z["gif"]                                    # [N, 3, h, w, 3]
        g = g if frames == 3 else g[:, 1:2]
        n, t, h, w, _ = g.shape
        self.x = torch.from_numpy(g.transpose(0, 1, 4, 2, 3).reshape(n, t * 3, h, w).copy())
        self.gap = torch.from_numpy((np.stack([gap_map(f) for f in z["gif"][:, 1]]) * 255).astype(np.uint8)) if gap else None
        self.scale, self.t = scale, t
        kind = z["kind"] if "kind" in z.files else np.zeros(n, int)       # tirage équilibré entre types d'images
        self.groups = [np.flatnonzero(kind == k).tolist() for k in np.unique(kind)]
        self.mix = [mix[k] for k in np.unique(kind)] if mix else None
        self.prior = torch.from_numpy(cached_prior(path, z["gif"][:, 1])) if prior else None

    def batch(self, n, size, rng):
        X, Y = [], []
        _, _, h, w = self.x.shape
        s = self.scale
        for _ in range(n):
            i, y, x = rng.choice(rng.choices(self.groups, self.mix)[0]), rng.randrange(h - size + 1), rng.randrange(w - size + 1)
            a = self.x[i, :, y:y + size, x:x + size]
            b = self.target[i, y * s:(y + size) * s, x * s:(x + size) * s].permute(2, 0, 1)
            p = None
            if rng.random() < .5:                       # permutation des canaux : plus de couleurs vues
                p = torch.tensor(rng.sample(range(3), 3))
                a = a.view(self.t, 3, size, size)[:, p].reshape(-1, size, size)
                b = b[p]
            if self.gap is not None:
                a = torch.cat([a, self.gap[i:i + 1, y:y + size, x:x + size]])
            if self.prior is not None:
                q = self.prior[i, :, y:y + size, x:x + size]
                a = torch.cat([a, q if p is None else q[p]])
            for d in (1, 2):
                if rng.random() < .5:
                    a, b = a.flip(d), b.flip(d)
            if rng.random() < .5:
                a, b = a.transpose(1, 2), b.transpose(1, 2)
            X.append(a)
            Y.append(b)
        return torch.stack(X).float() / 255, torch.stack(Y).float() / 255


def main():
    a = argparse.ArgumentParser()
    a.add_argument("config")
    a.add_argument("--set", nargs="*", default=[])
    o = a.parse_args()
    c = yaml.safe_load(Path(o.config).read_text())
    for kv in o.set:
        k, v = kv.split("=", 1)
        c[k] = yaml.safe_load(v)
    if c.get("threads"):
        torch.set_num_threads(c["threads"])
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)
    rng = random.Random(0)
    data = Pairs(ROOT / c["data"], c["scale"], c["frames"], c["gap"], c.get("prior", False), c.get("mix"))
    net = GifNet(c["scale"], c["channels"], c["blocks"], c["frames"], c["gap"], c.get("prior", False)).to(dev)
    if c.get("init"):                                       # reprise d'un modèle existant
        net.load_state_dict(torch.load(ROOT / c["init"], map_location=dev, weights_only=True)["state"])
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], betas=(.9, .99), weight_decay=1e-4)
    out = ROOT / "weights" / f"{c['name']}.pth"
    print(f"{c['name']} : {count(net)} paramètres, {len(data.x)} séquences, {dev}", flush=True)
    t0, stop = time.time(), c.get("minutes", 1e9) * 60
    for it in range(c["iters"]):
        part = max(it / c["iters"], (time.time() - t0) / stop)
        if part >= 1:
            break
        for g in opt.param_groups:
            g["lr"] = c["lr"] * min(1, (it + 1) / 100) * (.02 + .98 * (.5 + .5 * math.cos(math.pi * part)))
        x, y = data.batch(c["batch"], c["patch"], rng)
        loss = total(net(x.to(dev)), y.to(dev), c["scale"], c["loss"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), .5)
        opt.step()
        d = min(.999, (1 + it) / (10 + it))
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].lerp_(v, 1 - d)
        if it % 200 == 0:
            print(f"{it:6d} {time.time() - t0:6.0f}s perte {loss.item():.4f}", flush=True)
            if it and it % 2000 == 0:
                torch.save({"cfg": net.cfg, "state": ema}, out)
    net.load_state_dict(ema)
    save(net.cpu(), out)
    print("fini", it, out)


if __name__ == "__main__":
    main()
