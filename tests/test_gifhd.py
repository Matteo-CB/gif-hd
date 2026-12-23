import sys
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gifhd.ff import has                                       # noqa: E402
from gifhd import encode as E, fidelity, metrics as M          # noqa: E402
from gifhd.degrade import Spec, degrade, random_spec            # noqa: E402
from gifhd.gifio import detect_dither, gap_map, pack, palette_of, read_gif, shown_delay  # noqa: E402
from gifhd.models import GifNet                                 # noqa: E402
from gifhd.restore import restore, smooth                       # noqa: E402


@pytest.fixture(scope="module")
def scene():
    """Dégradé fixe, texture légère, disque mobile : tout ce qui casse dans un GIF."""
    h, w = 192, 256
    y, x = np.mgrid[:h, :w].astype(np.float32)
    bg = np.stack([60 + 150 * x / w, 90 + 100 * y / h, 200 - 120 * (x + y) / (h + w)], -1)
    bg += np.random.default_rng(0).normal(0, 2, (h, w, 1)).astype(np.float32)
    out = []
    for i in range(6):
        f = bg.clip(0, 255).astype(np.uint8).copy()
        cv2.circle(f, (40 + 25 * i, 100), 24, (230, 60, 40), -1, cv2.LINE_AA)
        out.append(f)
    return np.stack(out)


def test_delays():
    assert shown_delay(0) == shown_delay(10) == 100 and shown_delay(20) == 20


def test_palette_and_gap():
    f = np.zeros((8, 8, 3), np.uint8)
    f[:4] = (10, 0, 0)
    assert len(palette_of(f)) == 2 and len(np.unique(pack(f))) == 2
    assert gap_map(f).max() == pytest.approx(5 / 64)


@pytest.mark.parametrize("dither,kind", [("none", "none"), ("bayer:bayer_scale=2", "ordered"),
                                         ("sierra2_4a", "diffusion"), ("floyd_steinberg", "diffusion")])
def test_detect_dither(scene, dither, kind):
    assert detect_dither(degrade(scene, 1, Spec(colors=32, dither=dither))[1][0]) == kind


def test_degrade_shapes(scene):
    for s in range(6):
        import random
        clean, gif = degrade(scene, 2, random_spec(random.Random(s), hard=True))
        assert clean.shape == gif.shape == (6, 96, 128, 3)


def test_lock_cell_returns_same_palette_index(scene):
    """Après verrou, chaque pixel redonne bien la couleur de palette du GIF."""
    _, gif = degrade(scene, 1, Spec(colors=32, dither="none"))
    wild = np.random.default_rng(1).integers(0, 256, gif[0].shape, dtype=np.uint8)
    y = fidelity.lock_cell(wild, gif[0]).astype(np.float32)
    pal = palette_of(gif[0]).astype(np.float32)
    d = ((y.reshape(-1, 1, 3) - pal[None]) ** 2).sum(-1)
    own = ((y - gif[0].astype(np.float32)) ** 2).sum(-1).ravel()
    # l'arrondi 8 bits déplace un point d'au plus racine(3)/2, donc l'écart entre deux distances d'au plus racine(3)
    assert (np.sqrt(own) - np.sqrt(d.min(1))).max() <= 3 ** .5 + 1e-3


def test_lock_dither_fixes_color_shift(scene):
    clean, gif = degrade(scene, 1, Spec())
    shifted = (clean[0].astype(int) + 12).clip(0, 255).astype(np.uint8)
    assert M.psnr(fidelity.lock_dither(shifted, gif[0]), clean[0]) > M.psnr(shifted, clean[0]) + 6


def test_lock_undoes_invented_color(scene):
    """Un carré rougi de 30 niveaux, comme le ferait un réseau qui invente, doit être presque entièrement corrigé."""
    clean, gif = degrade(scene, 1, Spec())
    bad = clean[0].astype(int)
    bad[60:120, 60:160, 0] += 30
    bad = bad.clip(0, 255).astype(np.uint8)
    assert M.psnr(fidelity.lock(bad, gif[0]), clean[0]) > M.psnr(bad, clean[0]) + 8
    assert M.psnr(fidelity.lock(clean[0], gif[0]), clean[0]) > 45          # et ne touche pas un résultat juste


def test_smooth_beats_raw_gif(scene):
    clean, gif = degrade(scene, 1, Spec(colors=32))
    assert M.psnr(smooth(gif[0]), clean[0]) > M.psnr(gif[0], clean[0])


def test_smooth_is_stable(scene):
    """Plus d'itérations ne doit jamais faire diverger le lissage."""
    clean, gif = degrade(scene, 1, Spec(colors=64, dither="bayer:bayer_scale=2"))
    a, b = (M.psnr(smooth(gif[0], 1, "ordered", steps=n), clean[0]) for n in (12, 80))
    assert min(a, b) > M.psnr(gif[0], clean[0]) + 3


@pytest.mark.parametrize("scale,prior", [(1, False), (2, False), (2, True)])
def test_fuse_is_exact(scale, prior):
    m = GifNet(scale, 16, 2, prior=prior).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, 0, .05)
    x = torch.rand(1, 13 if prior else 10, 24, 32)
    with torch.no_grad():
        a = m(x)
        b = m.fuse()(x)
    assert a.shape == (1, 3, 24 * scale, 32 * scale) and torch.allclose(a, b, atol=1e-4)


def test_blue_noise_is_uniform():
    b = E.blue_noise()
    assert len(np.unique(b)) == 4096
    f = np.abs(np.fft.fft2(b - b.mean()))
    assert f[1:6, 1:6].mean() < .35 * f[20:32, 20:32].mean()   # peu de basses fréquences


gifski = pytest.param(E.gif_gifski, marks=pytest.mark.skipif(not has("gifski"), reason="gifski absent"))


@pytest.mark.parametrize("enc", [E.gif_blue, gifski, E.gif_ffmpeg])
def test_gif_encoders(scene, tmp_path, enc):
    p = tmp_path / "a.gif"
    enc(scene, p, 12.5)
    c = read_gif(p)
    assert c.frames.shape == scene.shape and c.delays == [80] * 6
    assert M.seen_psnr(c.frames[3], scene[3]) > 33


def test_webp_is_lossless_on_flat_colors_only(tmp_path):
    flat = np.full((3, 128, 192, 3), 240, np.uint8)
    for i in range(3):                                         # un carré qui avance
        flat[i, 40:80, 30 + 9 * i:90 + 9 * i] = (200, 20, 60)
    y, x = np.mgrid[:128, :192]
    photo = np.stack([np.stack([x + i, y * 2, 200 - x], -1) for i in range(3)]) + np.random.default_rng(0).normal(0, 3, (3, 128, 192, 3))
    photo = photo.clip(0, 255).astype(np.uint8)
    assert E.save_webp(flat, tmp_path / "a.webp", 10) and (read_gif(tmp_path / "a.webp").frames == flat).all()
    assert not E.save_webp(photo, tmp_path / "b.webp", 10)


def test_palette_keeps_rare_vivid_colors():
    """Une petite fleur violette sur un grand fond varié doit garder sa teinte (0,1 % des pixels)."""
    rng = np.random.default_rng(0)
    f = np.stack([rng.integers(60, 160, (200, 300)), rng.integers(90, 200, (200, 300)), rng.integers(20, 80, (200, 300))], -1).astype(np.uint8)
    f[50:58, 50:58] = (150, 30, 200)
    d = np.linalg.norm(E.palette(f[None], 64).astype(int) - (150, 30, 200), axis=1)
    assert d.min() < 12


def test_hue_error_sees_color_shift_not_grain(scene):
    rng = np.random.default_rng(0)
    f = scene[0].astype(int)
    grain = (f + rng.choice([-9, 9], f.shape)).clip(0, 255).astype(np.uint8)
    shift = (f + (0, 0, 12)).clip(0, 255).astype(np.uint8)
    assert M.hue_error(shift, scene[0])[0] > 1.5 * M.hue_error(grain, scene[0])[0]


def test_hue_loss_matches_metric_space():
    from gifhd.losses import oklab
    x = np.random.default_rng(0).integers(0, 256, (16, 16, 3)).astype(np.uint8)
    a = oklab(torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255)[0].permute(1, 2, 0).numpy()
    assert np.abs(a - E.oklab(x)).max() < 5e-3


def test_blue_encoder_does_not_flicker(scene, tmp_path):
    p = tmp_path / "b.gif"
    E.gif_blue(scene, p, 12.5)
    f = read_gif(p).frames
    assert (f[0][150:] == f[5][150:]).all()                    # zone fixe : strictement identique


def test_blue_encoder_local_palettes(tmp_path):
    """Un changement complet de scène doit recevoir ses propres couleurs."""
    y, x = np.mgrid[:96, :128].astype(np.float32)
    a, z = np.zeros_like(x), np.zeros_like(x)
    f = np.stack([np.stack([x * 2, y * 2, z], -1), np.stack([z, a + 40, x + y], -1), np.stack([y * 2, z, x], -1)])
    f = f.clip(0, 255).astype(np.uint8)
    r = {}
    for local in (.5, 1):
        E.gif_blue(f, tmp_path / "l.gif", 12.5, local=local)
        g = read_gif(tmp_path / "l.gif").frames
        r[local] = np.mean([M.seen_psnr(g[i], f[i]) for i in range(3)])
    assert r[.5] > r[1] + 1


def test_odd_fps_keeps_total_time(scene, tmp_path):
    p = tmp_path / "c.gif"
    E.gif_blue(scene, p, 15)
    assert abs(sum(read_gif(p).delays) - 400) <= 10


@pytest.mark.parametrize("enc", [E.gif_bleu_qualite, gifski])
def test_fit_respects_size(scene, tmp_path, enc):
    p = tmp_path / "d.gif"
    enc(scene, p, 12.5)
    goal = p.stat().st_size // 2
    r = E.fit(scene, p, 12.5, goal, enc)
    assert p.stat().st_size == r["bytes"] <= goal


def test_restore_keeps_still_areas_still(scene, tmp_path):
    p = tmp_path / "e.gif"
    E.gif_ffmpeg(scene, p, 12.5, "bayer:bayer_scale=3")
    out = restore(read_gif(p), None, 2)
    assert out.shape == (6, 384, 512, 3)
    assert np.abs(out[0][320:].astype(int) - out[5][320:]).max() <= 1
