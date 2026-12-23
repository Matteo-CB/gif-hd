"""Ligne de commande : python -m gifhd entree.gif sortie.gif [--scale 2] [--max-mo 8]"""
import argparse
import time
from pathlib import Path
from . import encode
from .ff import has
from .gifio import detect_dither, read_gif
from .restore import Net, default_model, restore


def main():
    a = argparse.ArgumentParser(prog="gifhd", description="Restaure un GIF, puis écrit un GIF, WebP ou MP4.")
    a.add_argument("entree")
    a.add_argument("sortie", help=".gif, .webp ou .mp4")
    a.add_argument("--scale", type=int, default=2, choices=[1, 2])
    a.add_argument("--model", help="fichier .pth ou .onnx ; par défaut selon --scale")
    a.add_argument("--sans-ia", action="store_true", help="méthode de lissage sans réseau")
    a.add_argument("--sans-verrou", action="store_true", help="désactive le verrou de fidélité")
    a.add_argument("--encodeur", default="auto", choices=["auto", "gifski", "bleu", "ffmpeg"],
                   help="auto : gifski s'il est installé, sinon l'encodeur maison (bleu)")
    a.add_argument("--qualite", type=int, default=100, help="gifski et bleu")
    a.add_argument("--max-mo", type=float, help="poids maximal du GIF en Mo (gifski et bleu)")
    o = a.parse_args()
    if o.encodeur == "auto":
        o.encodeur = "gifski" if has("gifski") else "bleu"
    enc = encode.gif_gifski if o.encodeur == "gifski" else encode.gif_bleu_qualite
    t = time.time()
    clip = read_gif(o.entree)
    model = None if o.sans_ia else o.model or default_model(o.scale)
    if model is None and not o.sans_ia:
        a.error("aucun modèle trouvé dans weights/ : entraîner, ou utiliser --sans-ia")
    out = restore(clip, Net(model) if model else None, o.scale, not o.sans_verrou)
    t1, ext = time.time(), Path(o.sortie).suffix.lower()
    if ext == ".mp4":
        encode.save_mp4(out, o.sortie, clip.fps)
    elif ext == ".webp":
        encode.save_webp(out, o.sortie, clip.fps)
    elif ext != ".gif":
        a.error("sortie : .gif, .webp ou .mp4")
    elif o.encodeur == "ffmpeg":
        if o.max_mo:
            a.error("--max-mo : choisir gifski ou bleu")
        encode.gif_ffmpeg(out, o.sortie, clip.fps)
    elif o.max_mo:
        print("réglage retenu :", encode.fit(out, o.sortie, clip.fps, int(o.max_mo * 1e6), enc))
    else:
        enc(out, o.sortie, clip.fps, o.qualite)
    h, w = clip.frames.shape[1:3]
    print(f"{len(clip.frames)} images, {w}x{h} vers {out.shape[2]}x{out.shape[1]}, tramage : "
          f"{detect_dither(clip.frames[0])}, restauration {t1 - t:.1f} s, encodage {time.time() - t1:.1f} s, "
          f"{Path(o.sortie).stat().st_size / 1e6:.2f} Mo")


if __name__ == "__main__":
    main()
