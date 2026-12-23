"""Dit ce qui est installé et ce qui manque."""
import importlib
import platform
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gifhd.ff import ROOT, tool      # noqa: E402

bad = 0
for n, opt in [("ffmpeg", 0), ("ffprobe", 0), ("gifsicle", 0), ("gifski", 1), ("node", 1), ("ssimulacra2_rs", 1)]:
    try:
        flag = "-version" if n.startswith("ff") else "--version"
        v = subprocess.run([tool(n), flag], capture_output=True, text=True).stdout.split("\n")[0][:60]
        print(f"ok      {n:16s} {v}")
    except FileNotFoundError:
        bad += not opt
        print(("absent  " if opt else "MANQUE  ") + n)
for n in ("numpy", "PIL", "cv2", "scipy", "skimage", "torch", "onnx", "onnxruntime", "spandrel", "lpips", "imagequant"):
    try:
        print(f"ok      {n:16s} {getattr(importlib.import_module(n), '__version__', '')}")
    except ImportError as e:
        bad += 1
        print("MANQUE  ", n, e)
import torch      # noqa: E402
print("calcul :", "CUDA" if torch.cuda.is_available() else "MPS" if torch.backends.mps.is_available() else "processeur seul", "|", platform.platform())
for p, how in [("data/raw/videos", "scripts/get_data.sh"), ("data/bench/classe.mkv", "scripts/prepare_data.py bench"),
               ("data/train/x2.npz", "scripts/prepare_data.py train --hard"), ("weights/restaure_x2.onnx", "python -m gifhd.export"),
               ("web/node_modules", "cd web && npm ci")]:
    print(("ok      " if (ROOT / p).exists() else "absent  ") + p + ("" if (ROOT / p).exists() else f"   ({how})"))
sys.exit(bool(bad))
