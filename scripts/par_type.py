"""Résume un banc par type d'image : python scripts/par_type.py "logs/bench_restore_x1_*.json" """
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gifhd.bench import TYPES      # noqa: E402

rows = [r for f in sorted(glob.glob(sys.argv[1])) for r in json.load(open(f))]
name = next(k for k in ("methode", "sortie", "encodeur") if k in rows[0])
keys = [k for k in ("Mo", "psnr", "vu", "teinte", "vifs", "scint") if k in rows[0]]
print("| type | " + name + " | " + " | ".join(keys) + " |\n|" + "---|" * (len(keys) + 2))
groups = defaultdict(list)
for r in rows:
    if len(sys.argv) > 2 and not any(a in r[name] for a in sys.argv[2:]):
        continue
    t = next(t for t, c in TYPES.items() if r["clip"] in c)
    groups[t, r[name]].append(r)
    groups["TOUS", r[name]].append(r)
for t in [*TYPES, "TOUS"]:
    for (a, m), v in groups.items():
        if a == t:
            print(f"| {t} | {m} | " + " | ".join(f"{np.mean([r[k] for r in v]):.2f}" for k in keys) + " |")
