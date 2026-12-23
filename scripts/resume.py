"""Moyenne par méthode de plusieurs fichiers de banc : python scripts/resume.py 'logs/bench_*.json'"""
import glob
import json
import sys
from collections import defaultdict
import numpy as np

rows = [r for a in sys.argv[1:] for f in sorted(glob.glob(a)) for r in json.load(open(f))]
name = next(k for k in ("methode", "encodeur", "sortie") if k in rows[0])
by = defaultdict(list)
for r in rows:
    by[r[name]].append(r)
cols = [k for k, v in rows[0].items() if isinstance(v, float)]
print("| " + name + " | n | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 2))
for k, v in by.items():
    print(f"| {k} | {len(v)} | " + " | ".join(f"{np.mean([x[c] for x in v]):.3f}" for c in cols) + " |")
