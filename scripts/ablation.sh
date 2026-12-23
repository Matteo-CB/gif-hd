#!/usr/bin/env bash
# Quatre petits entraînements en parallèle, un coeur chacun : que valent 3 images, la carte d'incertitude, le lissage sans IA en entrée ?
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-5}
run() { n=$1; shift; .venv/bin/python -m gifhd.train configs/couleurs_x1.yaml --set name=abl_$n threads=1 minutes=$M iters=100000 channels=24 blocks=6 "$@" > logs/abl_$n.log 2>&1 & }
run base
run une_image frames=1
run sans_carte gap=false
run hybride prior=true
wait
for c in classe anime fruits visage; do
  OMP_NUM_THREADS=1 .venv/bin/python -m gifhd.bench restore --scale 1 --n 4 --clips $c --tag _ablation_$c --models weights/abl_{base,une_image,sans_carte,hybride}.pth > logs/ablation_$c.md &
done
wait
.venv/bin/python scripts/resume.py 'logs/bench_restore_x1_ablation_*.json'
