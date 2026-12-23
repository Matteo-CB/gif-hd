// node web/parity.mjs : le JavaScript et le Python donnent-ils les mêmes nombres ?
import { build } from 'esbuild';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
const here = fileURLToPath(new URL('.', import.meta.url)), root = join(here, '..'), d = mkdtempSync(join(tmpdir(), 'gifhd-'));
await build({ entryPoints: [join(here, 'src/core.js')], bundle: true, format: 'esm', platform: 'node', outfile: join(d, 'core.mjs'), logLevel: 'error' });
const J = await import(pathToFileURL(join(d, 'core.mjs')));
execFileSync(join(root, '.venv/bin/python'), ['-c', `
import sys; sys.path.insert(0, sys.argv[1])
import numpy as np, cv2, json
from gifhd.gifio import read_gif, detect_dither, gap_map
from gifhd.restore import smooth, stack
from gifhd.fidelity import lock_dither
from gifhd import encode
n, h, w = 3, 96, 160
y, x = np.mgrid[:h, :w].astype(np.float32)
fr = np.stack([np.stack([x + 40, y * 2, 200 - x], -1).clip(0, 255) for _ in range(n)]).astype(np.uint8)
for i, f in enumerate(fr): cv2.circle(f, (30 + 20 * i, 50), 15, (240, 60, 30), -1)
o = {}
for k, dt in (('ordered', 'bayer:bayer_scale=2'), ('diffusion', 'sierra2_4a')):
    encode.gif_ffmpeg(fr, f'{sys.argv[2]}/{k}.gif', 12.5, dt, 64)
    c = read_gif(f'{sys.argv[2]}/{k}.gif'); g = c.frames
    big = cv2.resize(g[1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST).astype(int) + 9
    big = big.clip(0, 255).astype(np.uint8)
    np.concatenate([a.ravel().astype(np.float32) for a in (g, gap_map(g[1]), smooth(g[1], 1, k), stack(g, 1, 3, True, True, k), lock_dither(big, g[1], 2))]).tofile(f'{sys.argv[2]}/{k}.bin')
    o[k] = [detect_dither(g[1]) == 'ordered', w, h, n]
json.dump(o, open(f'{sys.argv[2]}/o.json', 'w'))
`, root, d], { stdio: ['ignore', 'inherit', 'inherit'] });
const meta = JSON.parse(readFileSync(join(d, 'o.json')));
let bad = 0;
for (const [k, [ordered, w, h, n]] of Object.entries(meta)) {
  const b = readFileSync(join(d, k + '.bin')), ref = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length));
  const gif = readFileSync(join(d, k + '.gif')), g = J.decodeGif(gif.buffer.slice(gif.byteOffset, gif.byteOffset + gif.length));
  const big = new Float32Array(w * h * 12);
  for (let y = 0; y < 2 * h; y++) for (let x = 0; x < 2 * w; x++) for (let c = 0; c < 3; c++) big[3 * (y * 2 * w + x) + c] = Math.min(255, g.frames[1][3 * ((y >> 1) * w + (x >> 1)) + c] + 9);
  let at = 0;
  const cmp = (name, a, tol) => {
    let m = 0;
    for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - ref[at + i]));
    at += a.length; const ok = m <= tol; bad += !ok;
    console.log(ok ? 'ok    ' : 'ÉCART ', k.padEnd(10), name.padEnd(12), 'écart maximal', m.toFixed(5));
  };
  for (let i = 0; i < n; i++) cmp('image ' + i, g.frames[i], 0);
  cmp('incertitude', J.gapMap(g.frames[1]), 1e-4);
  cmp('lissage', J.smooth(g.frames[1], w, h, k), 1);
  cmp('entrée', J.netInput(g.frames, 1, w, h, 13, k), .0041);
  cmp('verrou', J.lock(big, g.frames[1], w, h, 2), 2);   // bicubique côté Python, bilinéaire côté page
  if (J.isOrdered(g.frames[1], w, h) !== ordered) { bad++; console.log('ÉCART  détection du motif', k); }
}
process.exit(bad ? 1 : 0);
