// node build.mjs : construit dist/, prêt à servir en statique
import { build } from 'esbuild';
import { cpSync, existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
rmSync('dist', { recursive: true, force: true });
mkdirSync('dist/ort', { recursive: true }); mkdirSync('dist/models');
await build({ entryPoints: ['src/main.js', 'src/worker.js'], bundle: true, format: 'esm', minify: true, outdir: 'dist', external: ['node:*'], logLevel: 'warning' });
for (const f of ['index.html', 'manifest.webmanifest', 'icon.svg', 'sw.js', 'bluenoise_64.bin']) cpSync(f, 'dist/' + f);
const ort = 'node_modules/onnxruntime-web/dist/';
for (const f of readdirSync(ort)) if (/^ort-wasm-simd-threaded\.asyncify\.(wasm|mjs)$/.test(f)) cpSync(ort + f, 'dist/ort/' + f);
for (const m of ['couleurs_x1', 'restaure_x2']) {
  const p = `../weights/${m}.onnx`;
  if (!existsSync(p)) throw new Error(`${p} manque : lancer python -m gifhd.export weights/${m}.pth --formats onnx`);
  cpSync(p, `dist/models/${m}.onnx`);
}
console.log('dist/ prêt');
