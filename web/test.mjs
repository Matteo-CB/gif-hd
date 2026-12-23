// node web/test.mjs : ouvre la démo dans un vrai navigateur, taille téléphone, restaure un GIF et vérifie le résultat.
import { createServer } from 'node:http';
import { readFileSync, existsSync, writeFileSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import { extname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
const { chromium } = createRequire(import.meta.url)('playwright');
const here = fileURLToPath(new URL('.', import.meta.url)), dist = join(here, 'dist');
const input = process.argv[2] || join(here, '../data/bench/visage_x2_diffusion.gif'), out = process.argv[3] || join(here, '../logs/web_resultat.gif');
const scale = process.argv[4] || '2', types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm', '.svg': 'image/svg+xml', '.webmanifest': 'application/manifest+json' };
const server = createServer((q, r) => {
  const p = join(dist, q.url === '/' ? 'index.html' : decodeURIComponent(q.url.split('?')[0]));
  if (!p.startsWith(dist) || !existsSync(p) || statSync(p).isDirectory()) return r.writeHead(404).end();
  r.writeHead(200, { 'content-type': types[extname(p)] || 'application/octet-stream', 'cross-origin-opener-policy': 'same-origin', 'cross-origin-embedder-policy': 'require-corp' }).end(readFileSync(p));
}).listen(0);
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
const errors = [], seen = new Set();
page.on('request', r => r.url().includes('/ort/') && seen.add(r.url().split('/').pop()));
page.on('pageerror', e => errors.push(e.message));
page.on('console', m => m.type() === 'error' && errors.push(m.text()));
try {
  await page.goto(`http://localhost:${server.address().port}/`);
  await page.setInputFiles('#file', input);
  await page.check(`[name=scale][value="${scale}"]`);
  await page.click('#go');
  await page.waitForFunction(() => document.body.dataset.done || document.getElementById('status').textContent.startsWith('Échec'), null, { timeout: 170000 });
  const status = await page.textContent('#status');
  if (status.startsWith('Échec')) throw new Error(status);
  const b64 = await page.evaluate(async () => { const b = new Uint8Array(await (await fetch(document.getElementById('save').href)).arrayBuffer()); let s = ''; for (let i = 0; i < b.length; i += 32768) s += String.fromCharCode(...b.subarray(i, i + 32768)); return btoa(s); });
  writeFileSync(out, Buffer.from(b64, 'base64'));
  await page.screenshot({ path: join(here, '../logs/web_capture.png'), fullPage: true });
  const wide = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
  console.log(await page.textContent('#size'), '|', status, '|', out);
  console.log('moteur chargé :', [...seen].join(', '));
  if (wide) errors.push('la page déborde en largeur');
} finally { await browser.close(); server.close(); }
if (errors.length) { console.error('ERREURS', errors); process.exit(1); }
