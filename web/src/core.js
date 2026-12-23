// Restauration et encodage, sans aucune dépendance à la page. Portage exact de gifhd/ (Python).
import { parseGIF, decompressFrames } from 'gifuct-js';
import { GIFEncoder } from 'gifenc';

export function decodeGif(buffer) {
  const gif = parseGIF(buffer);
  const parts = decompressFrames(gif, true);
  const { width: w, height: h } = gif.lsd;
  const canvas = new Uint8Array(w * h * 3).fill(255);
  const frames = [], delays = [];
  for (const p of parts) {
    const { left, top, width, height } = p.dims;
    const before = p.disposalType === 3 ? canvas.slice() : null;
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const s = 4 * (y * width + x), d = 3 * ((y + top) * w + x + left);
      if (p.patch[s + 3]) { canvas[d] = p.patch[s]; canvas[d + 1] = p.patch[s + 1]; canvas[d + 2] = p.patch[s + 2]; }
    }
    frames.push(canvas.slice());
    delays.push(p.delay <= 10 ? 100 : p.delay);       // comme les navigateurs
    if (before) canvas.set(before);
    else if (p.disposalType === 2)
      for (let y = top; y < top + height; y++) canvas.fill(255, 3 * (y * w + left), 3 * (y * w + left + width));
  }
  return { w, h, frames, delays };
}

// Incertitude par pixel : demi-distance à la couleur de palette la plus proche
export function gapMap(f) {
  const n = f.length / 3, id = new Map(), out = new Float32Array(n), ref = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const k = (f[3 * i] << 16) | (f[3 * i + 1] << 8) | f[3 * i + 2];
    if (!id.has(k)) id.set(k, id.size);
    ref[i] = id.get(k);
  }
  const c = [...id.keys()].map(k => [k >> 16, (k >> 8) & 255, k & 255]);
  if (c.length < 2 || c.length > 4096) return out;
  const d = new Float32Array(c.length).fill(Infinity);
  for (let i = 0; i < c.length; i++) for (let j = i + 1; j < c.length; j++) {
    const e = (c[i][0] - c[j][0]) ** 2 + (c[i][1] - c[j][1]) ** 2 + (c[i][2] - c[j][2]) ** 2;
    if (e < d[i]) d[i] = e;
    if (e < d[j]) d[j] = e;
  }
  for (let i = 0; i < n; i++) out[i] = Math.min(1, Math.sqrt(d[ref[i]]) / 128);
  return out;
}

// Entrée du réseau : 3 images voisines, carte d'incertitude, puis image lissée si le modèle en compte 13
export function netInput(frames, i, w, h, channels = 10, kind = 'diffusion') {
  const n = w * h, x = new Float32Array(channels * n), T = frames.length;
  for (let k = 0; k < 3; k++) {
    const f = frames[Math.min(T - 1, Math.max(0, i + k - 1))];
    for (let p = 0; p < n; p++) for (let c = 0; c < 3; c++) x[(3 * k + c) * n + p] = f[3 * p + c] / 255;
  }
  x.set(gapMap(frames[i]), 9 * n);
  if (channels === 13) {
    const y = smooth(frames[i], w, h, kind);
    for (let p = 0; p < n; p++) for (let c = 0; c < 3; c++) x[(10 + c) * n + p] = y[3 * p + c] / 255;
  }
  return x;
}

// Motif de tramage régulier, ou non : même rapport F que gifio.detect_dither
export function isOrdered(f, w, h) {
  if (w < 24 || h < 24) return false;
  const g = new Float32Array(w * h), m = new Float64Array(64), W = w >> 3 << 3, H = h >> 3 << 3, k = W * H / 64;
  for (let p = 0; p < g.length; p++) g[p] = .299 * f[3 * p] + .587 * f[3 * p + 1] + .114 * f[3 * p + 2];
  const mir = (i, n) => i < 0 ? -i : i >= n ? 2 * n - 2 - i : i;
  let sum = 0, sq = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let a = 0;
    for (let v = -1; v < 2; v++) for (let u = -1; u < 2; u++) a += g[mir(y + v, h) * w + mir(x + u, w)];
    const e = Math.max(-24, Math.min(24, g[y * w + x] - a / 9));
    m[(y & 7) * 8 + (x & 7)] += e / k; sum += e; sq += e * e;
  }
  const n = W * H, mean = sum / n, v = sq / n - mean * mean;
  let b = 0;
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {   // sans la grille 8x8 des codecs vidéo
    let r = 0, c = 0;
    for (let i = 0; i < 8; i++) { r += m[y * 8 + i] / 8; c += m[i * 8 + x] / 8; }
    b += (m[y * 8 + x] - r - c + mean) ** 2 / 64;
  }
  return k * b / Math.max(1e-6, v) > 3;
}

// Sans IA : l'image la plus lisse compatible avec le GIF. Portage de restore.smooth
export function smooth(f, w, h, kind, steps = 12) {
  const N = w * h * 3, y = new Float32Array(N), weight = kind === 'ordered' ? .003 : .0015, k = 1 / (8 * weight), r = 3 * w;
  for (let i = 0; i < N; i++) y[i] = f[i] / 255;
  const px = new Float32Array(N), py = new Float32Array(N), u = new Float32Array(N), z = new Float32Array(N), d = new Float32Array(N);
  let x = y.slice();
  // divergence avec bords repliés, comme np.roll côté Python
  const div = out => {
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) for (let c = 0; c < 3; c++) {
      const q = 3 * (j * w + i) + c;
      out[q] = z[q] + weight * (px[q] - px[i ? q - 3 : q + r - 3] + py[q] - py[j ? q - r : q + N - r]);
    }
  };
  for (let s = 0; s < steps; s++) {
    for (let i = 0; i < N; i++) d[i] = y[i] - x[i];
    const b = blur(blur(d, w, h, .6), w, h, .6);
    for (let i = 0; i < N; i++) z[i] = x[i] + b[i];
    for (let t = 0; t < 4; t++) {
      div(u);
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
        const q = 3 * (j * w + i);
        let n = 0;
        for (let c = q; c < q + 3; c++) {
          px[c] += k * (i < w - 1 ? u[c + 3] - u[c] : 0);
          py[c] += k * (j < h - 1 ? u[c + r] - u[c] : 0);
          n += px[c] * px[c] + py[c] * py[c];
        }
        if (n > 1) { n = 1 / Math.sqrt(n); for (let c = q; c < q + 3; c++) { px[c] *= n; py[c] *= n; } }
      }
    }
    div(u);
    x.set(u);
  }
  const out = new Uint8ClampedArray(N);
  for (let i = 0; i < N; i++) out[i] = x[i] * 255;
  return out;
}

function blur(src, w, h, sigma) {                       // flou gaussien, trois canaux entrelacés
  const r = Math.ceil(4 * sigma), k = new Float32Array(2 * r + 1);
  let s = 0;
  for (let i = -r; i <= r; i++) s += k[i + r] = Math.exp(-i * i / (2 * sigma * sigma));
  const mir = (i, n) => { while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i; return i; };
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
    let a = 0;
    for (let i = -r; i <= r; i++) a += k[i + r] * src[3 * (y * w + mir(x + i, w)) + c];
    tmp[3 * (y * w + x) + c] = a / s;
  }
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
    let a = 0;
    for (let i = -r; i <= r; i++) a += k[i + r] * tmp[3 * (mir(y + i, h) * w + x) + c];
    out[3 * (y * w + x) + c] = a / s;
  }
  return out;
}

// Verrou : la couleur moyenne locale du résultat doit rester celle du GIF
export function lock(y, gif, w, h, s, margin = 3) {
  const W = w * s, d = new Float32Array(w * h * 3);
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) for (let c = 0; c < 3; c++) {
    let a = 0;
    for (let v = 0; v < s; v++) for (let u = 0; u < s; u++) a += y[3 * ((j * s + v) * W + i * s + u) + c];
    const p = 3 * (j * w + i) + c;
    d[p] = gif[p] - a / (s * s);
  }
  const b = blur(d, w, h, 2);
  for (let i = 0; i < b.length; i++) b[i] = Math.sign(b[i]) * Math.max(0, Math.abs(b[i]) - margin);
  const out = new Uint8ClampedArray(y.length);
  for (let j = 0; j < h * s; j++) for (let i = 0; i < W; i++) {
    const fx = Math.min(w - 1, Math.max(0, (i + .5) / s - .5)), fy = Math.min(h - 1, Math.max(0, (j + .5) / s - .5));
    const x0 = fx | 0, y0 = fy | 0, x1 = Math.min(w - 1, x0 + 1), y1 = Math.min(h - 1, y0 + 1), tx = fx - x0, ty = fy - y0;
    for (let c = 0; c < 3; c++) {
      const v = (b[3 * (y0 * w + x0) + c] * (1 - tx) + b[3 * (y0 * w + x1) + c] * tx) * (1 - ty)
        + (b[3 * (y1 * w + x0) + c] * (1 - tx) + b[3 * (y1 * w + x1) + c] * tx) * ty;
      const p = 3 * (j * W + i) + c;
      out[p] = y[p] + v;
    }
  }
  return out;
}

export function toBytes(y, n) {                          // sortie du réseau (CHW, 0 à 1) vers RGB entrelacé 0 à 255
  const out = new Float32Array(3 * n);
  for (let p = 0; p < n; p++) for (let c = 0; c < 3; c++) out[3 * p + c] = Math.min(255, Math.max(0, y[c * n + p] * 255));
  return out;
}

// Encodeur maison : plan de mélange de Knoll et masque à bruit bleu immobile
const toLin = x => (x /= 255) <= .04045 ? x / 12.92 : ((x + .055) / 1.055) ** 2.4;
const toByte = x => Math.round(255 * ((x = Math.min(1, Math.max(0, x))) <= .0031308 ? x * 12.92 : 1.055 * x ** (1 / 2.4) - .055));
export function oklab(r, g, b) {
  r = toLin(r); g = toLin(g); b = toLin(b);
  const l = Math.cbrt(.4122214708 * r + .5363325363 * g + .0514459929 * b), m = Math.cbrt(.2119034982 * r + .6806995451 * g + .1073969566 * b),
    s = Math.cbrt(.0883024619 * r + .2817188376 * g + .6299787005 * b);
  return [.2104542553 * l + .793617785 * m - .0040720468 * s, 1.9779984951 * l - 2.428592205 * m + .4505937099 * s, .0259040371 * l + .7827717662 * m - .808675766 * s];
}
export function fromOklab(L, a, b) {
  const l = (L + .3963377774 * a + .2158037573 * b) ** 3, m = (L - .1055613458 * a - .0638541728 * b) ** 3, s = (L - .0894841775 * a - 1.291485548 * b) ** 3;
  return [toByte(4.0767416621 * l - 3.3077115913 * m + .2309699292 * s), toByte(-1.2684380046 * l + 2.6097574011 * m - .3413193965 * s),
    toByte(-.0041960863 * l - .7034186147 * m + 1.707614701 * s)];
}

// Palette équitable : k-means pondéré dans Oklab, poids = pixels ** .75, pour que les couleurs rares gardent une place
export function palette(px, k = 255, steps = 10, fair = .75) {
  const sum = new Float64Array(4 << 15);
  for (let i = 0; i < px.length; i += 3) {
    const q = 4 * ((px[i] >> 3) << 10 | (px[i + 1] >> 3) << 5 | px[i + 2] >> 3);
    sum[q]++; sum[q + 1] += px[i]; sum[q + 2] += px[i + 1]; sum[q + 3] += px[i + 2];
  }
  const X = [], W = [];
  for (let q = 0; q < sum.length; q += 4) if (sum[q]) { X.push(oklab(sum[q + 1] / sum[q], sum[q + 2] / sum[q], sum[q + 3] / sum[q])); W.push(sum[q] ** fair); }
  const N = X.length, gap = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
  let C = X;
  if (N > k) {
    let seed = 1;
    const rnd = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
    C = [X[W.indexOf(W.reduce((a, b) => Math.max(a, b)))]];
    const d = X.map(x => gap(x, C[0]));
    while (C.length < k) {
      let r = rnd() * d.reduce((a, v, i) => a + v * W[i], 0), j = 0;
      while (j < N - 1 && (r -= d[j] * W[j]) > 0) j++;
      C.push(X[j]);
      for (let i = 0; i < N; i++) d[i] = Math.min(d[i], gap(X[i], X[j]));
    }
    for (let t = 0; t < steps; t++) {
      const m = new Float64Array(4 * k), c = new Float64Array(C.flat());
      for (let i = 0; i < N; i++) {
        const [x, y, z] = X[i];
        let e = Infinity, b = 0;
        for (let j = 0; j < 3 * k; j += 3) { const v = (c[j] - x) ** 2 + (c[j + 1] - y) ** 2 + (c[j + 2] - z) ** 2; if (v < e) { e = v; b = j / 3; } }
        m[4 * b] += W[i]; m[4 * b + 1] += W[i] * x; m[4 * b + 2] += W[i] * y; m[4 * b + 3] += W[i] * z;
      }
      C = C.map((o, j) => m[4 * j] ? [m[4 * j + 1] / m[4 * j], m[4 * j + 2] / m[4 * j], m[4 * j + 3] / m[4 * j]] : o);
    }
  }
  return [...new Map(C.map(c => fromOklab(...c)).map(c => [c.join(), c])).values()];
}

export function encodeGif(frames, delays, w, h, noise, { plan = 8, strength = .7, keep = 2, local = .5, progress } = {}) {
  const n = w * h, T = frames.length;
  // palette tirée d'un échantillon régulier ; `todo` limite l'échantillon aux pixels redessinés
  const learn = (list, todo) => {
    const N = todo ? todo.length : n * list.length, take = Math.min(N, todo ? 120000 : 600000), px = new Uint8Array(3 * take);
    for (let i = 0; i < take; i++) {
      const q = Math.floor((i + .5) * N / take), f = list[todo ? 0 : (q / n) | 0], p = todo ? todo[q] : q % n;
      px[3 * i] = f[3 * p]; px[3 * i + 1] = f[3 * p + 1]; px[3 * i + 2] = f[3 * p + 2];
    }
    const pal = palette(px);
    return { pal, P: new Float32Array(pal.flat()), lum: pal.map(c => .299 * c[0] + .587 * c[1] + .114 * c[2]), lut: new Int16Array(1 << 18).fill(-1) };
  };
  const near = (o, k) => {
    if (o.lut[k] >= 0) return o.lut[k];
    const r = ((k >> 12) & 63) * 4 + 2, g = ((k >> 6) & 63) * 4 + 2, b = (k & 63) * 4 + 2, P = o.P;
    let best = 0, e = Infinity;
    for (let i = 0; i < P.length; i += 3) {
      const v = 2 * (P[i] - r) ** 2 + 4 * (P[i + 1] - g) ** 2 + 3 * (P[i + 2] - b) ** 2;
      if (v < e) { e = v; best = i / 3; }
    }
    return o.lut[k] = best;
  };
  const base = learn(frames);
  const gif = GIFEncoder(), shown = new Int32Array(n).fill(-1), src = new Float32Array(3 * n);
  const cand = new Uint8Array(plan), q = v => Math.min(255, Math.max(0, v)) >> 2;
  let clock = 0, sent = 0;
  for (let t = 0; t < T; t++) {
    const f = frames[t], idx = new Uint8Array(n), todo = [];
    let still = null;
    if (t) {                                             // zones calmes, écart moyenné sur 3x3 (images intégrales)
      const I = new Float64Array(3 * (w + 1) * (h + 1));
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
        const p = 3 * (y * w + x) + c, o = 3 * ((y + 1) * (w + 1) + x + 1) + c;
        I[o] = f[p] - src[p] + I[o - 3] + I[o - 3 * (w + 1)] - I[o - 3 * (w + 2)];
      }
      still = (x, y) => {
        const a = Math.max(0, x - 1), b = Math.min(w, x + 2), c0 = Math.max(0, y - 1), d = Math.min(h, y + 2), m = (b - a) * (d - c0);
        for (let c = 0; c < 3; c++) {
          const s = I[3 * (d * (w + 1) + b) + c] - I[3 * (c0 * (w + 1) + b) + c] - I[3 * (d * (w + 1) + a) + c] + I[3 * (c0 * (w + 1) + a) + c];
          if (Math.abs(s / m) > keep) return false;
        }
        return true;
      };
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (!still || !still(x, y)) todo.push(y * w + x);
    // si plus de la moitié de l'image change, elle reçoit sa propre palette
    const o = t && todo.length > local * n ? learn([f], todo) : base, { pal, P, lum } = o, clear = pal.length;
    idx.fill(clear);
    for (const p of todo) {
      const x = p % w, y = (p / w) | 0, r = f[3 * p], g = f[3 * p + 1], b = f[3 * p + 2];
      let er = 0, eg = 0, eb = 0;
      for (let i = 0; i < plan; i++) {
        const c = near(o, (q(r + er * strength) << 12) | (q(g + eg * strength) << 6) | q(b + eb * strength));
        let j = i;                                       // tri par insertion selon la luminance
        while (j && lum[cand[j - 1]] > lum[c]) { cand[j] = cand[j - 1]; j--; }
        cand[j] = c;
        er += r - P[3 * c]; eg += g - P[3 * c + 1]; eb += b - P[3 * c + 2];
      }
      const c = cand[(noise[(y & 63) * 64 + (x & 63)] * plan) >> 12];
      const rgb = (pal[c][0] << 16) | (pal[c][1] << 8) | pal[c][2];
      if (rgb !== shown[p]) { idx[p] = c; shown[p] = rgb; }
      src[3 * p] = r; src[3 * p + 1] = g; src[3 * p + 2] = b;
    }
    clock += delays[t];
    const d = Math.max(2, Math.round(clock / 10) - sent);
    sent += d;
    gif.writeFrame(idx, w, h, { palette: t && o === base ? undefined : [...pal, [0, 0, 0]], transparent: true, transparentIndex: clear, delay: d * 10, dispose: 1 });
    progress?.(t + 1, T);
  }
  gif.finish();
  return gif.bytes();
}
