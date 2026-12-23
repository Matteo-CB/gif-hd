import * as ort from 'onnxruntime-web/webgpu';
import { decodeGif, isOrdered, netInput, lock, toBytes, encodeGif } from './core.js';

ort.env.wasm.wasmPaths = new URL('./ort/', self.location.href).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
const nets = {};
let noise;

async function net(scale) {
  if (!nets[scale]) {
    const url = `./models/${scale === 1 ? 'couleurs_x1' : 'restaure_x2'}.onnx`;
    let engine = 'wasm', s;
    if (navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null)) {
      try { s = await ort.InferenceSession.create(url, { executionProviders: ['webgpu'] }); engine = 'webgpu'; } catch { /* repli */ }
    }
    nets[scale] = { s: s || await ort.InferenceSession.create(url, { executionProviders: ['wasm'] }), engine };
  }
  return nets[scale];
}

self.onmessage = async ({ data: { buffer, scale } }) => {
  const say = (type, o = {}, move = []) => self.postMessage({ type, ...o }, move);
  try {
    noise ??= new Uint16Array(await (await fetch('./bluenoise_64.bin')).arrayBuffer());
    const t0 = performance.now(), g = decodeGif(buffer), W = g.w * scale, H = g.h * scale;
    if (W * H * g.frames.length > 4e8) throw new Error('GIF trop grand pour cette démo : essayer sans agrandir.');
    say('info', { w: g.w, h: g.h, W, H, n: g.frames.length });
    const { s, engine } = await net(scale), out = [], kind = isOrdered(g.frames[0], g.w, g.h) ? 'ordered' : 'diffusion';
    const C = s.inputMetadata?.[0]?.shape?.[1] || 10;
    for (let i = 0; i < g.frames.length; i++) {
      const x = new ort.Tensor('float32', netInput(g.frames, i, g.w, g.h, C, kind), [1, C, g.h, g.w]);
      const y = (await s.run({ x })).y;
      out.push(lock(toBytes(await y.getData(), W * H), g.frames[i], g.w, g.h, scale));
      say('step', { name: 'Restauration', at: i + 1, of: g.frames.length });
    }
    const t1 = performance.now();
    const gif = encodeGif(out, g.delays, W, H, noise, { progress: (at, of) => say('step', { name: 'Encodage', at, of }) });
    say('done', { gif, engine, restore: t1 - t0, encode: performance.now() - t1 }, [gif.buffer]);
  } catch (e) { say('error', { message: e.message || String(e) }); }
};
