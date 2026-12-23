// Fabrique des scènes propres que les films ne couvrent pas : dessin animé 2D, jeu, écran.
// node scripts/scenes.mjs train|banc          sortie : data/raw/scenes/*.rgb + scenes.json
import { createRequire } from 'node:module';
import { readFileSync, readdirSync, mkdirSync, writeFileSync } from 'node:fs';
import { execSync } from 'node:child_process';
const require = createRequire(import.meta.url), R = new URL('../', import.meta.url).pathname;
let pw;
try { pw = require('playwright'); } catch { pw = createRequire(execSync('npm root -g').toString().trim() + '/x.js')('playwright'); }
const mode = process.argv[2] || 'train', only = process.argv[3], raw = R + 'data/raw/', out = raw + `scenes/${mode}/`;
mkdirSync(out, { recursive: true });
const uri = f => `data:image/${f.endsWith('svg') ? 'svg+xml' : 'png'};base64,` + readFileSync(f).toString('base64');
const mul = s => () => { s |= 0; s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
const pick = (r, a) => a[Math.floor(r() * a.length)];

const lotties = readdirSync(raw + 'lottie').filter(f => f.endsWith('.json')).sort();
// les 409 premiers suffisent : la suite contient surtout des variantes de personnages
const emojis = readdirSync(raw + 'emoji').filter(f => /^emoji_u1f[0-9a-f]+\.svg$/.test(f) && f <= 'emoji_u1f468.svg').sort();
// un fichier sur dix est réservé au banc
const held = (a, b) => a.filter((_, i) => (i % 10 === 0) === b);

const lottiePage = `<style>*{margin:0}body{overflow:hidden}#a{position:absolute;inset:0;display:flex;align-items:center;justify-content:center}#a svg{width:100%;height:100%}</style><div id=a></div>
<script>${readFileSync(R + 'web/node_modules/lottie-web/build/player/lottie_svg.min.js', 'utf8').replace(/<\/script/g, '<\\/script')}</script>`;

// dessin animé et jeu : décor en à-plats, contours noirs, personnages qui bougent
const stage = (seed, imgs, W, H, bg) => `<style>*{margin:0}body{overflow:hidden}</style><canvas id=c width=${W} height=${H}></canvas><script>{   // bloc obligatoire : la page sert à plusieurs scènes, les constantes ne doivent pas se heurter
const R=(${mul})(${seed}),W=${W},H=${H},g=c.getContext('2d');g.imageSmoothingQuality='high';const I=${JSON.stringify(imgs)}.map(u=>{const i=new Image;i.src=u;return i});
const B=${JSON.stringify(bg || [])}.map(u=>{const i=new Image;i.src=u;return i});
const col=(s,l)=>'hsl('+R()*360+' '+(s+R()*30)+'% '+(l+R()*35)+'%)',sky=[col(45,40),col(45,50)],flat=R()<.4,line=R()<.6?2+R()*4:0;
const hills=[0,1,2].map(k=>({c:col(35,22),y:H*(.45+.17*k),a:20+R()*50,f:.004+R()*.012,p:R()*9,v:(k+1)*(1+R()*3)}));
const S=I.map((i,k)=>({i,x:W*(.1+.8*R()),y:H*(.2+.65*R()),s:60+R()*R()*260,vx:(R()-.5)*22,vy:(R()-.5)*8,w:(R()-.5)*.12}));
const drops=[...Array(R()<.3?60:0)].map(()=>[R()*W,R()*H,1+R()*4]);const dc=col(60,60);
window.draw=t=>{const d=g.createLinearGradient(0,0,0,H);d.addColorStop(0,sky[0]);d.addColorStop(1,flat?sky[0]:sky[1]);g.fillStyle=d;g.fillRect(0,0,W,H);
if(B.length)B.forEach((b,k)=>{const w=b.width*H/b.height,o=-(t*4*(k+1))%w;for(let x=o;x<W;x+=w)g.drawImage(b,x,0,w,H)});else for(const h of hills){g.beginPath();g.moveTo(0,H);for(let x=0;x<=W;x+=4)g.lineTo(x,h.y+h.a*Math.sin(h.f*(x+t*h.v)+h.p)+h.a*.4*Math.sin(2.3*h.f*(x+t*h.v)));g.lineTo(W,H);g.closePath();g.fillStyle=h.c;g.fill();if(line){g.lineWidth=line;g.strokeStyle='#111';g.stroke()}}
for(const s of S){g.save();g.translate(s.x+s.vx*t,s.y+s.vy*t);g.rotate(s.w*t);g.drawImage(s.i,-s.s/2,-s.s/2,s.s,s.s*s.i.height/s.i.width);g.restore()}
g.fillStyle=dc;for(const p of drops){g.beginPath();g.arc(p[0],(p[1]+t*9)%H,p[2],0,7);g.fill()}};
window.ready=Promise.all([...I,...B].map(i=>i.decode()))}</script>`;

const words = 'le projet avance bien nous avons une nouvelle image couleur palette fichier serveur message envoyer demain réunion budget client total ventes graphique mise à jour erreur test photo voyage musique équipe lien merci super parfait question réponse'.split(' ');
const say = (r, n) => Array.from({ length: n }, () => pick(r, words)).join(' ');
function screen(seed, banc) {
  const r = mul(seed), dark = r() < .5, hue = r() * 360, kind = banc || pick(r, ['code', 'chat', 'tableau', 'article']);
  const bg = dark ? `hsl(${hue} ${r() * 25}% ${8 + r() * 10}%)` : `hsl(${hue} ${r() * 30}% ${94 + r() * 6}%)`, fg = dark ? '#e6e6e6' : '#1b1b1f', ac = `hsl(${hue} ${60 + r() * 40}% ${dark ? 62 : 42}%)`;
  const c = () => `hsl(${r() * 360} ${55 + r() * 45}% ${dark ? 60 + r() * 15 : 32 + r() * 18}%)`, size = 11 + r() * 8;
  let body = '';
  if (kind === 'code' || kind === 'terminal') {
    const p = [c(), c(), c(), c(), fg];
    for (let i = 0; i < 70; i++) body += `<div style="white-space:pre;padding-left:${Math.floor(r() * 4) * 24}px"><span style="opacity:.4">${String(i + 1).padStart(3)}  </span>${Array.from({ length: 2 + r() * 7 | 0 }, () => `<span style="color:${pick(r, p)}">${pick(r, words)}${pick(r, ['(', ')', ' = ', '.', ', ', ': ', ' '])}</span>`).join('')}</div>`;
    body = `<div style="font-family:monospace">${body}</div>`;
  } else if (kind === 'chat') {
    for (let i = 0; i < 28; i++) { const me = r() < .5; body += `<div style="margin:9px 0;display:flex;${me ? 'justify-content:flex-end' : ''}"><i style="width:26px;height:26px;border-radius:50%;background:linear-gradient(${c()},${c()});margin:0 8px"></i><p style="max-width:55%;padding:8px 12px;border-radius:14px;background:${me ? ac : dark ? '#333741' : '#e4e6ec'};color:${me ? '#fff' : fg}">${say(r, 3 + r() * 14)}</p></div>`; }
  } else if (kind === 'tableau' || kind === 'graphiques') {
    for (let k = 0; k < 4; k++) {
      body += `<h3 style="color:${ac};margin:14px 0 6px">${say(r, 3)}</h3><div style="display:flex;align-items:flex-end;height:120px;gap:5px">${Array.from({ length: 18 }, () => `<b style="flex:1;height:${15 + r() * 85}%;background:${r() < .5 ? ac : c()};border-radius:3px 3px 0 0"></b>`).join('')}</div><table style="width:100%;border-collapse:collapse">`;
      for (let i = 0; i < 6; i++) body += `<tr>${Array.from({ length: 5 }, (_, j) => `<td style="border-bottom:1px solid ${dark ? '#444' : '#ccc'};padding:4px 8px;color:${j ? fg : ac}">${j ? (r() * 9999).toFixed(j > 2 ? 2 : 0) : pick(r, words)}</td>`).join('')}</tr>`;
      body += '</table>';
    }
  } else for (let i = 0; i < 14; i++) body += `${i % 3 ? '' : `<h2 style="color:${ac};margin:12px 0">${say(r, 4)}</h2>`}<p style="margin:8px 0;line-height:1.5">${say(r, 34)}. <a style="color:${ac};text-decoration:underline">${say(r, 3)}</a> ${say(r, 18)}</p>${r() < .3 ? `<div style="height:90px;border-radius:8px;background:linear-gradient(${90 * r()}deg,${c()},${c()},${c()})"></div>` : ''}`;
  const v = r() < .4 ? 0 : 3 + r() * 20;
  return `<meta charset=utf8><style>*{margin:0;box-sizing:border-box}body{overflow:hidden;background:${bg};color:${fg};font:${size}px ${pick(r, ['Inter', 'DejaVu Sans', 'Liberation Serif', 'sans-serif'])}}</style>
<div style="height:34px;background:${ac};color:#fff;padding:8px 14px;position:relative;z-index:2">${say(r, 3)}</div><div id=s style="padding:12px 18px">${body}</div>
<svg id=m width=20 height=26 style="position:absolute;z-index:3"><path d="M1 1v20l5-5 4 9 4-2-4-8h7z" fill="#fff" stroke="#000" stroke-width="1.5"/></svg>
<script>window.draw=t=>{s.style.transform='translateY(-'+(${v}*t)+'px)';m.style.left=${200 + r() * 400}+t*${(r() - .5) * 26}+'px';m.style.top=${150 + r() * 200}+t*${(r() - .5) * 18}+'px'}</script>`;
}

const jobs = [], tux = f => uri(raw + 'supertux/' + f), em = (r, n, b) => Array.from({ length: n }, () => uri(raw + 'emoji/' + pick(r, held(emojis, b))));
if (mode === 'train') {
  held(lotties, false).forEach((f, i) => jobs.push({ kind: 'dessin', name: f, lottie: f, seed: i, n: 3, w: 768, h: 512 }));
  for (let i = 0; i < 260; i++) { const r = mul(5000 + i); jobs.push({ kind: 'jeu', name: `scene${i}`, html: () => stage(5000 + i, em(r, 5 + r() * 9 | 0, false), 768, 512), n: 3, w: 768, h: 512 }); }
  for (let i = 0; i < 260; i++) jobs.push({ kind: 'ecran', name: `ecran${i}`, html: () => screen(9000 + i), n: 3, w: 768, h: 512 });
} else {
  jobs.push({ kind: 'dessin', name: 'dessin', lottie: process.env.LOTTIE || 'curly_hair_character_loop.json', seed: 3, n: 24, w: 768, h: 512 });
  jobs.push({ kind: 'jeu', name: 'toon', html: () => stage(77, em(mul(77), 9, true), 960, 540), n: 24, w: 960, h: 540 });
  const sprites = ['fatbat', 'bouncing_snowball', 'bag'].flatMap(d => readdirSync(raw + 'supertux/creatures/' + d).filter(f => f.endsWith('.png')).slice(0, 2).map(f => tux(`creatures/${d}/${f}`)));
  jobs.push({ kind: 'jeu', name: 'jeu', html: () => stage(12, sprites.concat(em(mul(12), 3, true)), 960, 540, [tux(process.env.FOND || 'background/forest/forest_panorama.png')]), n: 24, w: 960, h: 540 });
  jobs.push({ kind: 'ecran', name: 'ecran', html: () => screen(31, 'graphiques'), n: 24, w: 960, h: 540 });
  jobs.push({ kind: 'ecran', name: 'texte', html: () => screen(8, 'terminal'), n: 24, w: 960, h: 540 });
}
const todo = jobs.filter(j => !only || j.kind === only || j.name === only), browser = await pw.chromium.launch(), done = [];
await Promise.all([0, 1, 2, 3].map(async () => {
  const page = await browser.newPage();
  let fault = null;
  page.on('pageerror', e => fault = e);
  for (let j; j = todo.shift();) try {
    await page.setViewportSize({ width: j.w, height: j.h });
    let f = t => t;
    if (j.lottie) {
      const r = mul(700 + j.seed);
      await page.setContent(lottiePage);
      const total = await page.evaluate(([d, bg]) => new Promise(ok => {
        document.body.style.background = bg;
        window.L = lottie.loadAnimation({ container: a, renderer: 'svg', loop: false, autoplay: false, animationData: d, rendererSettings: { preserveAspectRatio: 'xMidYMid slice' } });
        window.draw = t => L.goToAndStop(t, true);
        L.addEventListener('DOMLoaded', () => ok(L.totalFrames));
      }), [JSON.parse(readFileSync(raw + 'lottie/' + j.lottie)), `hsl(${r() * 360} ${r() * 70}% ${r() < .5 ? 88 + r() * 12 : 15 + r() * 60}%)`]);
      const start = total * (j.n > 3 ? .1 : .3 + .3 * r());
      f = t => (start + t * 2) % Math.max(1, total);
    } else { await page.setContent(j.html()); await page.evaluate(() => window.ready); }
    if (fault) { const e = fault; fault = null; throw e; }
    const px = [];
    for (let t = 0; t < j.n; t++) { await page.evaluate(t => { draw(t); return new Promise(ok => requestAnimationFrame(ok)); }, f(t)); px.push(await page.screenshot({ type: 'png' })); }
    j.files = px.map((b, t) => { const p = `${j.kind}_${j.name.replace(/[^\w]/g, '_')}_${t}.png`; writeFileSync(out + p, b); return p; });
    done.push({ kind: j.kind, name: j.name, files: j.files });
  } catch (e) { console.log('ignoré', j.name, String(e).split('\n')[0].slice(0, 90)); }
}));
await browser.close();
if (!only) writeFileSync(out + 'scenes.json', JSON.stringify(done.sort((a, b) => a.name < b.name ? -1 : 1)));
console.log(mode, done.length, 'scènes');
