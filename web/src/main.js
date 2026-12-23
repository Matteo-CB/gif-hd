const $ = id => document.getElementById(id);
const worker = new Worker('./worker.js', { type: 'module' });
let file, urls = [];
const link = b => { const u = URL.createObjectURL(b); urls.push(u); return u; };
const mo = n => (n / 1e6).toFixed(2).replace('.', ',') + ' Mo';
const sec = ms => (ms / 1000).toFixed(1).replace('.', ',') + ' s';

function start() {
  if (!file) return;
  urls.forEach(URL.revokeObjectURL); urls = [];
  $('before').src = link(file);
  $('after').removeAttribute('src');
  $('view').hidden = false; $('result').hidden = true; $('bar').hidden = false; $('bar').value = 0;
  $('status').textContent = 'Lecture du GIF';
  $('go').disabled = true;
  const scale = +document.querySelector('[name=scale]:checked').value;
  file.arrayBuffer().then(buffer => worker.postMessage({ buffer, scale }, [buffer]));
}

worker.onmessage = ({ data: d }) => {
  if (d.type === 'info') { $('frame').style.aspectRatio = `${d.W} / ${d.H}`; $('size').textContent = `${d.w} x ${d.h} vers ${d.W} x ${d.H}, ${d.n} images`; }
  if (d.type === 'step') {
    $('status').textContent = `${d.name} : image ${d.at} sur ${d.of}`;
    $('bar').value = (d.name === 'Encodage' ? .7 : 0) + (d.name === 'Encodage' ? .3 : .7) * d.at / d.of;
  }
  if (d.type === 'error') { $('status').textContent = 'Échec : ' + d.message; $('bar').hidden = true; $('go').disabled = false; }
  if (d.type === 'done') {
    const b = new Blob([d.gif], { type: 'image/gif' }), u = link(b);
    $('after').src = u; $('save').href = u; $('save').download = file.name.replace(/\.gif$/i, '') + '-hd.gif';
    $('status').textContent = `${mo(file.size)} vers ${mo(b.size)}. Restauration ${sec(d.restore)}, encodage ${sec(d.encode)} (${d.engine}).`;
    $('bar').hidden = true; $('result').hidden = false; $('go').disabled = false;
    document.body.dataset.done = '1';
  }
};
$('file').onchange = e => { file = e.target.files[0]; $('name').textContent = file ? file.name : 'Aucun fichier'; $('go').disabled = !file; };
$('go').onclick = start;
$('cut').oninput = e => $('frame').style.setProperty('--cut', e.target.value + '%');
if ('serviceWorker' in navigator) navigator.serviceWorker.register('./sw.js');
