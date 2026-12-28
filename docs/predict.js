import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/ort.wasm.min.mjs';
import { preprocess } from './preprocess.js';
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.27.0/dist/';

const config = await (await fetch('model_config.json')).json();
const LENGTH = config.length, THRESHOLD = config.threshold;

let session;
async function score(flux) {
  session ??= await ort.InferenceSession.create('model.onnx');
  const input = Float32Array.from(preprocess(flux, config), v => Math.max(v, config.lower_clip) / config.scale);
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', input, [1, LENGTH, 1]) });
  return out[session.outputNames[0]].data[0];
}

const panel = document.createElement('article');
panel.className = 'panel';
panel.style.marginTop = '22px';
panel.innerHTML = `<div class="panel-head"><h2>Try the Model</h2><span class="subtle">Runs in your browser</span></div>
  <p>Load the examples or a CSV with one star per row (${LENGTH} flux values, optional LABEL column).</p>
  <div class="controls" style="flex-wrap:wrap">
    <button class="secondary" id="demo">Load examples</button>
    <input type="file" id="file" accept=".csv">
    <select class="select" id="star" aria-label="Star" hidden></select>
  </div>
  <p id="result" role="status"></p>
  <svg id="curve" viewBox="0 0 1000 220" style="width:100%" role="img" aria-label="Raw light curve"></svg>`;
document.getElementById('model').after(panel);
const $ = id => panel.querySelector('#' + id);
let stars = [], run = 0;

function load(text) {
  const rows = text.trim().split(/\r?\n/).map(r => r.split(','));
  const header = isNaN(Number(rows[0][0])) ? rows.shift().map(h => h.replace(/"/g, '').trim()) : [];
  const lab = header.indexOf('LABEL');
  stars = rows.map(r => ({
    label: lab < 0 ? null : Number(r[lab]),
    flux: r.filter((_, i) => i !== lab).map(v => v.trim() ? Number(v) : NaN)
  }));
  if (!stars.length || stars.some(s => s.flux.length !== LENGTH || !s.flux.every(Number.isFinite))) {
    stars = [];
    $('star').hidden = true;
    $('curve').innerHTML = '';
    $('result').textContent = `Each row needs exactly ${LENGTH} numeric values.`;
    return;
  }
  $('star').replaceChildren(...stars.map((_, i) => new Option('Star ' + i, i)));
  $('star').hidden = false;
  show();
}

async function show() {
  const mine = ++run, s = stars[$('star').value];
  const lo = Math.min(...s.flux), span = Math.max(...s.flux) - lo || 1;
  const points = s.flux.map((v, i) => `${(i / (LENGTH - 1) * 1000).toFixed(1)},${(215 - (v - lo) / span * 210).toFixed(1)}`).join(' ');
  $('curve').innerHTML = `<polyline fill="none" stroke="#79dce8" stroke-width="1" points="${points}"/>`;
  $('result').textContent = 'Scoring…';
  try {
    const p = await score(s.flux);
    if (mine !== run) return;
    const truth = s.label === null ? '' : ` Label in file: ${s.label === 2 ? 'confirmed-planet host' : 'not labelled as a host'}.`;
    $('result').textContent = `Score ${p.toFixed(3)} (threshold ${THRESHOLD.toFixed(3)}): ` +
      `${p >= THRESHOLD ? 'high-priority model candidate' : 'not flagged by the model'}.${truth} The score is not a probability and does not confirm a planet.`;
  } catch (e) {
    $('result').textContent = 'Could not run the model: ' + e.message;
  }
}

$('star').onchange = show;
$('file').onchange = async e => e.target.files[0] && load(await e.target.files[0].text());
$('demo').onclick = async () => {
  const r = await fetch('examples.csv');
  if (r.ok) load(await r.text()); else $('result').textContent = 'examples.csv not found.';
};
