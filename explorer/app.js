// UI for the design-space explorer. All numbers come from engine.js (a checked port of the Python model).
import { simulate, designsFor, DATA } from './engine.js?v=20270101152355';

// ------------------------------------------------------------------ settings
const geo = (a, b, n) => Array.from({ length: n }, (_, i) => +(a * Math.pow(b / a, i / (n - 1))).toPrecision(3));
const KNOBS = [
  { id: 'model', group: 'Workload', label: 'Model', type: 'select', options: DATA.models.map(m => m.name) },
  { id: 'batch', group: 'Workload', label: 'Batch size', type: 'range', values: [1, 2, 4, 8, 16, 32, 64] },
  { id: 'prompt', group: 'Workload', label: 'Prompt tokens', type: 'range', values: [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768] },
  { id: 'output', group: 'Workload', label: 'Output tokens', type: 'range', values: [1, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072] },
  { id: 'wFmt', group: 'Workload', label: 'Weight format', type: 'seg', options: ['bf16', 'int8', 'mxfp4'], names: ['BF16', 'INT8', 'MXFP4'] },
  { id: 'kvFmt', group: 'Workload', label: 'KV-cache format', type: 'seg', options: ['same', 'bf16', 'int8', 'mxfp4'], names: ['Same', 'BF16', 'INT8', 'MXFP4'] },
  { id: 'memBW', group: 'System', label: 'Memory BW (GB/s)', type: 'range', values: [6.4, 12.8, 25.6, 51.2, 102.4, 204.8, 409.6, 819.2, 1638.4, 4096] },
  { id: 'chiplets', group: 'System', label: 'Chiplets', type: 'range', values: [1, 2, 4, 8, 16] },
  { id: 'macsPerChiplet', group: 'System', label: 'MACs per chiplet', type: 'range', values: [16, 32, 64, 128, 256, 512, 1024, 2048, 4096] },
  { id: 'parallel', group: 'System', label: 'Parallelism', type: 'seg', options: ['tp', 'pp'], names: ['Tensor parallel', 'Pipeline'] },
  { id: 'linkBW', group: 'System', label: 'Link BW (GB/s)', type: 'range', values: [0.26, 0.52, 1.04, 2.08, 4.16, 8, 16, 32, 64, 128, 256], src: 'PISTIL measured' },
  { id: 'linkLatNs', group: 'Constants', label: 'Link latency (ns/hop)', type: 'number', step: 10, src: 'PISTIL measured' },
  { id: 'linkPJbit', group: 'Constants', label: 'Link energy (pJ/bit)', type: 'number', step: 0.1, src: 'PISTIL measured' },
  { id: 'dramPJbit', group: 'Constants', label: 'DRAM energy (pJ/bit)', type: 'number', step: 0.1, src: 'PISTIL measured' },
  { id: 'sramKiB', group: 'Constants', label: 'SRAM per chiplet (KiB)', type: 'number', step: 32, src: 'area and leakage only' },
];
const DEFAULTS = { model: 'Llama-3.2-1B', batch: 1, prompt: 512, output: 256, wFmt: 'mxfp4', kvFmt: 'same', memBW: 51.2,
  chiplets: 4, macsPerChiplet: 64, parallel: 'tp', linkBW: 1.04, reconfig: 'fixed', linkLatNs: 130, linkPJbit: 15.8,
  dramPJbit: 8.8, sramKiB: 352 };
const SWEEPABLE = ['memBW', 'macsPerChiplet', 'chiplets', 'batch', 'linkBW', 'prompt', 'output'];

const METRICS = {   // label for LLMs, vlabel for vision encoders and CNNs (per image); llm / img: only for that kind
  throughput: { label: 'Throughput (tok/s)', vlabel: 'Throughput (img/s)', get: r => r.throughput, better: 'high' },
  energy: { label: 'Energy/token (mJ)', vlabel: 'Energy/image (mJ)', get: r => r.energyPerToken_J * 1e3, better: 'low' },
  onchip: { label: 'On-chip energy/token (mJ)', vlabel: 'On-chip energy/image (mJ)', get: r => r.onchipPerToken_J * 1e3, better: 'low' },
  tpot: { label: 'TPOT (ms)', llm: true, get: r => r.tpot_s * 1e3, better: 'low' },
  ttft: { label: 'TTFT (ms)', llm: true, get: r => r.ttft_s * 1e3, better: 'low' },
  request: { label: 'Request latency (s)', llm: true, get: r => r.request_s, better: 'low' },
  latency: { label: 'Latency per batch (ms)', img: true, get: r => r.ttft_s * 1e3, better: 'low' },
  tokj: { label: 'Tokens per joule', vlabel: 'Images per joule', get: r => 1 / r.energyPerToken_J, better: 'high' },
  power: { label: 'Power (W)', get: r => r.power_W, better: 'low' },
  area: { label: 'Area (mm²)', get: r => r.area_mm2, better: 'low' },
  util: { label: 'Utilization (%)', get: r => 100 * r.utilization, better: 'high' },
};
const isLLM = () => DATA.models.find(m => m.name === S.model).kind === 'llm';
const metricList = () => Object.entries(METRICS).filter(([, m]) => isLLM() ? !m.img : !m.llm);
const lab = m => (!isLLM() && m.vlabel) ? m.vlabel : m.label;
const LLM_ONLY = new Set(['prompt', 'output', 'kvFmt']);
const sweepable = () => SWEEPABLE.filter(k => isLLM() || !LLM_ONLY.has(k));
const PARTS = [['datapath', 'Datapath'], ['sram', 'SRAM'], ['dram', 'DRAM'], ['link', 'Links'], ['static', 'Static']];
// Three colour groups (the palette validates only three hues for scatter plots); markers tell designs apart.
const groupOf = d => d.kind === 'reconfig' ? 'reconfig' : d.family === 'os' ? 'os' : 'vmac';
const FAMILY = { os: { name: 'OS arrays', color: 'var(--f-os)' }, vmac: { name: 'VMACs', color: 'var(--f-pistil)' },
                 reconfig: { name: 'Reconfigurable', color: 'var(--f-eqreg)' },
                 eqreg: { name: 'VMAC, OS-equal registers', color: 'var(--f-eqreg)' } };
const SHAPES = ['circle', 'square', 'triangle', 'diamond', 'tridown'];
const member = {};
// Fixed per design (never by rank): OS shade and marker follow the row count, VMACs follow their variant.
const OS_SHAPES = ['circle', 'square', 'triangle', 'diamond', 'tridown', 'plus', 'pentagon'];
const VAR_SHAPE = { PISTIL: 'circle', W2: 'square', W4: 'triangle', W8: 'diamond', V16: 'tridown', V32: 'plus', V64: 'pentagon', V128: 'star',
  HSA: 'circle', VSA4: 'square', VSA8: 'triangle', SISA: 'diamond', LIZTAIL: 'tridown', PLANARIA: 'plus', DYNACORE: 'pentagon',
  SARA: 'star', REDAS: 'hexagon', DESA: 'cross' };
const shapeOf = d => d.family === 'os' ? OS_SHAPES[Math.log2(d.rows)] : VAR_SHAPE[d.id] || 'circle';
const designs = () => designsFor(+S.macsPerChiplet);

// Pareto charts: chart i uses the state keys PK[i] for its x and y metrics; S.nPareto charts are shown (1-4).
const PK = [['scX', 'scY'], ['sc2X', 'sc2Y'], ['sc3X', 'sc3Y'], ['sc4X', 'sc4Y']];
const VIEW_DEFAULTS = { nPareto: 2, scX: 'throughput', scY: 'energy', sc2X: 'area', sc2Y: 'throughput', sc3X: 'tpot', sc3Y: 'onchip', sc4X: 'ttft', sc4Y: 'area', swKnob: 'batch', swMetric: 'throughput', sortKey: 'energy', sortDir: 1 };
let S = { ...DEFAULTS, ...VIEW_DEFAULTS, hidden: [] };
try { if (location.hash.length > 1) S = { ...S, ...JSON.parse(decodeURIComponent(location.hash.slice(1))) }; } catch (e) { /* ignore bad hash */ }
// validate a shared or hand-edited hash: unknown values fall back to defaults, sliders snap to their steps
(function validate() {
  if (!DATA.models.some(m => m.name === S.model)) S.model = DEFAULTS.model;
  for (const k of KNOBS) {
    if (k.type === 'range') {
      const v = +S[k.id];
      S[k.id] = isFinite(v) && v > 0 ? k.values.reduce((b, x) => Math.abs(Math.log(x / v)) < Math.abs(Math.log(b / v)) ? x : b) : DEFAULTS[k.id];
    } else if (k.type === 'seg' && !k.options.includes(S[k.id])) S[k.id] = DEFAULTS[k.id];
    else if (k.type === 'number' && !(isFinite(+S[k.id]) && +S[k.id] >= 0)) S[k.id] = DEFAULTS[k.id];
  }
  S.nPareto = [1, 2, 3, 4].includes(+S.nPareto) ? +S.nPareto : VIEW_DEFAULTS.nPareto;
  for (const key of [...PK.flat(), 'swMetric', 'sortKey']) if (!(S[key] in METRICS) && !['design', 'shape', 'comm', 'prefill'].includes(S[key])) S[key] = VIEW_DEFAULTS[key];
  if (!SWEEPABLE.includes(S.swKnob)) S.swKnob = VIEW_DEFAULTS.swKnob;
  if (!Array.isArray(S.hidden)) S.hidden = [];
  if (!Array.isArray(S.hiddenGroups)) S.hiddenGroups = [];
  S.sortDir = S.sortDir === -1 ? -1 : 1;
})();

// ------------------------------------------------------------------ helpers
const $ = id => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function fmt(v) {
  if (!isFinite(v)) return '–';
  const a = Math.abs(v);
  if (a >= 1000) return Math.round(v).toLocaleString();
  if (a >= 100) return v.toFixed(0);
  if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  return v.toPrecision(2);
}
function symbol(shape, x, y, r, attrs, parent) {
  let d;
  if (shape === 'circle') return el('circle', { cx: x, cy: y, r, ...attrs }, parent);
  if (shape === 'square') d = `M${x - r * .88},${y - r * .88}h${r * 1.76}v${r * 1.76}h${-r * 1.76}z`;
  if (shape === 'triangle') d = `M${x},${y - r * 1.15}L${x + r * 1.05},${y + r * .75}L${x - r * 1.05},${y + r * .75}z`;
  if (shape === 'tridown') d = `M${x},${y + r * 1.15}L${x + r * 1.05},${y - r * .75}L${x - r * 1.05},${y - r * .75}z`;
  if (shape === 'plus') d = `M${x - r * .35},${y - r * 1.1}h${r * .7}v${r * .75}h${r * .75}v${r * .7}h${-r * .75}v${r * .75}h${-r * .7}v${-r * .75}h${-r * .75}v${-r * .7}h${r * .75}z`;
  if (shape === 'pentagon') d = 'M' + [0, 1, 2, 3, 4].map(i => { const a = -Math.PI / 2 + i * 2 * Math.PI / 5; return `${x + r * 1.15 * Math.cos(a)},${y + r * 1.15 * Math.sin(a)}`; }).join('L') + 'z';
  if (shape === 'star') d = 'M' + Array.from({ length: 10 }, (_, i) => { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? r * .55 : r * 1.3; return `${x + q * Math.cos(a)},${y + q * Math.sin(a)}`; }).join('L') + 'z';
  if (shape === 'hexagon') d = 'M' + Array.from({ length: 6 }, (_, i) => { const a = i * Math.PI / 3; return `${x + r * 1.1 * Math.cos(a)},${y + r * 1.1 * Math.sin(a)}`; }).join('L') + 'z';
  if (shape === 'cross') d = `M${x - r},${y - r * .55}L${x - r * .55},${y - r}L${x},${y - r * .45}L${x + r * .55},${y - r}L${x + r},${y - r * .55}L${x + r * .45},${y}L${x + r},${y + r * .55}L${x + r * .55},${y + r}L${x},${y + r * .45}L${x - r * .55},${y + r}L${x - r},${y + r * .55}L${x - r * .45},${y}z`;
  if (shape === 'diamond') d = `M${x},${y - r * 1.2}L${x + r * 1.2},${y}L${x},${y + r * 1.2}L${x - r * 1.2},${y}z`;
  return el('path', { d, ...attrs }, parent);
}
const colorOf = d => d.family === 'os' ? `var(--os-${Math.min(Math.log2(d.rows), 4) + 1})` : FAMILY[groupOf(d)].color;
function ticks(lo, hi, n = 5) {
  const span = hi - lo, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(s => s * mag).find(s => span / s <= n) || 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) out.push(+v.toPrecision(10));
  let d = 0;
  while (d < 6 && Math.abs(Math.round(step * 10 ** d) - step * 10 ** d) > 1e-6) d++;
  out.fmt = v => v.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
  return out;
}
const tip = $('tip');
function showTip(html, ev) {
  tip.innerHTML = html; tip.style.display = 'block';
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
  if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
  tip.style.left = x + 'px'; tip.style.top = y + 'px';
}
const hideTip = () => { tip.style.display = 'none'; };
function tipFor(r) {
  const rows = metricList().map(([, m]) => `<tr><td>${lab(m)}</td><td>${fmt(m.get(r))}</td></tr>`).join('');
  return `<b>${r.design.label}</b><br><span style="color:var(--fg-2)">${r.shape} per chiplet${r.design.energyFrom ? ` · energy per MAC from ${r.design.energyFrom}` : ''}</span><table>${rows}</table>`;
}
function params(over = {}) {
  const p = { ...S, ...over };
  return { model: p.model, wFmt: p.wFmt, kvFmt: p.kvFmt, memBW: +p.memBW, chiplets: +p.chiplets, macsPerChiplet: +p.macsPerChiplet,
    linkBW: +p.linkBW, linkLatNs: +p.linkLatNs, linkPJbit: +p.linkPJbit, dramPJbit: +p.dramPJbit, batch: +p.batch,
    prompt: +p.prompt, output: +p.output, parallel: p.parallel, sramKiB: +p.sramKiB };
}
let nLayers = 16;
const isHidden = d => S.hidden.includes(d.id) || (S.hiddenGroups || []).includes(groupOf(d));
const visible = r => !r.invalid && !isHidden(r.design);

// ------------------------------------------------------------------ controls
function buildControls() {
  const box = $('controls'); box.innerHTML = '';
  const rb = document.createElement('button'); rb.id = 'reset'; rb.textContent = 'Reset to PISTIL';
  rb.title = 'PISTIL hardware: 4 chiplets × 64 MACs, 51.2 GB/s, measured link and DRAM constants';
  rb.onclick = reset; box.appendChild(rb);
  // Reconfigurable designs on/off (same state as clicking the legend group; not touched by Reset)
  { const w = document.createElement('div'); w.className = 'knob';
    w.innerHTML = '<label><span>Reconfigurable designs</span></label>';
    const g = document.createElement('div'); g.className = 'seg';
    const off = (S.hiddenGroups || []).includes('reconfig');
    for (const [name, hide] of [['Shown', false], ['Hidden', true]]) {
      const b = document.createElement('button'); b.textContent = name;
      if (off === hide) b.classList.add('on');
      b.onclick = () => {
        const hg = (S.hiddenGroups || []).filter(x => x !== 'reconfig');
        S.hiddenGroups = hide ? [...hg, 'reconfig'] : hg;
        if (!hide) S.hidden = S.hidden.filter(id => !designs().some(d => d.id === id && groupOf(d) === 'reconfig'));
        buildControls(); buildLegend(); render();
      };
      g.appendChild(b);
    }
    w.appendChild(g); box.appendChild(w); }
  let group = null;
  for (const k of KNOBS) {
    if (!isLLM() && LLM_ONLY.has(k.id)) continue;
    if (k.group !== group) { group = k.group; const h = document.createElement('h2'); h.textContent = group; box.appendChild(h); }
    const w = document.createElement('div'); w.className = 'knob';
    const lab = document.createElement('label');
    const name = k.id === 'batch' && !isLLM() ? 'Batch size (images)' : k.label;
    lab.innerHTML = `<span>${name}</span><span class="val" id="v-${k.id}"></span>`;
    w.appendChild(lab);
    if (k.type === 'select') {
      const s = document.createElement('select');
      if (k.id === 'model') {
        for (const [kind, title] of [['llm', 'Language models'], ['vision', 'Vision encoders'], ['cnn', 'CNNs']]) {
          const g = document.createElement('optgroup'); g.label = title;
          for (const m of DATA.models.filter(x => x.kind === kind)) g.appendChild(new Option(m.name, m.name));
          s.appendChild(g);
        }
      } else for (const o of k.options) s.add(new Option(o, o));
      s.value = S[k.id]; s.onchange = () => set(k.id, s.value);
      w.appendChild(s);
    } else if (k.type === 'range') {
      const r = document.createElement('input'); r.type = 'range'; r.min = 0; r.max = k.values.length - 1; r.step = 1;
      let i = k.values.indexOf(+S[k.id]);
      if (i < 0) { i = 0; k.values.forEach((v, j) => { if (Math.abs(Math.log(v / S[k.id])) < Math.abs(Math.log(k.values[i] / S[k.id]))) i = j; }); }
      r.value = i; r.oninput = () => set(k.id, k.values[+r.value]);
      r.setAttribute('aria-label', k.label);
      w.appendChild(r);
    } else if (k.type === 'seg') {
      const g = document.createElement('div'); g.className = 'seg';
      k.options.forEach((o, i) => {
        const b = document.createElement('button'); b.textContent = k.names[i];
        if (S[k.id] === o) b.classList.add('on');
        if (k.disabled && k.disabled.includes(o)) { b.disabled = true; b.title = 'Not modeled yet'; }
        b.onclick = () => set(k.id, o);
        g.appendChild(b);
      });
      w.appendChild(g);
    } else {
      const n = document.createElement('input'); n.type = 'number'; n.step = k.step; n.min = 0; n.value = S[k.id];
      n.onchange = () => { const v = parseFloat(n.value); if (isFinite(v) && v >= 0) set(k.id, v); };
      n.setAttribute('aria-label', k.label);
      w.appendChild(n);
    }
    if (k.src) { const s = document.createElement('div'); s.className = 'src'; s.textContent = k.src; w.appendChild(s); }
    box.appendChild(w);
  }
  updateVals();
}
function updateVals() {
  for (const k of KNOBS) {
    const v = $('v-' + k.id); if (!v) continue;
    v.textContent = k.type === 'range' ? (+S[k.id]).toLocaleString() : '';
  }
  const tot = S.chiplets * S.macsPerChiplet;
  $('v-macsPerChiplet').textContent = `${S.macsPerChiplet} (${tot.toLocaleString()} total)`;
  $('v-memBW').textContent = `${S.memBW} (${+(S.memBW / S.chiplets).toPrecision(3)}/chiplet)`;
}
function set(id, v) {
  S[id] = v;
  if (id === 'model') { syncViewForKind(); buildControls(); }
  else if (['wFmt', 'kvFmt', 'parallel', 'reconfig'].includes(id)) buildControls(); else updateVals();
  if (id === 'macsPerChiplet') buildLegend();
  render();
}

// ------------------------------------------------------------------ legend (also the design filter)
function buildLegend() {
  const box = $('legend'); box.innerHTML = '';
  const all = designs();
  for (const g of ['os', 'vmac', 'reconfig']) {
    const members = all.filter(d => groupOf(d) === g);
    if (!members.length) continue;
    const f = document.createElement('span'); f.className = 'fam'; f.textContent = FAMILY[g].name;
    f.style.cursor = 'pointer'; f.title = 'Click to hide or show the whole group';
    f.onclick = () => {      // hides the group at every MAC count, including designs that only exist at other sizes
      const hg = S.hiddenGroups || [], ids = members.map(d => d.id), off = hg.includes(g) || ids.every(id => S.hidden.includes(id));
      S.hiddenGroups = off ? hg.filter(x => x !== g) : [...hg, g];
      if (off) S.hidden = S.hidden.filter(id => !ids.includes(id));
      buildControls(); buildLegend(); render();
    };
    box.appendChild(f);
    for (const d of members) {
      const it = document.createElement('span'); it.className = 'item' + (isHidden(d) ? ' off' : '');
      it.setAttribute('role', 'button'); it.title = 'Click to hide or show';
      const sv = el('svg', { width: 14, height: 14, viewBox: '0 0 14 14' });
      symbol(shapeOf(d), 7, 7, 4.6, { fill: colorOf(d) }, sv);
      it.appendChild(sv);
      it.appendChild(document.createTextNode(d.label));
      it.onclick = () => {
        if ((S.hiddenGroups || []).includes(g)) {   // un-hiding one member of a hidden group: show only that one
          S.hiddenGroups = S.hiddenGroups.filter(x => x !== g);
          S.hidden = [...new Set([...S.hidden, ...members.filter(m => m.id !== d.id).map(m => m.id)])];
        } else S.hidden = S.hidden.includes(d.id) ? S.hidden.filter(x => x !== d.id) : [...S.hidden, d.id];
        buildLegend(); render();
      };
      box.appendChild(it);
    }
  }
}

// ------------------------------------------------------------------ charts
function frame(container, height, m = { l: 64, r: 20, t: 12, b: 44 }) {
  container.innerHTML = '';
  const W = Math.max(320, container.clientWidth);
  const svg = el('svg', { width: W, height, role: 'img' }, container);
  return { svg, W, H: height, m, iw: W - m.l - m.r, ih: height - m.t - m.b };
}
function axes(f, xs, ys, xl, yl, xFmt = fmt) {
  const g = el('g', { class: 'grid' }, f.svg);
  for (const t of ys.ticks) {
    const y = ys.map(t);
    el('line', { x1: f.m.l, x2: f.m.l + f.iw, y1: y, y2: y }, g);
    el('text', { x: f.m.l - 8, y: y + 4, 'text-anchor': 'end' }, f.svg).textContent = ys.ticks.fmt ? ys.ticks.fmt(t) : fmt(t);
  }
  for (const t of xs.ticks) {
    const x = xs.map(t);
    el('text', { x, y: f.m.t + f.ih + 16, 'text-anchor': 'middle' }, f.svg).textContent = xFmt === fmt && xs.ticks.fmt ? xs.ticks.fmt(t) : xFmt(t);
  }
  el('line', { x1: f.m.l, x2: f.m.l + f.iw, y1: f.m.t + f.ih, y2: f.m.t + f.ih, class: 'axis' }, f.svg);
  el('text', { x: f.m.l + f.iw / 2, y: f.H - 6, 'text-anchor': 'middle', class: 'title' }, f.svg).textContent = xl;
  el('text', { x: 14, y: f.m.t + f.ih / 2, 'text-anchor': 'middle', class: 'title', transform: `rotate(-90 14 ${f.m.t + f.ih / 2})` }, f.svg).textContent = yl;
}
function linScale(vals, a, b, zero = false) {
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (zero) lo = Math.min(0, lo);
  const mid = (lo + hi) / 2, minSpan = 0.05 * Math.max(Math.abs(lo), Math.abs(hi)) || 1;
  if (hi - lo < minSpan) { lo = zero ? Math.min(0, mid - minSpan / 2) : mid - minSpan / 2; hi = mid + minSpan / 2; }   // near-equal values stay near-equal
  const pad = (hi - lo) * 0.08; if (!zero || lo < 0) lo -= pad; hi += pad;
  let t = ticks(lo, hi);
  const step = t.length > 1 ? t[1] - t[0] : 0;
  if (step && t[t.length - 1] < hi) { const f2 = t.fmt; t = [...t, +(t[t.length - 1] + step).toPrecision(10)]; t.fmt = f2; }   // a labelled tick above the top point
  lo = Math.min(lo, t[0]); hi = Math.max(hi, t[t.length - 1]);
  return { ticks: t, map: v => a + (v - lo) / (hi - lo) * (b - a) };
}
function logScale(vals, a, b) {
  const lo = Math.log(Math.min(...vals)), hi = Math.log(Math.max(...vals));
  return { ticks: vals, map: v => a + (Math.log(v) - lo) / ((hi - lo) || 1) * (b - a) };
}

// Exact-tie grouping (Jan 1, 2027): designs within TIE (relative) of each other on every plotted value share one
// marker / line with a "+N" badge; hovering lists all of them. OS arrays first, so the representative is stable.
const TIE = 0.005;
const near = (a, b) => Math.abs(a - b) <= TIE * Math.max(Math.abs(a), Math.abs(b), 1e-12);
const PRIO = { os: 0, vmac: 1, reconfig: 2 };
function badge(parent, x, y, n) {
  const g = el('g', {}, parent);
  const t = el('text', { x, y: y + 3.5, 'text-anchor': 'middle', style: 'font-size:10px;font-weight:600;fill:var(--fg)' }, g);
  t.textContent = `+${n}`;
  const w = t.getComputedTextLength() + 8;
  g.insertBefore(el('rect', { x: x - w / 2, y: y - 7, width: w, height: 14, rx: 7, fill: 'var(--surface)', stroke: 'var(--fg-3)', 'stroke-width': 1 }), t);
  return g;
}

function drawScatter(res, box = 'scatter', title = 'sc-title', kx = 'scX', ky = 'scY') {
  const f = frame($(box), 380, { l: 70, r: 24, t: 14, b: 46 });
  const mx = METRICS[S[kx]], my = METRICS[S[ky]];
  const raw = res.filter(visible).map(r => ({ r, x: mx.get(r), y: my.get(r) }))
    .sort((a, b) => PRIO[groupOf(a.r.design)] - PRIO[groupOf(b.r.design)]);
  const pts = [];                                  // tie groups; each keeps its members
  for (const p of raw) {
    const g = pts.find(q => near(q.x, p.x) && near(q.y, p.y));
    if (g) g.members.push(p); else pts.push({ ...p, members: [p] });
  }
  $(title).textContent = `${lab(my).replace(/ \(.*/, '')} vs ${lab(mx).replace(/ \(.*/, '')}`;
  if (!pts.length) { el('text', { x: f.W / 2, y: 180, 'text-anchor': 'middle' }, f.svg).textContent = 'No designs shown: turn some on in the legend.'; return; }
  const xs = linScale(pts.map(p => p.x), f.m.l, f.m.l + f.iw), ys = linScale(pts.map(p => p.y), f.m.t + f.ih, f.m.t);
  axes(f, xs, ys, lab(mx), lab(my));
  // Pareto front: better in both directions
  const bx = mx.better === 'high' ? 1 : -1, by = my.better === 'high' ? 1 : -1;
  // near-ties (< 0.1%) count as equal, so numerically identical designs don't both look optimal
  const ge = (a, b, s) => s * (a - b) >= -1e-3 * Math.abs(b), gt = (a, b, s) => s * (a - b) > 1e-3 * Math.abs(b);
  const front = pts.filter(p => !pts.some(q => q !== p && ge(q.x, p.x, bx) && ge(q.y, p.y, by) && (gt(q.x, p.x, bx) || gt(q.y, p.y, by))));
  front.sort((a, b) => a.x - b.x);
  if (front.length > 1) el('polyline', { points: front.map(p => `${xs.map(p.x)},${ys.map(p.y)}`).join(' '), fill: 'none', stroke: 'var(--fg-3)', 'stroke-width': 1.5, 'stroke-dasharray': '4 3' }, f.svg);
  for (const p of pts) {
    const on = front.includes(p);
    const g = el('g', { style: 'cursor:default' }, f.svg);
    symbol(shapeOf(p.r.design), xs.map(p.x), ys.map(p.y), on ? 7 : 6, { fill: colorOf(p.r.design), stroke: on ? 'var(--fg)' : 'var(--surface)', 'stroke-width': 2 }, g);
    if (p.members.length > 1) badge(g, xs.map(p.x) + 14, ys.map(p.y) - 11, p.members.length - 1);
    el('circle', { cx: xs.map(p.x), cy: ys.map(p.y), r: 14, fill: 'transparent' }, g);
    const html = p.members.length === 1 ? tipFor(p.r)
      : `<b>${p.members.length} designs tied (within ${TIE * 100}%)</b><table><tr><td></td><td>${lab(mx).replace(/ \(.*/, '')}</td><td>${lab(my).replace(/ \(.*/, '')}</td></tr>`
        + p.members.map(m => `<tr><td><span class="sw" style="background:${colorOf(m.r.design)}"></span>${m.r.design.label}</td><td>${fmt(m.x)}</td><td>${fmt(m.y)}</td></tr>`).join('') + '</table>';
    g.addEventListener('mousemove', ev => showTip(html, ev)); g.addEventListener('mouseleave', hideTip);
  }
  // direct labels: up to 3 Pareto points (the two ends first); each tries four positions and is skipped
  // if every position overlaps another label, a point, or leaves the plot area
  const pick = front.length <= 3 ? front : [front[0], front[front.length - 1], front[Math.floor(front.length / 2)]];
  const boxes = pts.flatMap(p => [{ x0: xs.map(p.x) - 7, x1: xs.map(p.x) + 7, y0: ys.map(p.y) - 7, y1: ys.map(p.y) + 7 }]
    .concat(p.members.length > 1 ? [{ x0: xs.map(p.x) + 4, x1: xs.map(p.x) + 26, y0: ys.map(p.y) - 18, y1: ys.map(p.y) - 4 }] : []));
  const hit = b => boxes.some(q => b.x0 < q.x1 && b.x1 > q.x0 && b.y0 < q.y1 && b.y1 > q.y0);
  for (const p of pick) {
    const x = xs.map(p.x), y = ys.map(p.y);
    const t = el('text', { class: 'lab' }, f.svg); t.textContent = p.r.design.label + (p.members.length > 1 ? ` +${p.members.length - 1} tied` : '');
    const w = t.getComputedTextLength(), h = 13;
    const cand = [[x + 10, y - 10, 'start'], [x - 10, y - 10, 'end'], [x + 10, y + 16, 'start'], [x - 10, y + 16, 'end']];
    let ok = null;
    for (const [tx, ty, an] of cand) {
      const b = { x0: an === 'start' ? tx : tx - w, x1: an === 'start' ? tx + w : tx, y0: ty - h + 2, y1: ty + 2 };
      if (b.x0 < f.m.l || b.x1 > f.m.l + f.iw || b.y0 < f.m.t || b.y1 > f.m.t + f.ih || hit(b)) continue;
      ok = { tx, ty, an, b }; break;
    }
    if (!ok) { t.remove(); continue; }
    t.setAttribute('x', ok.tx); t.setAttribute('y', ok.ty); t.setAttribute('text-anchor', ok.an);
    boxes.push(ok.b);
  }
}

function drawSweep() {
  const kn = KNOBS.find(k => k.id === S.swKnob), met = METRICS[S.swMetric];
  $('sw-title').textContent = `${lab(met).replace(/ \(.*/, '')} vs ${kn.label.replace(/ \(.*/, '')}`;
  const vals = kn.values;
  const series = {};
  const current = new Set(designs().map(d => d.id));   // the legend's designs only (MAC sweeps change the set)
  for (const v of vals) for (const r of simulate(params({ [S.swKnob]: v }))) {
    if (!visible(r) || !current.has(r.id)) continue;
    (series[r.id] = series[r.id] || { d: r.design, pts: [] }).pts.push({ v, y: met.get(r), r });
  }
  const f = frame($('sweep'), 360, { l: 70, r: 24, t: 14, b: 46 });
  const all = Object.values(series).flatMap(s => s.pts.map(p => p.y));
  if (!all.length) return;
  const xs = logScale(vals, f.m.l, f.m.l + f.iw), ys = linScale(all, f.m.t + f.ih, f.m.t, true);
  axes(f, xs, ys, kn.label, lab(met), v => (Number.isInteger(v / 1024) && v >= 1024) ? `${v / 1024}K` : v.toLocaleString());
  const cur = +S[S.swKnob];
  if (cur >= vals[0] && cur <= vals[vals.length - 1]) el('line', { x1: xs.map(cur), x2: xs.map(cur), y1: f.m.t, y2: f.m.t + f.ih, stroke: 'var(--fg-3)', 'stroke-width': 1, 'stroke-dasharray': '2 3' }, f.svg);
  const layer = el('g', {}, f.svg);
  const same = (a, b) => a.pts.length === b.pts.length && a.pts.every((p, i) => p.v === b.pts[i].v && near(p.y, b.pts[i].y));
  const lines = [];                                 // series that coincide at every x share one line
  for (const s of Object.values(series).sort((a, b) => PRIO[groupOf(a.d)] - PRIO[groupOf(b.d)])) {
    const g = lines.find(l => same(l, s));
    if (g) g.members.push(s); else lines.push({ ...s, members: [s] });
  }
  const placedBadges = [];
  for (const s of lines.slice().reverse()) {        // OS drawn last = on top
    const g = el('g', {}, layer);
    el('polyline', { points: s.pts.map(p => `${xs.map(p.v)},${ys.map(p.y)}`).join(' '), fill: 'none', stroke: colorOf(s.d), 'stroke-width': 2, 'stroke-linejoin': 'round' }, g);
    for (const p of s.pts) symbol(shapeOf(s.d), xs.map(p.v), ys.map(p.y), 4.2, { fill: colorOf(s.d), stroke: 'var(--surface)', 'stroke-width': 1.5 }, g);
    if (s.members.length > 1) {                     // badge near the line end; steps left until it doesn't overlap another
      const last = s.pts[s.pts.length - 1];
      let bx = xs.map(last.v) - 14; const by = ys.map(last.y) - 12;
      while (placedBadges.some(q => Math.abs(q.x - bx) < 26 && Math.abs(q.y - by) < 15)) bx -= 28;
      const bg = badge(g, bx, by, s.members.length - 1);
      placedBadges.push({ x: bx, y: by, el: bg });
      const names = s.members.map(m => `<tr><td><span class="sw" style="background:${colorOf(m.d)}"></span>${m.d.label}</td></tr>`).join('');
      bg.style.cursor = 'default';
      bg.addEventListener('mousemove', ev => showTip(`<b>${s.members.length} designs share this line (within ${TIE * 100}% at every point)</b><table>${names}</table>`, ev));
      bg.addEventListener('mouseleave', hideTip);
    }
  }
  // crosshair
  const hair = el('line', { y1: f.m.t, y2: f.m.t + f.ih, stroke: 'var(--fg-2)', 'stroke-width': 1, visibility: 'hidden' }, f.svg);
  const hit = el('rect', { x: f.m.l, y: f.m.t, width: f.iw, height: f.ih, fill: 'transparent' }, f.svg);
  hit.addEventListener('mousemove', ev => {
    const bx = f.svg.getBoundingClientRect().left, x = ev.clientX - bx;
    let i = 0; vals.forEach((v, j) => { if (Math.abs(xs.map(v) - x) < Math.abs(xs.map(vals[i]) - x)) i = j; });
    hair.setAttribute('x1', xs.map(vals[i])); hair.setAttribute('x2', xs.map(vals[i])); hair.setAttribute('visibility', 'visible');
    const rows = Object.values(series).map(s => s.pts.find(p => p.v === vals[i])).filter(Boolean)
      .sort((a, b) => (met.better === 'high' ? b.y - a.y : a.y - b.y))
      .map(p => `<tr><td><span class="sw" style="background:${colorOf(p.r.design)}"></span>${p.r.design.label}</td><td>${fmt(p.y)}</td></tr>`).join('');
    showTip(`<b>${kn.label}: ${vals[i].toLocaleString()}</b><table>${rows}</table>`, ev);
  });
  hit.addEventListener('mouseleave', () => { hair.setAttribute('visibility', 'hidden'); hideTip(); });
  for (const b of placedBadges) f.svg.appendChild(b.el);   // badges above the crosshair hit area so they can be hovered
}

function drawBars(res) {
  const rows = res.filter(visible);
  const narrow = $('bars').clientWidth < 760, L = narrow ? 150 : 310;
  const rowH = 26, f = frame($('bars'), rows.length * rowH + 64, { l: L, r: 56, t: 30, b: 34 });
  if (!rows.length) return;
  const tot = r => PARTS.reduce((s, [k]) => s + r.breakdown_J[k] * 1e3, 0);
  const xs = linScale(rows.map(tot), f.m.l, f.m.l + f.iw, true);
  // legend for the parts
  let lx = f.m.l;
  for (const [k, name] of PARTS) {
    el('rect', { x: lx, y: 6, width: 10, height: 10, rx: 2, fill: `var(--p-${k})` }, f.svg);
    const t = el('text', { x: lx + 14, y: 15 }, f.svg); t.textContent = name;
    lx += 28 + t.getComputedTextLength();
  }
  for (const t of xs.ticks) {
    el('line', { x1: xs.map(t), x2: xs.map(t), y1: f.m.t, y2: f.m.t + f.ih, stroke: 'var(--grid)' }, f.svg);
    el('text', { x: xs.map(t), y: f.m.t + f.ih + 14, 'text-anchor': 'middle' }, f.svg).textContent = xs.ticks.fmt(t);
  }
  el('text', { x: f.m.l + f.iw / 2, y: f.H - 4, 'text-anchor': 'middle', class: 'title' }, f.svg).textContent = isLLM() ? 'Energy/token (mJ)' : 'Energy/image (mJ)';
  rows.forEach((r, i) => {
    const y = f.m.t + i * rowH + 4, h = rowH - 8;
    symbol(shapeOf(r.design), f.m.l - L + 12, y + h / 2, 4.5, { fill: colorOf(r.design) }, f.svg);
    const tl = el('text', { x: f.m.l - L + 22, y: y + h / 2 + 4, class: 'lab' }, f.svg); tl.textContent = r.design.label;
    while (tl.getComputedTextLength() > L - 30 && tl.textContent.length > 4) tl.textContent = tl.textContent.slice(0, -2) + '…';
    let x0 = xs.map(0);
    for (const [k, name] of PARTS) {
      const v = r.breakdown_J[k] * 1e3, w = xs.map(v) - xs.map(0);
      if (w <= 0.3) continue;
      const seg = el('rect', { x: x0, y, width: Math.max(0.5, w - 2), height: h, fill: `var(--p-${k})`, rx: 0 }, f.svg);
      seg.addEventListener('mousemove', ev => showTip(`<b>${r.design.label}</b><br>${name}: ${fmt(v)} mJ/${isLLM() ? 'token' : 'image'} (${(100 * v / tot(r)).toFixed(0)}%)`, ev));
      seg.addEventListener('mouseleave', hideTip);
      x0 += w;
    }
    el('text', { x: x0 + 6, y: y + h / 2 + 4, class: 'lab' }, f.svg).textContent = fmt(tot(r));
  });
}

function drawTable(res) {
  const cols = [['design', 'Design'], ['shape', 'Shape'], ...metricList().map(([k, m]) => [k, lab(m)]), ['comm', 'Link time (%)'], ...(isLLM() ? [['prefill', 'Prefill time (%)']] : [])];
  const val = (r, k) => k === 'design' ? r.design.label : k === 'shape' ? r.shape : k === 'comm' ? 100 * r.commShare : k === 'prefill' ? 100 * r.prefillShare : METRICS[k].get(r);
  const rows = res.filter(r => !r.invalid).slice().sort((a, b) => {
    const x = val(a, S.sortKey), y = val(b, S.sortKey);
    return (typeof x === 'string' ? x.localeCompare(y, undefined, { numeric: true }) : x - y) * S.sortDir;
  });
  const t = document.createElement('table'); t.className = 'data';
  const hr = t.insertRow();
  for (const [k, name] of cols) {
    const th = document.createElement('th'); th.textContent = name + (k === S.sortKey ? (S.sortDir > 0 ? ' ▴' : ' ▾') : '');
    th.onclick = () => { S.sortDir = S.sortKey === k ? -S.sortDir : (METRICS[k] && METRICS[k].better === 'high' ? -1 : 1); S.sortKey = k; render(); };
    hr.appendChild(th);
  }
  for (const r of rows) {
    const tr = t.insertRow();
    for (const [k] of cols) { const td = tr.insertCell(); const v = val(r, k); td.textContent = typeof v === 'string' ? v : fmt(v); }
    if (S.hidden.includes(r.id)) tr.style.opacity = .45;
  }
  $('table').innerHTML = ''; $('table').appendChild(t);
}


function drawWarnings(res) {
  const w = [];
  const inv = res.filter(r => r.invalid);
  if (inv.length) w.push(`Hidden (too few MACs): ${inv.map(r => r.design.label).join(', ')}`);
  const idle = Math.max(...res.filter(r => !r.invalid).map(r => r.idleChiplets));
  if (S.chiplets > 1 && S.parallel === 'tp' && idle > 0.01) w.push(`${(100 * idle).toFixed(0)}% of chiplets idle during attention`);
  if (S.chiplets > 1 && S.parallel === 'pp') w.push(`${S.chiplets * S.batch} ${isLLM() ? 'sequences' : 'images'} in flight`);
  if (S.parallel === 'pp' && S.chiplets > nLayers) w.push('Some pipeline stages are empty');
  $('warns').innerHTML = w.map(x => `<div class="warn">${x}</div>`).join('');
}

function drawNotes() {
  $('notes').innerHTML = `<h3 style="color:var(--fg);margin:0 0 6px;font-size:15px">Model</h3><ul>
  <li>Latency: JS port of latency_model.py (matches Python to 4×10⁻⁶); perfect tiling; every GEMM of prefill and decode; attention fused (scores stay on chip).</li>
  <li>Decode at mean context (prompt + output/2); prefill in ${DATA.chunk}-token chunks.</li>
  <li>Energy: N16 synthesis per design, measured at 256 MACs/chiplet and scaled per MAC; multiplier energy follows each GEMM's operand format (attention in prefill is BF16 × BF16, decode attention uses the KV format); idle PEs gated; 25 °C leakage; no wires. ResNet-50 DRAM traffic counts the im2col-expanded input (overstated).</li>
  <li>Vision encoders (Qwen3.5 ViTs, Gemma 3 SigLIP at 896 px) and ResNet-50: one pass per batch of images, BF16 activations; metrics per image. ResNet-50 tensor parallel splits each conv by output channels and all-gathers its output.</li>
  <li>Tensor parallel: 2 ring all-reduces per layer, attention split by heads or sequence. Pipeline: layers split, LM head on last stage. Link time not overlapped.</li>
  <li>Reconfigurable designs (HSA, VMAC + OS split, SISA, LizTail, Planaria, DynaCore, SARA, ReDas, DESA): each GEMM runs on the fastest of the design's runtime configurations; structures scale with MACs per chiplet (at 256 they match the paper grids). Energy per MAC from each design's 256-MAC synthesis.</li>
  <li>Designs scale with MACs per chiplet: OS arrays R×C for R = 1 … √MACs (rows above 16 use the 16-row array's energy per MAC); PISTIL's 8-lane VMAC and weight buffers; VMACs with 16–128 lanes per unit (synthesized dot units).</li>
  <li>Defaults: PISTIL (4 × 64 MACs, 51.2 GB/s, measured link and DRAM energy).</li>
  <li>Not modeled: DRAM capacity, overlap of link traffic with compute.</li></ul>`;
}

function render() {
  location.replace('#' + encodeURIComponent(JSON.stringify(S)));
  nLayers = DATA.models.find(m => m.name === S.model).arch.layers;
  const res = simulate(params());
  drawWarnings(res);
  for (let i = 0; i < S.nPareto; i++) drawScatter(res, `scatter-${i}`, `sc-title-${i}`, PK[i][0], PK[i][1]);
  drawSweep(); drawBars(res); drawTable(res);
}

// ------------------------------------------------------------------ wiring
function fillSelect(id, entries, key) {
  const s = $(id); s.innerHTML = '';
  for (const [k, name] of entries) s.add(new Option(name, k));
  s.value = S[key]; s.onchange = () => { S[key] = s.value; render(); };
}
// Keep chart selections valid for the current model kind (e.g. TPOT does not exist for a CNN) and relabel them.
function syncViewForKind() {
  const keys = metricList().map(([k]) => k);
  const swap = k => keys.includes(k) ? k : (k === 'tpot' || k === 'ttft' || k === 'request' ? 'latency' : k === 'latency' ? 'tpot' : 'energy');
  for (const k of PK.flat()) S[k] = swap(S[k]);
  S.swMetric = swap(S.swMetric);
  if (!['design', 'shape', 'comm', 'prefill'].includes(S.sortKey)) S.sortKey = swap(S.sortKey);
  if (!sweepable().includes(S.swKnob)) S.swKnob = 'batch';
  buildScatterCards();
  fillSelect('sw-knob', sweepable().map(k => [k, KNOBS.find(x => x.id === k).label]), 'swKnob');
  fillSelect('sw-metric', metricList().map(([k, m]) => [k, lab(m)]), 'swMetric');
}
function buildScatterCards() {
  const box = $('scatters'); box.innerHTML = '';
  for (let i = 0; i < S.nPareto; i++) {
    const c = document.createElement('div'); c.className = 'card';
    c.innerHTML = `<h3 id="sc-title-${i}"></h3><div class="cap">Ringed = Pareto-optimal</div>
      <div class="row">x <select id="sc-x-${i}"></select> y <select id="sc-y-${i}"></select></div><div id="scatter-${i}"></div>`;
    box.appendChild(c);
    fillSelect(`sc-x-${i}`, metricList().map(([k, m]) => [k, lab(m)]), PK[i][0]);
    fillSelect(`sc-y-${i}`, metricList().map(([k, m]) => [k, lab(m)]), PK[i][1]);
  }
  const n = $('n-pareto'); n.value = String(S.nPareto);
  n.onchange = () => { S.nPareto = +n.value; buildScatterCards(); render(); };
}
syncViewForKind();
function reset() {
  // PISTIL's hardware only (System and Constants groups); workload, chart options and hidden designs stay.
  for (const k of KNOBS) if (k.group === 'System' || k.group === 'Constants') S[k.id] = DEFAULTS[k.id];
  buildControls(); buildLegend(); render();
}
$('copy').onclick = () => navigator.clipboard && navigator.clipboard.writeText(location.href).then(() => { $('copy').textContent = 'Copied'; setTimeout(() => { $('copy').textContent = 'Copy link'; }, 1200); });
const root = document.documentElement;
const dark = () => root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
const syncTheme = () => { $('theme').textContent = dark() ? 'Light' : 'Dark'; };
try { const t = localStorage.getItem('explorer-theme'); if (t) root.dataset.theme = t; } catch (e) { /* storage blocked */ }
$('theme').onclick = () => { root.dataset.theme = dark() ? 'light' : 'dark'; try { localStorage.setItem('explorer-theme', root.dataset.theme); } catch (e) { /* ignore */ } syncTheme(); };
syncTheme();
buildControls(); buildLegend(); drawNotes(); render();
let rt; addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(render, 120); });
