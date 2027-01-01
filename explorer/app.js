// UI for the design-space explorer. All numbers come from engine.js (a checked port of the Python model).
import { simulate, DATA } from './engine.js';

// ------------------------------------------------------------------ settings
const geo = (a, b, n) => Array.from({ length: n }, (_, i) => +(a * Math.pow(b / a, i / (n - 1))).toPrecision(3));
const KNOBS = [
  { id: 'model', group: 'Workload', label: 'Model', type: 'select', options: DATA.models.map(m => m.name) },
  { id: 'batch', group: 'Workload', label: 'Batch size (sequences per pass)', type: 'range', values: [1, 2, 4, 8, 16, 32, 64] },
  { id: 'prompt', group: 'Workload', label: 'Prompt tokens (prefill)', type: 'range', values: [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768] },
  { id: 'output', group: 'Workload', label: 'Generated tokens (decode)', type: 'range', values: [1, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072] },
  { id: 'wFmt', group: 'Workload', label: 'Weight format', type: 'seg', options: ['bf16', 'int8', 'mxfp4'], names: ['BF16', 'INT8', 'MXFP4'] },
  { id: 'kvFmt', group: 'Workload', label: 'KV-cache format', type: 'seg', options: ['same', 'bf16', 'int8', 'mxfp4'], names: ['Same', 'BF16', 'INT8', 'MXFP4'] },
  { id: 'memBW', group: 'System', label: 'Memory bandwidth, total (GB/s)', type: 'range', values: [6.4, 12.8, 25.6, 51.2, 102.4, 204.8, 409.6, 819.2, 1638.4, 4096] },
  { id: 'chiplets', group: 'System', label: 'Chiplets', type: 'range', values: [1, 2, 4, 8, 16] },
  { id: 'macsPerChiplet', group: 'System', label: 'MACs per chiplet', type: 'range', values: [16, 32, 64, 128, 256, 512, 1024, 2048, 4096] },
  { id: 'parallel', group: 'System', label: 'Split across chiplets', type: 'seg', options: ['tp', 'pp'], names: ['Tensor parallel', 'Pipeline'] },
  { id: 'linkBW', group: 'System', label: 'Chiplet-to-chiplet bandwidth, per link (GB/s)', type: 'range', values: [0.26, 0.52, 1.04, 2.08, 4.16, 8, 16, 32, 64, 128, 256], src: 'PISTIL measured 1.3 B/cycle = 1.04 GB/s' },
  { id: 'reconfig', group: 'System', label: 'Reconfigurability', type: 'seg', options: ['fixed', 'later'], names: ['Fixed designs', 'Reconfigurable (later)'], disabled: ['later'] },
  { id: 'linkLatNs', group: 'Energy and link constants', label: 'Link latency per hop (ns)', type: 'number', step: 10, src: 'PISTIL measured 104 cycles' },
  { id: 'linkPJbit', group: 'Energy and link constants', label: 'Link energy (pJ/bit)', type: 'number', step: 0.1, src: 'PISTIL measured, die-to-die link' },
  { id: 'dramPJbit', group: 'Energy and link constants', label: 'DRAM energy (pJ/bit)', type: 'number', step: 0.1, src: 'PISTIL measured RPC-DRAM read (Python model: 4.0)' },
  { id: 'sramKiB', group: 'Energy and link constants', label: 'SRAM per chiplet (KiB)', type: 'number', step: 32, src: 'area and leakage only; traffic assumes perfect tiling' },
];
const DEFAULTS = { model: 'Llama-3.2-1B', batch: 1, prompt: 512, output: 256, wFmt: 'mxfp4', kvFmt: 'same', memBW: 51.2,
  chiplets: 4, macsPerChiplet: 64, parallel: 'tp', linkBW: 1.04, reconfig: 'fixed', linkLatNs: 130, linkPJbit: 15.8,
  dramPJbit: 8.8, sramKiB: 352 };
const SWEEPABLE = ['memBW', 'macsPerChiplet', 'chiplets', 'batch', 'linkBW', 'prompt', 'output'];

const METRICS = {
  throughput: { label: 'Throughput (generated tokens/s)', get: r => r.throughput, better: 'high' },
  energy: { label: 'Energy per generated token (mJ)', get: r => r.energyPerToken_J * 1e3, better: 'low' },
  onchip: { label: 'On-chip energy per token (mJ)', get: r => r.onchipPerToken_J * 1e3, better: 'low' },
  tpot: { label: 'Time per output token (ms)', get: r => r.tpot_s * 1e3, better: 'low' },
  ttft: { label: 'Time to first token (ms)', get: r => r.ttft_s * 1e3, better: 'low' },
  request: { label: 'Request latency (s)', get: r => r.request_s, better: 'low' },
  tokj: { label: 'Tokens per joule', get: r => 1 / r.energyPerToken_J, better: 'high' },
  power: { label: 'Average power (W)', get: r => r.power_W, better: 'low' },
  area: { label: 'Silicon area, all chiplets (mm²)', get: r => r.area_mm2, better: 'low' },
  util: { label: 'MAC utilization (%)', get: r => 100 * r.utilization, better: 'high' },
};
const PARTS = [['datapath', 'Datapath (MACs, registers, idle PEs)'], ['sram', 'SRAM'], ['dram', 'DRAM'], ['link', 'Chiplet links'], ['static', 'Leakage and waiting']];
const FAMILY = { os: { name: 'OS arrays', color: 'var(--f-os)' }, pistil: { name: 'PISTIL VMACs', color: 'var(--f-pistil)' },
                 eqreg: { name: 'VMAC, OS-equal registers', color: 'var(--f-eqreg)' } };
const SHAPES = ['circle', 'square', 'triangle', 'diamond', 'tridown'];
const member = {};
{ const seen = {}; for (const d of DATA.designs) { seen[d.family] = (seen[d.family] || 0); member[d.id] = SHAPES[seen[d.family]++]; } }

let S = { ...DEFAULTS, scX: 'throughput', scY: 'energy', swKnob: 'batch', swMetric: 'throughput', hidden: [], sortKey: 'energy', sortDir: 1 };
try { if (location.hash.length > 1) S = { ...S, ...JSON.parse(decodeURIComponent(location.hash.slice(1))) }; } catch (e) { /* ignore bad hash */ }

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
  if (shape === 'diamond') d = `M${x},${y - r * 1.2}L${x + r * 1.2},${y}L${x},${y + r * 1.2}L${x - r * 1.2},${y}z`;
  return el('path', { d, ...attrs }, parent);
}
const colorOf = d => FAMILY[d.family].color;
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
  const rows = Object.values(METRICS).map(m => `<tr><td>${m.label}</td><td>${fmt(m.get(r))}</td></tr>`).join('');
  return `<b>${r.design.label}</b><br><span style="color:var(--fg-2)">${r.shape} per chiplet${r.extrapolated ? ' · energy extrapolated from 256 MACs' : ''}</span><table>${rows}</table>`;
}
function params(over = {}) {
  const p = { ...S, ...over };
  return { model: p.model, wFmt: p.wFmt, kvFmt: p.kvFmt, memBW: +p.memBW, chiplets: +p.chiplets, macsPerChiplet: +p.macsPerChiplet,
    linkBW: +p.linkBW, linkLatNs: +p.linkLatNs, linkPJbit: +p.linkPJbit, dramPJbit: +p.dramPJbit, batch: +p.batch,
    prompt: +p.prompt, output: +p.output, parallel: p.parallel, sramKiB: +p.sramKiB };
}
let nLayers = 16;
const visible = r => !r.invalid && !S.hidden.includes(r.id);

// ------------------------------------------------------------------ controls
function buildControls() {
  const box = $('controls'); box.innerHTML = '';
  let group = null;
  for (const k of KNOBS) {
    if (k.group !== group) { group = k.group; const h = document.createElement('h2'); h.textContent = group; box.appendChild(h); }
    const w = document.createElement('div'); w.className = 'knob';
    const lab = document.createElement('label');
    lab.innerHTML = `<span>${k.label}</span><span class="val" id="v-${k.id}"></span>`;
    w.appendChild(lab);
    if (k.type === 'select') {
      const s = document.createElement('select');
      for (const o of k.options) s.add(new Option(o, o));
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
  $('v-macsPerChiplet').textContent = `${S.macsPerChiplet} (total ${tot.toLocaleString()})`;
  $('v-memBW').textContent = `${S.memBW} (${fmt(S.memBW / S.chiplets)} per chiplet)`;
}
function set(id, v) {
  S[id] = v;
  if (['wFmt', 'kvFmt', 'parallel', 'reconfig'].includes(id)) buildControls(); else updateVals();
  render();
}

// ------------------------------------------------------------------ legend (also the design filter)
function buildLegend() {
  const box = $('legend'); box.innerHTML = '';
  let fam = null;
  for (const d of DATA.designs) {
    if (d.family !== fam) { fam = d.family; const f = document.createElement('span'); f.className = 'fam'; f.textContent = FAMILY[fam].name; box.appendChild(f); }
    const it = document.createElement('span'); it.className = 'item' + (S.hidden.includes(d.id) ? ' off' : '');
    it.setAttribute('role', 'button'); it.title = 'Click to hide or show';
    const sv = el('svg', { width: 14, height: 14, viewBox: '0 0 14 14' });
    symbol(member[d.id], 7, 7, 4.6, { fill: colorOf(d) }, sv);
    it.appendChild(sv);
    it.appendChild(document.createTextNode(d.label));
    it.onclick = () => { S.hidden = S.hidden.includes(d.id) ? S.hidden.filter(x => x !== d.id) : [...S.hidden, d.id]; buildLegend(); render(); };
    box.appendChild(it);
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
  if (lo === hi) { lo = lo * 0.9; hi = hi * 1.1 || 1; }
  const pad = (hi - lo) * 0.08; if (!zero || lo < 0) lo -= pad; hi += pad;
  const t = ticks(lo, hi);
  lo = Math.min(lo, t[0]); hi = Math.max(hi, t[t.length - 1]);
  return { ticks: t, map: v => a + (v - lo) / (hi - lo) * (b - a) };
}
function logScale(vals, a, b) {
  const lo = Math.log(Math.min(...vals)), hi = Math.log(Math.max(...vals));
  return { ticks: vals, map: v => a + (Math.log(v) - lo) / ((hi - lo) || 1) * (b - a) };
}

function drawScatter(res) {
  const f = frame($('scatter'), 380, { l: 70, r: 24, t: 14, b: 46 });
  const mx = METRICS[S.scX], my = METRICS[S.scY];
  const pts = res.filter(visible).map(r => ({ r, x: mx.get(r), y: my.get(r) }));
  $('sc-title').textContent = `${my.label.replace(/ \(.*/, '')} vs ${mx.label.replace(/ \(.*/, '').toLowerCase()}`;
  if (!pts.length) return;
  const xs = linScale(pts.map(p => p.x), f.m.l, f.m.l + f.iw), ys = linScale(pts.map(p => p.y), f.m.t + f.ih, f.m.t);
  axes(f, xs, ys, mx.label, my.label);
  // Pareto front: better in both directions
  const bx = mx.better === 'high' ? 1 : -1, by = my.better === 'high' ? 1 : -1;
  const front = pts.filter(p => !pts.some(q => q !== p && bx * q.x >= bx * p.x && by * q.y >= by * p.y && (q.x !== p.x || q.y !== p.y)));
  front.sort((a, b) => a.x - b.x);
  if (front.length > 1) el('polyline', { points: front.map(p => `${xs.map(p.x)},${ys.map(p.y)}`).join(' '), fill: 'none', stroke: 'var(--fg-3)', 'stroke-width': 1.5, 'stroke-dasharray': '4 3' }, f.svg);
  for (const p of pts) {
    const on = front.includes(p);
    const g = el('g', { style: 'cursor:default' }, f.svg);
    symbol(member[p.r.id], xs.map(p.x), ys.map(p.y), on ? 7 : 6, { fill: colorOf(p.r.design), stroke: on ? 'var(--fg)' : 'var(--surface)', 'stroke-width': 2 }, g);
    el('circle', { cx: xs.map(p.x), cy: ys.map(p.y), r: 14, fill: 'transparent' }, g);
    g.addEventListener('mousemove', ev => showTip(tipFor(p.r), ev)); g.addEventListener('mouseleave', hideTip);
  }
  // direct labels on at most 4 frontier points
  const placed = [];
  for (const p of front.slice(0, 4)) {
    const x = xs.map(p.x), y = ys.map(p.y);
    let ly = y - 12; if (placed.some(q => Math.abs(q.y - ly) < 13 && Math.abs(q.x - x) < 150)) ly = y + 20;
    placed.push({ x, y: ly });
    const anchor = x > f.m.l + f.iw * 0.75 ? 'end' : 'start';
    el('text', { x: x + (anchor === 'end' ? -8 : 8), y: ly, class: 'lab', 'text-anchor': anchor }, f.svg).textContent = p.r.design.label;
  }
}

function drawSweep() {
  const kn = KNOBS.find(k => k.id === S.swKnob), met = METRICS[S.swMetric];
  $('sw-title').textContent = `${met.label.replace(/ \(.*/, '')} vs ${kn.label.replace(/ \(.*/, '').toLowerCase()}`;
  const vals = kn.values;
  const series = {};
  for (const v of vals) for (const r of simulate(params({ [S.swKnob]: v }))) {
    if (!visible(r)) continue;
    (series[r.id] = series[r.id] || { d: r.design, pts: [] }).pts.push({ v, y: met.get(r), r });
  }
  const f = frame($('sweep'), 360, { l: 70, r: 24, t: 14, b: 46 });
  const all = Object.values(series).flatMap(s => s.pts.map(p => p.y));
  if (!all.length) return;
  const xs = logScale(vals, f.m.l, f.m.l + f.iw), ys = linScale(all, f.m.t + f.ih, f.m.t, true);
  axes(f, xs, ys, kn.label, met.label, v => (Number.isInteger(v / 1024) && v >= 1024) ? `${v / 1024}K` : v.toLocaleString());
  const cur = +S[S.swKnob];
  if (cur >= vals[0] && cur <= vals[vals.length - 1]) el('line', { x1: xs.map(cur), x2: xs.map(cur), y1: f.m.t, y2: f.m.t + f.ih, stroke: 'var(--fg-3)', 'stroke-width': 1, 'stroke-dasharray': '2 3' }, f.svg);
  const layer = el('g', {}, f.svg);
  for (const [id, s] of Object.entries(series)) {
    const g = el('g', { 'data-id': id }, layer);
    el('polyline', { points: s.pts.map(p => `${xs.map(p.v)},${ys.map(p.y)}`).join(' '), fill: 'none', stroke: colorOf(s.d), 'stroke-width': 2, 'stroke-linejoin': 'round' }, g);
    for (const p of s.pts) symbol(member[id], xs.map(p.v), ys.map(p.y), 4.2, { fill: colorOf(s.d), stroke: 'var(--surface)', 'stroke-width': 1.5 }, g);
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
}

function drawBars(res) {
  const rows = res.filter(visible);
  const rowH = 26, f = frame($('bars'), rows.length * rowH + 64, { l: 230, r: 70, t: 30, b: 34 });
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
  el('text', { x: f.m.l + f.iw / 2, y: f.H - 4, 'text-anchor': 'middle', class: 'title' }, f.svg).textContent = 'Energy per generated token (mJ)';
  rows.forEach((r, i) => {
    const y = f.m.t + i * rowH + 4, h = rowH - 8;
    symbol(member[r.id], f.m.l - 218, y + h / 2, 4.5, { fill: colorOf(r.design) }, f.svg);
    el('text', { x: f.m.l - 208, y: y + h / 2 + 4, class: 'lab' }, f.svg).textContent = r.design.label;
    let x0 = xs.map(0);
    for (const [k, name] of PARTS) {
      const v = r.breakdown_J[k] * 1e3, w = xs.map(v) - xs.map(0);
      if (w <= 0.3) continue;
      const seg = el('rect', { x: x0, y, width: Math.max(0.5, w - 2), height: h, fill: `var(--p-${k})`, rx: 0 }, f.svg);
      seg.addEventListener('mousemove', ev => showTip(`<b>${r.design.label}</b><br>${name}: ${fmt(v)} mJ/token (${(100 * v / tot(r)).toFixed(0)}%)`, ev));
      seg.addEventListener('mouseleave', hideTip);
      x0 += w;
    }
    el('text', { x: x0 + 6, y: y + h / 2 + 4, class: 'lab' }, f.svg).textContent = fmt(tot(r));
  });
}

function drawTable(res) {
  const cols = [['design', 'Design'], ['shape', 'Shape per chiplet'], ...Object.entries(METRICS).map(([k, m]) => [k, m.label]), ['comm', 'Link time (%)'], ['prefill', 'Prefill time (%)']];
  const val = (r, k) => k === 'design' ? r.design.label : k === 'shape' ? r.shape : k === 'comm' ? 100 * r.commShare : k === 'prefill' ? 100 * r.prefillShare : METRICS[k].get(r);
  const rows = res.filter(r => !r.invalid).slice().sort((a, b) => {
    const x = val(a, S.sortKey), y = val(b, S.sortKey);
    return (typeof x === 'string' ? x.localeCompare(y) : x - y) * S.sortDir;
  });
  const t = document.createElement('table'); t.className = 'data';
  const hr = t.insertRow();
  for (const [k, name] of cols) {
    const th = document.createElement('th'); th.textContent = name; if (k === S.sortKey) th.className = 'sorted';
    th.onclick = () => { S.sortDir = S.sortKey === k ? -S.sortDir : 1; S.sortKey = k; render(); };
    hr.appendChild(th);
  }
  for (const r of rows) {
    const tr = t.insertRow();
    for (const [k] of cols) { const td = tr.insertCell(); const v = val(r, k); td.textContent = typeof v === 'string' ? v : fmt(v); }
    if (S.hidden.includes(r.id)) tr.style.opacity = .45;
  }
  $('table').innerHTML = ''; $('table').appendChild(t);
}

function drawTiles(res) {
  const vis = res.filter(visible);
  const best = (m, dir) => vis.reduce((b, r) => (b === null || (dir === 'high' ? METRICS[m].get(r) > METRICS[m].get(b) : METRICS[m].get(r) < METRICS[m].get(b)) ? r : b), null);
  const tiles = [['throughput', 'Highest throughput', 'tokens/s'], ['energy', 'Lowest energy per token', 'mJ'], ['tpot', 'Fastest time per token', 'ms'], ['area', 'Smallest area', 'mm²']];
  $('tiles').innerHTML = tiles.map(([m, k, u]) => {
    const r = best(m, METRICS[m].better);
    if (!r) return '';
    const v = METRICS[m].get(r);
    const tied = vis.filter(x => Math.abs(METRICS[m].get(x) - v) <= 1e-3 * Math.abs(v));
    const who = tied.length > 1 ? `${tied[0].design.label} and ${tied.length - 1} other${tied.length > 2 ? 's' : ''} (tied)` : r.design.label;
    const all = tied.map(x => x.design.label).join(', ');
    return `<div class="tile" title="${all}"><div class="k">${k}</div><div class="v">${fmt(v)} ${u}</div><div class="d">${who}</div></div>`;
  }).join('');
}

function drawWarnings(res) {
  const w = [];
  if (S.macsPerChiplet !== 256) w.push(`Energy and area are measured at 256 MACs per chiplet and scaled per MAC to ${S.macsPerChiplet}. Treat them as extrapolated.`);
  const inv = res.filter(r => r.invalid);
  if (inv.length) w.push(`Not shown: ${inv.map(r => r.design.label).join(', ')} (${inv[0].invalid}).`);
  const idle = Math.max(...res.filter(r => !r.invalid).map(r => r.idleChiplets));
  if (S.chiplets > 1 && S.parallel === 'tp' && idle > 0.01) w.push(`Attention has fewer head or sequence instances than chiplets divide evenly: ${(100 * idle).toFixed(0)}% of chiplets sit idle during attention.`);
  if (S.chiplets > 1 && S.parallel === 'pp') w.push(`Pipeline mode keeps one micro-batch of ${S.batch} per stage in flight (${S.chiplets * S.batch} sequences). Time per token is the steady-state traversal (chiplets × slowest stage); the LM head sits on the last stage.`);
  if (S.parallel === 'pp' && S.chiplets > nLayers) w.push('More chiplets than layers: some pipeline stages are empty.');
  $('warns').innerHTML = w.map(x => `<div class="warn">${x}</div>`).join('');
}

function drawNotes() {
  const d0 = DATA.designs.find(d => d.id === 'OS16');
  $('notes').innerHTML = `<h3 style="color:var(--fg);margin:0 0 6px;font-size:15px">How this is computed</h3><ul>
  <li><b>Latency</b>: the cost model's analytical pipeline (pe_configs/costmodel/latency_model.py), ported to JavaScript and checked against the Python model on 900 cases (worst difference 4×10⁻⁶). Perfect tiling: every weight, KV and activation byte crosses DRAM once per pass. 0.8 GHz, 80-cycle first DRAM access per GEMM.</li>
  <li><b>Workload</b>: every GEMM of a prefill or a decode step (QKV, attention, output projection, FFN or MoE experts, LM head); norms, softmax and sampling are not counted. Decode is evaluated at the mean context, prompt + generated/2. Prefill is chunked causal attention in ${DATA.chunk}-token chunks.</li>
  <li><b>Energy</b>: ${DATA.source}. Datapath energy per MAC is the measured whole-block number for each design (${d0.energy.bf16.source} for the OS 16-row array); idle PEs are clock-gated at the block's measured idle power; PISTIL and weight-buffer VMACs are the measured 8-lane dot unit adjusted by register bits. SRAM ${DATA.sram.read_pJ_B.toFixed(2)} pJ/B read, ${DATA.sram.write_pJ_B.toFixed(2)} pJ/B write, plus bank mux. Leakage at 25 °C. No wire energy, no glitch power (logic energy is a lower bound).</li>
  <li><b>Chiplets</b>: each chiplet has its own DRAM channel (total bandwidth ÷ chiplets). Tensor parallel splits QKV, FFN gate/up and the LM head by columns, the output projection and FFN down by rows with a ring all-reduce after each (2 per layer), and attention by KV heads and sequences; with fewer instances than chiplets the context (decode) or query rows (prefill) are split, with a softmax combine or K/V all-gather. Pipeline parallel gives each chiplet a block of layers. Link time is not overlapped with compute.</li>
  <li><b>Defaults</b> are PISTIL's package: 4 chiplets × 64 BF16-lane MACs, 51.2 GB/s RPC-DRAM, and the chiplet link, link energy and DRAM energy measured on PISTIL silicon (MICRO'26 paper, Figs. 10–11). The Python cost model still uses 4.0 pJ/bit for DRAM.</li>
  <li><b>MACs per chiplet</b>: OS arrays keep their row count and widen; VMACs add groups of 8 units × 8 lanes. Synthesis energy exists only at 256 MACs, so other sizes are scaled per MAC.</li>
  <li><b>Not modeled yet</b>: reconfigurable designs, overlap of link traffic with compute, DRAM capacity limits.</li></ul>`;
}

function render() {
  location.replace('#' + encodeURIComponent(JSON.stringify(S)));
  nLayers = DATA.models.find(m => m.name === S.model).arch.layers;
  const res = simulate(params());
  drawTiles(res); drawWarnings(res); drawScatter(res); drawSweep(); drawBars(res); drawTable(res);
}

// ------------------------------------------------------------------ wiring
function fillSelect(id, entries, key) {
  const s = $(id); s.innerHTML = '';
  for (const [k, name] of entries) s.add(new Option(name, k));
  s.value = S[key]; s.onchange = () => { S[key] = s.value; render(); };
}
fillSelect('sc-x', Object.entries(METRICS).map(([k, m]) => [k, m.label]), 'scX');
fillSelect('sc-y', Object.entries(METRICS).map(([k, m]) => [k, m.label]), 'scY');
fillSelect('sw-knob', SWEEPABLE.map(k => [k, KNOBS.find(x => x.id === k).label]), 'swKnob');
fillSelect('sw-metric', Object.entries(METRICS).map(([k, m]) => [k, m.label]), 'swMetric');
$('preset').onclick = () => { S = { ...S, ...DEFAULTS }; buildControls(); render(); };
$('copy').onclick = () => navigator.clipboard && navigator.clipboard.writeText(location.href).then(() => { $('copy').textContent = 'Copied'; setTimeout(() => { $('copy').textContent = 'Copy link'; }, 1200); });
const root = document.documentElement;
const dark = () => root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
const syncTheme = () => { $('theme').textContent = dark() ? 'Light' : 'Dark'; };
$('theme').onclick = () => { root.dataset.theme = dark() ? 'light' : 'dark'; syncTheme(); };
syncTheme();
buildControls(); buildLegend(); drawNotes(); render();
let rt; addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(render, 120); });
