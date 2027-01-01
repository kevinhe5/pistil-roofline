// Design-space explorer engine (Jan 1, 2027).
// Port of pe_configs/costmodel: latency_model.py (os_cycles with OS_OVERLAP_FOLDS, vmac_cycles with
// VMAC_ACT_STRIPE = 64, vmac_wbuf_cycles, partitioned, evaluate), passes.pass_gemms and
// n16.cell_energy. Reconfigurable families S04-S13 (except S06) via parseConfig (port of parse_config);
// a reconfigurable design runs each GEMM on its fastest runtime configuration.
// Cross-checked against the Python model by check_engine.mjs.
// New here (not in the Python model): chiplets, tensor / pipeline parallelism, chiplet links,
// request-level metrics (prompt + generated tokens).
import { DATA } from './data.js?v=20270101141302';
import { RECONFIG } from './reconfig_configs.js?v=20270101141302';

const ceil = (a, b) => Math.ceil(a / b);
const FREQ = DATA.freq_ghz * 1e9;             // cycles per second
const B = DATA.bytes;

// ----------------------------------------------------------------- compute (latency_model.py)
function Work(c, n, a, b, p) { return { c, n, a, b, p }; }

function osCycles(M, N, K, R, C) {              // OS_OVERLAP_FOLDS = True
  const folds = ceil(M, R) * ceil(N, C);
  return Work(folds * K + R + C - 2, folds * K, M * K * ceil(N, C), K * N * ceil(M, R), 0);
}

function vmacCycles(M, N, K, R, C) {            // VMAC_ACT_STRIPE = 64
  const tiles = ceil(N, R) * ceil(K, C);
  const c = M * tiles + Math.ceil(Math.log2(Math.max(C, 2))) + 2;
  const S = DATA.vmac_act_stripe;
  return Work(c, tiles, M * K, M * K * N, M * N * (2 * ceil(K, S) - 2));
}

function vmacWbuf(T) {
  return (M, N, K, R, C) => { const w = vmacCycles(M, N, K, R, C); w.b = ceil(M, T) * K * N; return w; };
}

function split(total, weights) {
  const s = weights.reduce((x, y) => x + y, 0);
  const parts = weights.map(w => Math.floor(total * w / s));
  let i = 0;
  while (parts.reduce((x, y) => x + y, 0) < total) { parts[i % parts.length] += 1; i++; }
  return parts;
}

function combine(ws) {
  return Work(Math.max(...ws.map(w => w.c)), Math.max(...ws.map(w => w.n)),
    ws.reduce((s, w) => s + w.a, 0), ws.reduce((s, w) => s + w.b, 0), ws.reduce((s, w) => s + w.p, 0));
}

function partitioned(M, N, K, arrays, fn) {
  let best = null;
  const w = arrays.map(([R, C]) => R * C);
  for (const dim of ['N', 'M']) {
    const parts = split(dim === 'N' ? N : M, w);
    const works = [];
    arrays.forEach(([R, C], i) => {
      const p = parts[i];
      if (p) works.push(dim === 'N' ? fn(M, p, K, R, C) : fn(p, N, K, R, C));
    });
    const cand = combine(works);
    if (best === null || cand.c < best.c) best = cand;
  }
  return best;
}

// ----------------------------------------------------------------- reconfigurable families (Jan 1, 2027)
// latency_model.py ws_cycles, is_cycles, gemv_mode_cycles, desa_cycles, best_df, splitk_cycles, parse_config.
function wsCycles(M, N, K, R, C) {
  const folds = ceil(K, R) * ceil(N, C);
  return Work(folds * (R + M + R + C - 2), folds, M * K * ceil(N, C), K * N, M * N * (2 * ceil(K, R) - 2));
}

function isCycles(M, N, K, R, C) {
  const folds = ceil(K, R) * ceil(M, C);
  return Work(folds * (R + N + R + C - 2), folds * N, M * K, K * N * ceil(M, C), M * N * (2 * ceil(K, R) - 2));
}

function gemvModeCycles(M, N, K, R, C) {
  const tiles = ceil(N, R) * ceil(K, C);
  return Work(M * tiles + R + C, tiles, M * K * ceil(N, R), M * K * N, 0);
}

// Fill/drain paid once; OS cycles are fo*K + R + C - 2 whatever OS_OVERLAP_FOLDS is (Python overrides c).
function desaCycles(M, N, K, R, C) {
  const o = osCycles(M, N, K, R, C), w = wsCycles(M, N, K, R, C);
  o.c = ceil(M, R) * ceil(N, C) * K + R + C - 2;
  w.c = ceil(K, R) * ceil(N, C) * (R + M) + R + C - 2;
  return o.c <= w.c ? o : w;
}

const DF = { OS: osCycles, WS: wsCycles, IS: isCycles };

function bestDf(dfs) {                          // min by compute cycles, ties: first listed
  return (M, N, K, R, C) => {
    let best = null;
    for (const d of dfs) { const w = DF[d](M, N, K, R, C); if (best === null || w.c < best.c) best = w; }
    return best;
  };
}

function splitkCycles(M, N, K, R, C, cores, s) {
  const groups = Math.floor(cores / s);
  const tiles = ceil(M, R) * ceil(N, C);
  const per = ceil(K, s) + R + C - 2 + Math.ceil(Math.log2(s));
  const rounds = ceil(tiles, groups);
  return Work(rounds * per, rounds * ceil(K, s), M * K * ceil(N, C), K * N * ceil(M, R), 0);
}

const SHAPE_RE = /^(\d+)x(\d+)$/, MULTI_RE = /^([\d,]+) x \((\d+)x(\d+)\)$/;

// Port of latency_model.parse_config. row: { 'Experiment ID', 'Config ID', 'Configuration', 'Mode / dataflow',
// 'Total MACs' } (strings, as in mac_shape_ids_256.csv). Optional extra fields for scaled configurations:
//   core: DynaCore split-K core size, [R, C] or 'RxC' (default: 32x32 if Total MACs == 16384 else 4x4, as Python);
//   cores: DynaCore core count (default 16, as Python).
// Returns fn(M, N, K) -> Work, or throws for an unsupported family.
export function parseConfig(row) {
  const cid = row['Config ID'], fam = parseInt(cid.slice(1), 10);
  const conf = String(row['Configuration']).trim(), mode = String(row['Mode / dataflow']).trim();
  const single = fn => {
    const m = conf.match(SHAPE_RE);
    if (!m) throw new Error(`parseConfig: bad shape '${conf}'`);
    const R = +m[1], C = +m[2];
    return (M, N, K) => fn(M, N, K, R, C);
  };
  const multi = fn => {
    const arrays = [];
    for (const part0 of conf.split(' + ')) {
      const part = part0.trim(), m1 = part.match(MULTI_RE), m2 = part.match(SHAPE_RE);
      if (m1) { const n = +m1[1].replace(/,/g, ''); for (let i = 0; i < n; i++) arrays.push([+m1[2], +m1[3]]); }
      else if (m2) arrays.push([+m2[1], +m2[2]]);
      else throw new Error(`parseConfig: bad part '${part}'`);
    }
    return (M, N, K) => partitioned(M, N, K, arrays, fn);
  };
  const isMulti = conf.includes(' x (') || conf.includes(' + ');
  switch (fam) {
    case 1: return single(vmacCycles);
    case 2: return single(osCycles);
    case 3: return single(wsCycles);
    case 4: return single(mode.includes('GEMV') ? gemvModeCycles : osCycles);
    case 5: {                                   // "8x128 VMAC + 120x128 array": N split searched in 64ths
      const sh = [...conf.matchAll(/(\d+)x(\d+)/g)];
      const vR = +sh[0][1], vC = +sh[0][2], aR = +sh[1][1], aC = +sh[1][2];
      return (M, N, K) => {
        let best = null;
        for (let i = 0; i <= 64; i++) {
          const nv = Math.floor(N * i / 64), parts = [];
          if (nv) parts.push(vmacCycles(M, nv, K, vR, vC));
          if (N - nv) parts.push(osCycles(M, N - nv, K, aR, aC));
          const cand = combine(parts);
          if (best === null || cand.c < best.c) best = cand;
        }
        return best;
      };
    }
    case 7: case 11: return isMulti ? multi(osCycles) : single(osCycles);   // SISA slabs, SARA cells (OS)
    case 8: { const fn = bestDf(['OS', 'WS', 'IS']); return isMulti ? multi(fn) : single(fn); }  // LizTail
    case 9: return isMulti ? multi(wsCycles) : single(wsCycles);             // Planaria (WS)
    case 10: {                                                               // DynaCore (OS assumed)
      const cores = row.cores ? +row.cores : 16;
      if (mode.includes('Split-K')) {
        const s = +conf.match(/K split across (\d+) cores/)[1];
        let R, C;
        if (row.core) [R, C] = Array.isArray(row.core) ? row.core.map(Number) : String(row.core).split('x').map(Number);
        else R = C = Number(row['Total MACs']) === 16384 ? 32 : 4;
        return (M, N, K) => splitkCycles(M, N, K, R, C, cores, s);
      }
      return multi(osCycles);
    }
    case 12: {
      const df = { 'Weight stationary': 'WS', 'Output stationary': 'OS', 'Input stationary': 'IS' }[mode];
      return single(DF[df]);
    }
    case 13: return single(desaCycles);
    case 14: { const arrays = Array(4).fill([8, 8]); return (M, N, K) => partitioned(M, N, K, arrays, vmacCycles); }
  }
  throw new Error(`parseConfig: unsupported family ${cid} (${row['Experiment ID']})`);
}

// passes.runnable, per GEMM: GEMV mode (S04) only for M <= 8; the attention engine (S06) never.
function maxMOf(row) {
  const fam = parseInt(row['Config ID'].slice(1), 10);
  if (fam === 6) return 0;
  // S04 GEMV mode: offered at any M inside the reconfigurable design (gemvModeCycles handles M tokens); it is
  // chosen only when it is the fastest configuration. (passes.runnable caps the stand-alone GEMV design at M <= 8.)
  return Infinity;
}

// Configuration rows of a reconfigurable design at `macs` MACs (null = design not available there).
// Default: the 256-MAC rows of mac_shape_ids_256.csv exported by build_data.py. A scaling generator can
// replace it with setReconfigConfigs(fn), fn(designId, macs) -> rows | null (rows as parseConfig takes).
function defaultReconfigConfigs(designId, macs) {
  const d = DATA.reconfig.find(x => x.id === designId);
  return d && macs === d.macs ? d.configs : null;
}
export let reconfigConfigs = defaultReconfigConfigs;
export function setReconfigConfigs(fn) { reconfigConfigs = fn || defaultReconfigConfigs; }

// Scaled configurations (reconfig_scaling.py via build_reconfig.py): each family's structure at 16..4096 MACs.
// At 256 MACs they are identical to mac_shape_ids_256.csv. S05 has two physical splits, one design each.
const RC = { HSA: ['04'], VSA4: ['05', 0], VSA8: ['05', 1], SISA: ['07'], LIZTAIL: ['08'], PLANARIA: ['09'],
             DYNACORE: ['10'], SARA: ['11'], REDAS: ['12'], DESA: ['13'] };
const RC_NAME = { HSA: 'HSA (OS + GEMV mode)', VSA4: 'VMAC + OS split', VSA8: 'VMAC + OS split', SISA: 'SISA', LIZTAIL: 'LizTail',
                  PLANARIA: 'Planaria', DYNACORE: 'DynaCore', SARA: 'SARA', REDAS: 'ReDas (PE bypass)', DESA: 'DESA (hybrid OS/WS)' };
function scaledReconfigConfigs(id, macs) {
  if ((id === 'PLANARIA' || id === 'DYNACORE') && macs < 256) return null;   // 16 units below 4x4 each are not meaningful
  const [f, idx] = RC[id] || [];
  const e = f && RECONFIG[f] && RECONFIG[f][macs];
  if (!e || !e.rows.length) return null;
  return idx === undefined ? e.rows : (e.rows[idx] ? [e.rows[idx]] : null);
}
function reconfigLabel(id, macs) {
  const [f, idx] = RC[id];
  const e = RECONFIG[f][macs];
  const detail = idx === undefined ? e.physical : e.rows[idx].Configuration.replace(' array', '');
  return { label: `${RC_NAME[id]}: ${detail}`, physical: idx === undefined ? e.physical : detail };
}
setReconfigConfigs(scaledReconfigConfigs);

// Designs available on a chiplet with `macs` MACs (Jan 1, 2027: the set scales with the MAC count).
//   OS arrays: one R x C shape per power-of-two row count R = 1 .. sqrt(macs) (no tall arrays). Energy per MAC is the
//     measured 256-MAC array with the same row count; rows above 16 reuse the 16-row array's per-MAC energy.
//   PISTIL VMAC and weight-buffer variants: groups of 8 units x 8 lanes.
//   VMAC with 16-128 lanes per unit (macs / lanes units): measured dot-L units P006-P009.
export function designsFor(macs) {
  const out = [], rows = [];
  for (let R = 1; R * R <= macs; R *= 2) rows.push(R);
  for (const R of rows.reverse()) {
    const meas = DATA.os_rows[R];
    out.push({ id: `OS${R}`, label: `OS ${R}×${macs / R}`, family: 'os', kind: 'os', rows: R,
               energy: meas || DATA.os_rows[16], energyFrom: meas ? null : 'OS 16-row array' });
  }
  if (macs % 8 === 0) {             // PISTIL family, labelled with its shape (units x lanes, groups of 8x8)
    const shape = macs % 64 === 0 ? (macs === 64 ? '8×8' : `${macs / 64} × (8×8)`) : `${macs / 8}×8`;
    for (const d of DATA.designs)
      out.push({ ...d, label: d.T ? `PISTIL VMAC ${shape} + ${d.T}-token weight buffer` : `PISTIL VMAC ${shape}` });
  }
  for (const L of [16, 32, 64, 128]) if (L <= macs && macs % L === 0)
    out.push({ id: `V${L}`, label: `VMAC ${macs / L}×${L}`, family: 'vmac', kind: 'vmac', lanes: L, energy: DATA.vmac_lanes[L] });
  for (const d of DATA.reconfig || []) {          // reconfigurable designs (kind 'reconfig')
    const rows = reconfigConfigs(d.id, macs);
    if (rows && rows.length) out.push(reconfigConfigs === scaledReconfigConfigs ? { ...d, ...reconfigLabel(d.id, macs) } : d);
  }
  return out;
}

// A reconfigurable design on one chiplet: each configuration row becomes { row, fn, maxM }. inst.fn(M, N, K, score)
// returns the Work of the configuration with the lowest score(work) among those runnable at this M (ties: first
// row). evalList passes score = the GEMM's rounded latency (as vmac_vs_sa.run picks by evaluate's
// latency_cycles); without a score the fewest compute cycles win.
function instantiateReconfig(design, macs) {
  const rows = reconfigConfigs(design.id, macs);
  if (!rows || !rows.length) return null;
  const configs = rows.map(row => ({ row, fn: parseConfig(row), maxM: maxMOf(row) }));
  const fn = (M, N, K, score = w => w.c) => {
    let best = null, bestS = Infinity;
    for (const cfg of configs) {
      if (M > cfg.maxM) continue;
      const w = cfg.fn(M, N, K), s = score(w);
      if (best === null || s < bestS) { best = w; bestS = s; best.config = cfg.row['Experiment ID']; }
    }
    return best;
  };
  const tot = Number(rows[0]['Total MACs']) || macs;
  return { macs: tot, shape: `${design.physical ? design.physical + ', ' : ''}${configs.length} configuration${configs.length > 1 ? 's' : ''}`, configs, fn, reconfig: true };
}

// A design instantiated on one chiplet with `macs` MACs. Returns null if the shape does not fit.
export function instantiate(design, macs) {
  if (design.kind === 'reconfig') return instantiateReconfig(design, macs);
  if (design.kind === 'os') {
    const R = design.rows;
    if (macs < R) return null;
    const C = Math.floor(macs / R);
    return { macs: R * C, shape: `${R}x${C}`, fn: (M, N, K) => osCycles(M, N, K, R, C) };
  }
  if (design.lanes) {                                                   // one array of units x lanes (Python S01 VMAC)
    const U = macs / design.lanes, L = design.lanes;
    return { macs, shape: `${U} units x ${L} lanes`, fn: (M, N, K) => vmacCycles(M, N, K, U, L) };
  }
  const f = design.T ? vmacWbuf(design.T) : vmacCycles;
  let arrays;
  if (macs % 64 === 0) arrays = Array(macs / 64).fill([8, 8]);        // PISTIL: 8 units x 8 lanes per group
  else if (macs % 8 === 0) arrays = [[macs / 8, 8]];
  else return null;
  const shape = arrays.length > 1 ? `${arrays.length} x (8 units x 8 lanes)` : `${arrays[0][0]} units x 8 lanes`;
  return { macs, shape, fn: (M, N, K) => partitioned(M, N, K, arrays, f) };
}

function dramBytes(M, N, K, bA, bB, bO) { return bA * M * K + bB * K * N + bO * M * N; }  // PERFECT_TILING

function pipeline(C, L, n) {
  n = Math.max(1, n);
  return L / n + (n - 1) * Math.max(C, L) / n + C / n;
}

// ----------------------------------------------------------------- passes.py
function layerMix(a) {
  const n = a.layers;
  if (!a.window) return [[n, null]];
  const g = Math.floor(n / a.global_every);
  return [[n - g, a.window], [g, null]];
}

// Vision encoder (ViT) for Bt images: patch embedding, `layers` transformer blocks with full attention over
// the patches, then the patch merger (Qwen) or pooling + linear projector (Gemma 3 SigLIP). Shapes match
// kernels W63-W75.
function visionGemms(m, Bt) {
  const P = m.patches * Bt, h = m.hidden, hd = m.head_dim, H = m.n_q_heads, n = m.arch.layers;
  const out = [['Patch embedding', P, h, m.patch_k, 1, 'w'],
               ['QKV projection', P, 3 * h, h, n, 'w'],
               ['Attention QK^T', m.patches, m.patches, hd, n * H * Bt, 'act'],
               ['Attention PV', m.patches, hd, m.patches, n * H * Bt, 'act'],
               ['Attention output projection', P, h, H * hd, n, 'w'],
               ['MLP up', P, m.mlp, h, n, 'w'],
               ['MLP down', P, h, m.mlp, n, 'w']];
  const Tm = m.merged_tokens * Bt;
  if (m.merger === 'mlp') {
    const w = h * m.spatial_merge ** 2;
    out.push(['Patch merger MLP 1', Tm, w, w, 1, 'w'], ['Patch merger MLP 2', Tm, m.llm_hidden, w, 1, 'w']);
  } else out.push(['Projector', Tm, m.llm_hidden, h, 1, 'w']);
  return out;
}

// CNN (ResNet-50, passes.resnet50): convolutions as im2col GEMMs. The explorer runs them with BF16
// activations like every other model (the Python roofline used INT8 activations for ResNet-50).
function cnnGemms(m, Bt) {
  const merged = new Map();
  for (const g of m.gemms) {
    const key = [g.group, g.per_image ? g.M * Bt : Bt, g.N, g.K].join('|');
    merged.set(key, (merged.get(key) || 0) + g.count);
  }
  return [...merged].map(([key, c]) => { const [grp, M, N, K] = key.split('|'); return [grp, +M, +N, +K, c, 'w']; });
}

export function passGemms(m, stage, T, Bt = 1) {
  if (m.kind === 'vision') return visionGemms(m, Bt);
  if (m.kind === 'cnn') return cnnGemms(m, Bt);
  const a = m.arch, H = m.hidden, hq = m.n_q_heads, hkv = m.n_kv_heads, hd = m.head_dim;
  const ffn = m.ffn_intermediate, V = m.vocab, g = hq / hkv, n = a.layers;
  const tok = stage === 'decode' ? Bt : T * Bt;
  const out = [['QKV projection', tok, (hq + 2 * hkv) * hd, H, n, 'w'],
               ['Attention output projection', tok, H, hq * hd, n, 'w']];
  if (a.experts) {
    const E = a.experts, k = a.topk;
    out.push(['MoE router', tok, E, H, n, 'w']);
    if (stage === 'decode') {
      const ne = Math.min(E, Bt * k), te = ceil(Bt * k, ne);
      out.push(['FFN gate/up (experts)', te, 2 * ffn, H, n * ne, 'w'], ['FFN down (experts)', te, H, ffn, n * ne, 'w']);
    } else {
      const te = ceil(tok * k, E);
      out.push(['FFN gate/up (experts)', te, 2 * ffn, H, n * E, 'w'], ['FFN down (experts)', te, H, ffn, n * E, 'w']);
    }
  } else {
    out.push(['FFN gate/up', tok, 2 * ffn, H, n, 'w'], ['FFN down', tok, H, ffn, n, 'w']);
  }
  for (const [nl, win] of layerMix(a)) {
    if (stage === 'decode') {
      const Lk = win ? Math.min(T, win) : T;
      out.push(['Attention QK^T', g, Lk, hd, nl * hkv * Bt, 'kv'], ['Attention PV', g, hd, Lk, nl * hkv * Bt, 'kv']);
    } else {
      const ch = Math.min(DATA.chunk, T);
      for (let i = 0; i < ceil(T, ch); i++) {
        const rows = Math.min(ch, T - i * ch);
        let keys = i * ch + rows;
        if (win) keys = Math.min(keys, win + ch);
        out.push(['Attention QK^T', rows * g, keys, hd, nl * hkv * Bt, 'act'],
                 ['Attention PV', rows * g, hd, keys, nl * hkv * Bt, 'act']);
      }
    }
  }
  out.push(['LM head', Bt, V, H, 1, 'w']);
  const merged = new Map();
  for (const [grp, M, N, K, c, kind] of out) {
    const key = [grp, M, N, K, kind].join('|');
    merged.set(key, (merged.get(key) || 0) + c);
  }
  return [...merged].map(([key, c]) => { const [grp, M, N, K, kind] = key.split('|'); return [grp, +M, +N, +K, c, kind]; });
}

// ----------------------------------------------------------------- one chiplet, one GEMM list (n16.py)
// ctx: { inst, e (per-MAC energy for the weight format), bw (GB/s per chiplet), wFmt, kvFmt,
//        dramPJbit, sramMiB }
function evalList(list, ctx) {
  const t = { cycles: 0, useful: 0, Edp: 0, Eidle: 0, Esram: 0, Edram: 0, Estatic: 0, dramB: 0, sramB: 0 };
  const bpc = ctx.bw / DATA.freq_ghz;
  const S = DATA.sram;
  const macs = ctx.inst.macs;
  const cache = new Map();
  for (const [grp, M, N, K, c, kind] of list) {
    if (!c || M <= 0 || N <= 0 || K <= 0) continue;
    const bA = B.BF16, bO = B.BF16;
    const fmtB = kind === 'act' ? 'bf16' : kind === 'kv' ? ctx.kvFmt : ctx.wFmt;
    const bB = B[fmtB.toUpperCase()];
    // Jan 1, 2027: multiplier energy of this GEMM's B-operand format (attention in prefill is BF16 x BF16,
    // decode attention uses the KV format), as vmac_vs_sa.run / n16.design(eid, fb)
    const e = ctx.energy ? ctx.energy[fmtB] : ctx.e;
    const leakMw = e.leak_mw_per_mac * macs + S.leak_mw_per_mib * ctx.sramMiB;
    // fused attention (FlashAttention-style): scores never leave the chip (latency_model.gemm_dram_bytes)
    const dram = dramBytes(M, N, K, grp.startsWith('Attention PV') ? 0 : bA, bB, grp.startsWith('Attention QK^T') ? 0 : bO);
    const latOf = w => Math.round(DATA.dram_latency_cycles + pipeline(w.c, dram / bpc, w.n));
    const key = `${M},${N},${K},${bB}`;
    let w = cache.get(key);
    if (!w) { w = ctx.inst.fn(M, N, K, latOf); cache.set(key, w); }   // reconfig: fastest configuration by latOf
    const lat = latOf(w);
    const useful = M * N * K;
    const sa = w.a * bA, sb = w.b * bB, sp = w.p * 4, so = M * N * bO;
    const reads = sa + sb + sp / 2, writes = sp / 2 + so + dram;
    t.cycles += c * lat;
    t.useful += c * useful;
    t.Edp += c * useful * e.e_full;
    t.Eidle += c * Math.max(0, lat * macs - useful) * e.e_idle;
    t.Esram += c * (reads * S.read_pJ_B + writes * S.write_pJ_B + (reads + writes) * S.mux_pJ_B);
    t.Edram += c * dram * 8 * ctx.dramPJbit;
    t.Estatic += c * leakMw * 1e-3 * lat / FREQ * 1e12;
    t.dramB += c * dram;
    t.sramB += c * (sa + sb + sp + so);
  }
  return t;
}

const sumE = t => t.Edp + t.Eidle + t.Esram + t.Edram + t.Estatic;

// ----------------------------------------------------------------- chiplets
const COL = new Set(['QKV projection', 'FFN gate/up', 'FFN gate/up (experts)', 'LM head',
                     'Patch embedding', 'MLP up', 'Patch merger MLP 1', 'Projector']);       // split N
const ROW = new Set(['Attention output projection', 'FFN down', 'FFN down (experts)', 'MLP down',
                     'Patch merger MLP 2']);                                               // split K, all-reduce
const FIRST = new Set(['Patch embedding']);                                                // pipeline: first stage
const LAST = new Set(['LM head', 'Patch merger MLP 1', 'Patch merger MLP 2', 'Projector', 'FC']);  // last stage

// Rows of activations that cross a layer boundary (all-reduce and pipeline transfers).
function actRows(m, stage, T, Bt) {
  if (m.kind === 'vision') return m.patches * Bt;
  return stage === 'decode' ? Bt : T * Bt;
}
// Bytes handed between pipeline stages.
function stageXferBytes(m, gemms, stage, T, Bt) {
  if (m.kind !== 'cnn') return actRows(m, stage, T, Bt) * m.hidden * 2;
  let b = 0, c = 0;                                   // CNN: mean conv output size
  for (const [, M, N, , n] of gemms) { b += n * M * N * 2; c += n; }
  return b / c;
}

// Tensor parallel: every chiplet runs 1/Nc of each layer. Returns the per-chiplet GEMM list and the
// link traffic: a list of collectives { kind, bytes, count } (bytes = full tensor).
function tensorParallel(m, gemms, stage, T, Bt, Nc) {
  if (Nc === 1) return { list: gemms, comm: [], idleFrac: 0 };
  if (m.kind === 'cnn') {   // split every conv by output channels; all-gather the outputs for the next layer
    return { list: gemms.map(([g, M, N, K, c, k]) => [g, M, ceil(N, Nc), K, c, k]),
             comm: gemms.map(([, M, N, , c]) => ({ kind: 'allgather', bytes: M * N * 2, count: c, ways: Nc })), idleFrac: 0 };
  }
  const hkv = m.n_kv_heads, g = m.n_q_heads / hkv, hd = m.head_dim, H = m.hidden;
  const tok = actRows(m, stage, T, Bt);
  const list = [], comm = [];
  let attnUsed = 1;
  for (const [grp, M, N, K, c, kind] of gemms) {
    if (COL.has(grp)) list.push([grp, M, ceil(N, Nc), K, c, kind]);
    else if (ROW.has(grp)) list.push([grp, M, N, ceil(K, Nc), c, kind]);
    else if (grp === 'MoE router') list.push([grp, M, N, K, c, kind]);        // replicated (small)
    else {                                                                    // attention instances
      const layers = c / (hkv * Bt), perLayer = hkv * Bt;
      if (perLayer >= Nc) {                                                   // heads / sequences across chiplets
        list.push([grp, M, N, K, layers * ceil(perLayer, Nc), kind]);
        attnUsed = Math.min(attnUsed, perLayer / (Nc * ceil(perLayer, Nc)));
      } else {                                                                // too few: split one instance s ways
        const s = Math.floor(Nc / perLayer);
        attnUsed = Math.min(attnUsed, perLayer * s / Nc);
        if (kind === 'kv') {                                                  // decode: split the context
          list.push(grp === 'Attention QK^T' ? [grp, M, ceil(N, s), K, layers, kind] : [grp, M, N, ceil(K, s), layers, kind]);
          if (grp === 'Attention PV')                                         // softmax combine of partial outputs
            comm.push({ kind: 'reduce', bytes: g * (hd + 2) * 4, count: layers * perLayer, ways: s, groups: perLayer });
        } else {                                                              // prefill: split query rows
          list.push([grp, ceil(M, s), N, K, layers, kind]);
          if (grp === 'Attention QK^T')                                       // every chiplet needs the chunk's K and V
            comm.push({ kind: 'allgather', bytes: (M / g) * hd * 2 * 2, count: layers * perLayer, ways: s, groups: perLayer });   // one head's K and V
        }
      }
    }
  }
  const nLayers = m.arch.layers;
  comm.push({ kind: 'allreduce', bytes: tok * H * 2, count: 2 * nLayers, ways: Nc });   // after attn-out and FFN down
  if (m.merger === 'mlp') comm.push({ kind: 'allreduce', bytes: m.merged_tokens * Bt * m.llm_hidden * 2, count: 1, ways: Nc });
  return { list, comm, idleFrac: 1 - attnUsed };
}

function collective(cm, linkGBps, hopNs) {
  // ring collectives over the chiplet links; returns { seconds, bytesMoved } for all `count` instances
  const p = cm.ways;
  if (p <= 1) return { seconds: 0, bytesMoved: 0 };
  let steps, frac;
  if (cm.kind === 'allreduce') { steps = 2 * (p - 1); frac = 2 * (p - 1) / p; }
  else { steps = p - 1; frac = (p - 1) / p; }                                  // all-gather / reduce (softmax combine)
  const per = frac * cm.bytes / (linkGBps * 1e9) + steps * hopNs * 1e-9;
  // collectives on disjoint chiplet groups (attention split s ways per instance) run at the same time
  return { seconds: Math.ceil(cm.count / (cm.groups || 1)) * per, bytesMoved: cm.count * frac * cm.bytes * p };
}

function scaleList(list, f) { return list.map(([g, M, N, K, c, k]) => [g, M, N, K, c * f, k]); }

// Evaluate one pass (prefill or one decode step) of the whole system.
// Returns { latency (s), period (s, time between successive passes in steady state), energy (pJ) by part,
//           tokens per pass, seqsInFlight, chiplet traffic }
function systemPass(p, design, inst, stage, T) {
  const m = p.modelObj, Nc = p.chiplets, Bt = p.batch;
  const e = design.energy[p.wFmt];
  const ctx = { inst, e, energy: design.energy, bw: p.memBW / Nc, wFmt: p.wFmt, kvFmt: p.kvFmt, dramPJbit: p.dramPJbit, sramMiB: p.sramKiB / 1024 };
  const idleW = (e.e_idle * inst.macs * FREQ + (e.leak_mw_per_mac * inst.macs + DATA.sram.leak_mw_per_mib * ctx.sramMiB) * 1e9) ; // pJ/s
  const gemms = passGemms(m, stage, T, Bt);
  if (p.parallel === 'tp' || Nc === 1) {
    const { list, comm, idleFrac } = tensorParallel(m, gemms, stage, T, Bt, Nc);
    const t = evalList(list, ctx);
    // Padding (instances or columns rounded up per chiplet, the replicated MoE router) runs but is not useful work:
    // count only the model's real MACs as useful and charge the rest at the idle-PE rate.
    const realUseful = gemms.reduce((acc, [, M, N, K, c]) => acc + c * M * N * K, 0);
    const pad = Nc * t.useful > 0 ? Math.min(1, realUseful / (Nc * t.useful)) : 1;
    if (pad < 1) {
      const eIdle = t.Eidle / Math.max(1, t.cycles * inst.macs - t.useful) || e.e_idle;   // mean idle pJ per PE-cycle
      t.Eidle += t.useful * (1 - pad) * (isFinite(eIdle) ? eIdle : e.e_idle);
      t.Edp *= pad; t.useful *= pad;
    }
    let commS = 0, linkB = 0;
    for (const cm of comm) { const r = collective(cm, p.linkBW, p.linkLatNs); commS += r.seconds; linkB += r.bytesMoved; }
    const busy = t.cycles / FREQ;
    const lat = busy + commS;
    const E = { datapath: Nc * (t.Edp + t.Eidle), sram: Nc * t.Esram, dram: Nc * t.Edram,
                static: Nc * (t.Estatic + commS * idleW), link: linkB * 8 * p.linkPJbit };
    return { latency: lat, period: lat, busy, comm: commS, E, seqs: Bt, useful: Nc * t.useful,
             dramB: Nc * t.dramB, linkB, idleFrac, stageTimes: [lat] };
  }
  // pipeline parallel: stage i holds a contiguous block of layers; LM head on the last stage.
  const n = m.arch.layers;
  const body = gemms.filter(x => !FIRST.has(x[0]) && !LAST.has(x[0]));
  const head = gemms.filter(x => LAST.has(x[0])), first = gemms.filter(x => FIRST.has(x[0]));
  const xferBytes = stageXferBytes(m, body, stage, T, Bt);
  const xferS = xferBytes / (p.linkBW * 1e9) + p.linkLatNs * 1e-9;
  const stages = [];
  let sum = 0, Etot = { datapath: 0, sram: 0, dram: 0, static: 0, link: 0 }, useful = 0, dramB = 0;
  for (let i = 0; i < Nc; i++) {
    const Ls = Math.floor(n / Nc) + (i < n % Nc ? 1 : 0);
    let list = scaleList(body, Ls / n);
    if (i === 0) list = first.concat(list);
    if (i === Nc - 1) list = list.concat(head);
    const t = Ls || i === 0 || i === Nc - 1 ? evalList(list, ctx) : { cycles: 0, useful: 0, Edp: 0, Eidle: 0, Esram: 0, Edram: 0, Estatic: 0, dramB: 0 };
    const ts = t.cycles / FREQ + (i < Nc - 1 ? xferS : 0);
    stages.push({ t, ts });
    sum += ts; useful += t.useful; dramB += t.dramB;
  }
  const period = Math.max(...stages.map(s => s.ts));
  for (const { t, ts } of stages) {                       // energy per period: each chiplet does one stage for one micro-batch
    Etot.datapath += t.Edp + t.Eidle; Etot.sram += t.Esram; Etot.dram += t.Edram;
    Etot.static += t.Estatic + (period - t.cycles / FREQ) * idleW;
  }
  Etot.link = (Nc - 1) * xferBytes * 8 * p.linkPJbit;
  return { latency: Nc * period, period, busy: sum, comm: (Nc - 1) * xferS, E: Etot, seqs: Bt, useful, dramB,
           linkB: (Nc - 1) * xferBytes, idleFrac: 1 - stages.reduce((s, x) => s + x.ts, 0) / (Nc * period),
           stageTimes: stages.map(s => s.ts), traversal: sum };
}

const totE = E => E.datapath + E.sram + E.dram + E.static + E.link;

// ----------------------------------------------------------------- top level
// p: { model, wFmt, kvFmt ('same' or fmt), memBW (GB/s total), chiplets, macsPerChiplet, linkBW (GB/s per
//      link), linkLatNs, linkPJbit, dramPJbit, batch, prompt, output, parallel ('tp'|'pp'), sramKiB (per chiplet),
//      designs (ids to evaluate, default all) }
export function simulate(p0) {
  const p = { ...p0 };
  p.modelObj = DATA.models.find(m => m.name === p.model);
  p.kvFmt = p.kvFmt === 'same' || !p.kvFmt ? p.wFmt : p.kvFmt;
  const ctxLen = p.prompt + Math.floor(p.output / 2);          // decode evaluated at the mean context
  const out = [];
  for (const d of designsFor(p.macsPerChiplet)) {
    if (p.designs && !p.designs.includes(d.id)) continue;
    const inst = instantiate(d, p.macsPerChiplet);
    if (!inst) { out.push({ id: d.id, design: d, invalid: `does not fit in ${p.macsPerChiplet} MACs` }); continue; }
    if (p.modelObj.kind !== 'llm') { out.push(encodeResult(p, d, inst)); continue; }
    const pre = systemPass(p, d, inst, 'prefill', p.prompt);
    const dec = systemPass(p, d, inst, 'decode', ctxLen);
    const pp = p.parallel === 'pp' && p.chiplets > 1;
    const inFlight = pp ? p.chiplets * p.batch : p.batch;      // PP keeps one micro-batch per stage in flight
    const ttft = pre.latency, tpot = dec.latency;
    // one round = prefill then `output` decode steps, for the sequences one pass carries (B);
    // steady-state period per round uses the pass periods (PP overlaps micro-batches).
    const roundPeriod = pre.period + p.output * dec.period;
    const genTok = p.batch * p.output;
    const Eround = {};
    for (const k of Object.keys(dec.E)) Eround[k] = pre.E[k] + p.output * dec.E[k];
    const Etok = totE(Eround) / genTok;                         // pJ per generated token
    const macs = p.chiplets * inst.macs;
    const area = p.chiplets * (inst.macs * d.energy[p.wFmt].um2_per_mac / DATA.utilization * 1e-6
                               + p.sramKiB / 1024 * DATA.sram.mm2_per_mib);
    out.push({
      id: d.id, design: d, shape: inst.shape, macsPerChiplet: inst.macs, totalMacs: macs,
      extrapolated: inst.macs !== 256,
      ttft_s: ttft, tpot_s: tpot, request_s: ttft + p.output * tpot,
      throughput: genTok / roundPeriod,                         // generated tokens / s, prefill included
      decodeThroughput: p.batch / dec.period,
      inFlight,
      prefillShare: pre.period / roundPeriod,
      energyPerToken_J: Etok * 1e-12,
      onchipPerToken_J: (totE(Eround) - Eround.dram) / genTok * 1e-12,
      breakdown_J: Object.fromEntries(Object.entries(Eround).map(([k, v]) => [k, v / genTok * 1e-12])),
      power_W: totE(Eround) * 1e-12 / roundPeriod,
      area_mm2: area,
      utilization: (pre.useful + p.output * dec.useful) / ((pre.period + p.output * dec.period) * FREQ * macs),
      commShare: (pre.comm + p.output * dec.comm) / (pre.latency + p.output * dec.latency),
      idleChiplets: Math.max(pre.idleFrac, dec.idleFrac),
      prefill: pre, decode: dec,
    });
  }
  return out;
}

// Vision encoders and CNNs: one pass over `batch` images. Per-token fields hold per-image values so the
// UI can reuse them (throughput = images/s, energy per token = energy per image, latency = time per batch).
function encodeResult(p, d, inst) {
  const r = systemPass(p, d, inst, 'encode', 0);
  const E = totE(r.E), macs = p.chiplets * inst.macs, Bt = p.batch;
  const area = p.chiplets * (inst.macs * d.energy[p.wFmt].um2_per_mac / DATA.utilization * 1e-6
                             + p.sramKiB / 1024 * DATA.sram.mm2_per_mib);
  return {
    id: d.id, design: d, shape: inst.shape, macsPerChiplet: inst.macs, totalMacs: macs, extrapolated: inst.macs !== 256,
    ttft_s: r.latency, tpot_s: r.latency, request_s: r.latency, throughput: Bt / r.period, decodeThroughput: Bt / r.period,
    inFlight: p.parallel === 'pp' && p.chiplets > 1 ? p.chiplets * Bt : Bt, prefillShare: 1,
    energyPerToken_J: E / Bt * 1e-12, onchipPerToken_J: (E - r.E.dram) / Bt * 1e-12,
    breakdown_J: Object.fromEntries(Object.entries(r.E).map(([k, v]) => [k, v / Bt * 1e-12])),
    power_W: E * 1e-12 / r.period, area_mm2: area, utilization: r.useful / (r.period * FREQ * macs),
    commShare: r.comm / r.latency, idleChiplets: r.idleFrac, prefill: r, decode: r,
  };
}

// Single-device evaluation of one GEMM list, used by check_engine.mjs against vmac_vs_sa.py.
export function evalSingle({ designId, macs, bw, wFmt, gemms, sramMiB, dramPJbit }) {
  const d = designsFor(macs).find(x => x.id === designId);
  const inst = instantiate(d, macs);
  const t = evalList(gemms, { inst, e: d.energy[wFmt], energy: d.energy, bw, wFmt, kvFmt: wFmt, dramPJbit, sramMiB });
  return { latency_cycles: t.cycles, onchip_pJ: sumE(t) - t.Edram, dram_pJ: t.Edram, useful: t.useful };
}

export { DATA };
