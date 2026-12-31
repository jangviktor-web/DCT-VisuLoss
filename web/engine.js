// DCT-VisuLoss 浏览器本地压缩核心（纯 JS 移植，公式与 Python 版逐项一致）
// 图片不上传：解码、逐 tile 自适应量化搜索、最优 Huffman 写入全在本地完成。
'use strict';

const ZIGZAG = [0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,
  35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63];
const STD_LUMA = [16,11,10,16,24,40,51,61,12,12,14,19,26,58,60,55,14,13,16,24,40,57,69,56,
  14,17,22,29,51,87,80,62,18,22,37,56,68,109,103,77,24,35,55,64,81,104,113,92,
  49,64,78,87,103,121,120,101,72,92,95,98,112,100,103,99];
const STD_CHROMA = [17,18,24,47,99,99,99,99,18,21,26,66,99,99,99,99,24,26,56,99,99,99,99,99,
  47,66,99,99,99,99,99,99,99,99,99,99,99,99,99,99,99,99,99,99,99,99,99,99,
  99,99,99,99,99,99,99,99,99,99,99,99,99,99,99,99];
const NEW_AQF = [65, 45, 40];
const MINAQF_TBL = [15, 10, 10];
const TOLERANCE_TBL = [0.05, 0.06, 0.08];

// DCT 矩阵 M8[u][x] = c(u)/2 * cos((2x+1)u*pi/16)
const M8 = (() => {
  const m = [];
  for (let u = 0; u < 8; u++) {
    const row = [];
    const c = u === 0 ? Math.SQRT1_2 : 1;
    for (let x = 0; x < 8; x++) row.push(c / 2 * Math.cos((2 * x + 1) * u * Math.PI / 16));
    m.push(row);
  }
  return m;
})();

function alphaWeight(aqf, minAqf, maxAqf) {
  if (maxAqf <= minAqf) return 0.5;
  let t = (aqf - minAqf) / (maxAqf - minAqf);
  t = Math.min(1, Math.max(0, t));
  let w;
  if (t <= 0.5) w = 7 * t ** 3 - 8.5 * t ** 2 + 3.5 * t;
  else { const u = 2 * (1 - t); w = 1 - (3.5 * u ** 3 - 8.5 * u ** 2 + 7 * u) / 4; }
  return Math.min(1, Math.max(0, w));
}

function calcQuantMat(aqf, alpha, srcTable, stdTable) {
  let s;
  if (aqf <= 0) s = 50;
  else if (aqf < 50) s = 50 / aqf;
  else s = 2 - aqf / 50;
  const out = new Array(64);
  for (let i = 0; i < 64; i++) {
    const v = srcTable[i] * s * (1 - alpha) + stdTable[i] * alpha;
    let q = v >= 0 ? Math.floor(v + 0.5) : -Math.floor(-v + 0.5);
    if (q >= 1 && srcTable[i] > q / 0.9 && 2 * q >= srcTable[i]) q = Math.trunc(q / 0.9);
    out[i] = Math.max(1, q);
  }
  return out;
}

// 只读 DQT/SOF：渐进式等 readJpegDct 不支持的源图也能拿到源量化表（zigzag 序）
function readJpegQtables(bytes) {
  if (bytes[0] !== 0xFF || bytes[1] !== 0xD8) return null;
  let p = 2;
  const qtables = {};
  let tq = null;
  while (p + 3 < bytes.length) {
    if (bytes[p] !== 0xFF) { p++; continue; }
    const m = bytes[p + 1]; p += 2;
    if (m === 0xD8 || m === 0xD9 || m === 0x01 || (m >= 0xD0 && m <= 0xD7)) continue;
    if (m === 0xDA) break;
    const ln = (bytes[p] << 8) | bytes[p + 1];
    const seg = bytes.subarray(p + 2, p + ln); p += ln;
    if (m === 0xDB) {
      let i = 0;
      while (i < seg.length) {
        const pq = seg[i] >> 4, id = seg[i] & 15; i++;
        const tbl = new Array(64);
        for (let k = 0; k < 64; k++) {
          tbl[k] = pq === 0 ? seg[i] : (seg[i] << 8) | seg[i + 1];
          i += pq === 0 ? 1 : 2;
        }
        qtables[id] = tbl;
      }
    } else if (m === 0xC0 || m === 0xC1 || m === 0xC2) {
      if (seg[5] === 3) tq = [seg[8], seg[11], seg[14]];
    }
  }
  if (!tq || !qtables[tq[0]]) return null;
  return { luma: qtables[tq[0]], chroma: qtables[tq[1]] || null };
}

function zigzagToNatural(tblZz) {
  const out = new Array(64);
  for (let k = 0; k < 64; k++) out[ZIGZAG[k]] = tblZz[k];
  return out;
}

// ---------- JPEG 源系数解码（baseline，无 restart；其余返回 null 走像素路径） ----------
function readJpegDct(bytes) {
  if (bytes[0] !== 0xFF || bytes[1] !== 0xD8) return null;
  let p = 2;
  const qtables = {};
  const huff = {};
  let comps = null, w = 0, h = 0, sel = null;
  while (p < bytes.length) {
    if (bytes[p] !== 0xFF) { p++; continue; }
    const m = bytes[p + 1]; p += 2;
    if (m === 0xD8 || m === 0xD9 || m === 0x01 || (m >= 0xD0 && m <= 0xD7)) continue;
    const ln = (bytes[p] << 8) | bytes[p + 1];
    const seg = bytes.subarray(p + 2, p + ln); p += ln;
    if (m === 0xDB) {
      let i = 0;
      while (i < seg.length) {
        const pq = seg[i] >> 4, tq = seg[i] & 15; i++;
        const tbl = new Array(64);
        for (let k = 0; k < 64; k++) {
          tbl[k] = pq === 0 ? seg[i] : (seg[i] << 8) | seg[i + 1];
          i += pq === 0 ? 1 : 2;
        }
        qtables[tq] = tbl;
      }
    } else if (m === 0xC4) {
      let i = 0;
      while (i < seg.length) {
        const tc = seg[i] >> 4, th = seg[i] & 15; i++;
        const counts = Array.from(seg.subarray(i, i + 16)); i += 16;
        const nsym = counts.reduce((a, b) => a + b, 0);
        const symbols = Array.from(seg.subarray(i, i + nsym)); i += nsym;
        const mincode = new Array(16).fill(0), maxcode = new Array(16).fill(-1), valptr = new Array(16).fill(0);
        let code = 0, k = 0;
        for (let l = 0; l < 16; l++) {
          if (counts[l]) { valptr[l] = k; mincode[l] = code; code += counts[l]; maxcode[l] = code - 1; k += counts[l]; }
          code <<= 1;
        }
        huff[tc + ',' + th] = { counts, symbols, mincode, maxcode, valptr };
      }
    } else if (m === 0xC0 || m === 0xC1) {
      h = (seg[1] << 8) | seg[2]; w = (seg[3] << 8) | seg[4];
      const nc = seg[5];
      comps = [];
      for (let c = 0; c < nc; c++) {
        comps.push({ id: seg[6 + c * 3], h: seg[7 + c * 3] >> 4, v: seg[7 + c * 3] & 15, tq: seg[8 + c * 3] });
      }
    } else if (m === 0xC2) {
      return null;
    } else if (m === 0xDA) {
      const ns = seg[0];
      sel = {};
      for (let c = 0; c < ns; c++) sel[seg[1 + c * 2]] = [seg[2 + c * 2] >> 4, seg[2 + c * 2] & 15];
      break;
    }
  }
  if (!comps || comps.length !== 3) return null;
  // restart marker 检查
  for (let i = p; i + 1 < bytes.length;) {
    const j = bytes.indexOf(0xFF, i);
    if (j === -1 || j + 1 >= bytes.length) break;
    const nxt = bytes[j + 1];
    if (nxt >= 0xD0 && nxt <= 0xD7) return null;
    if (nxt === 0x00) i = j + 2;
    else if (nxt === 0xFF) i = j + 1;
    else break;
  }
  const hmax = Math.max(...comps.map(c => c.h));
  const vmax = Math.max(...comps.map(c => c.v));
  const mcux = Math.ceil(w / (8 * hmax)), mcuy = Math.ceil(h / (8 * vmax));
  for (const c of comps) {
    c.bw = mcux * c.h; c.bh = mcuy * c.v;
    c.blocks = new Int32Array(c.bw * c.bh * 64);
  }
  const data = bytes.subarray(p);
  const state = { pos: 0, buf: 0, n: 0 };
  function fill() {
    if (state.pos < data.length) {
      let b = data[state.pos++];
      if (b === 0xFF) {
        const nxt = state.pos < data.length ? data[state.pos] : 0;
        if (nxt === 0x00) state.pos++;
        else { b = 0xFF; state.pos = data.length; }
      }
      state.buf = (state.buf << 8) | b; state.n += 8;
    } else {
      state.buf = (state.buf << 8) | 0xFF; state.n += 8;
    }
  }
  function bit() {
    while (state.n < 1) fill();
    state.n--;
    return (state.buf >> state.n) & 1;
  }
  function decodeSym(t) {
    let code = 0;
    for (let l = 0; l < 16; l++) {
      code = (code << 1) | bit();
      if (t.counts[l] && code <= t.maxcode[l]) return t.symbols[t.valptr[l] + code - t.mincode[l]];
    }
    return 0;
  }
  function receive(s) {
    if (!s) return 0;
    while (state.n < s) fill();
    state.n -= s;
    let v = (state.buf >> state.n) & ((1 << s) - 1);
    if (v < (1 << (s - 1))) v -= (1 << s) - 1;
    return v;
  }
  const preds = [0, 0, 0];
  for (let my = 0; my < mcuy; my++) for (let mx = 0; mx < mcux; mx++) {
    comps.forEach((c, ci) => {
      const [td, ta] = sel[c.id];
      const dct = huff['0,' + td], act = huff['1,' + ta];
      for (let by = 0; by < c.v; by++) for (let bx = 0; bx < c.h; bx++) {
        const idx = ((my * c.v + by) * c.bw + (mx * c.h + bx)) * 64;
        const s = decodeSym(dct);
        preds[ci] += receive(s);
        c.blocks[idx] = preds[ci];
        let k = 1;
        while (k < 64) {
          const rs = decodeSym(act);
          const r = rs >> 4, ss = rs & 15;
          if (ss === 0) {
            if (r === 15) { k += 16; continue; }
            break;
          }
          k += r;
          if (k < 64) c.blocks[idx + k] = receive(ss);
          k++;
        }
      }
    });
  }
  return { width: w, height: h, comps, qtables };
}

// ---------- tile 评分（与原生内核逐项一致） ----------
function evalRegion(orig, ow, oh, blocks, qNew, coefPlane, origMeans) {
  // blocks: Float64Array (N*64) 8x8 布局；orig: Float64Array ow*oh
  const ny = oh / 8, nx = ow / 8;
  const recon = new Float64Array(ow * oh);
  const tmp = new Float64Array(64), mid = new Float64Array(64);
  for (let by = 0; by < ny; by++) for (let bx = 0; bx < nx; bx++) {
    const base = (by * nx + bx) * 64;
    for (let i = 0; i < 64; i++) tmp[i] = roundEven(blocks[base + i] / qNew[i]) * qNew[i];
    for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
      let s = 0;
      for (let k = 0; k < 8; k++) s += M8[k][i] * tmp[k * 8 + j];
      mid[i * 8 + j] = s;
    }
    for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
      let s = 0;
      for (let k = 0; k < 8; k++) s += mid[i * 8 + k] * M8[k][j];
      let v = roundEven(s + 128);
      recon[(by * 8 + i) * ow + bx * 8 + j] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
  }
  // gate
  let scoreSum = 0, scoreMax = 0;
  for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
    const o = orig[y * ow + x], r = recon[y * ow + x];
    const d = o - r;
    const ratio = (d + 1e-4) / (o + r + 1e-4);
    let sc = 0;
    if (y + 1 < oh) {
      const o2 = orig[(y + 1) * ow + x], r2 = recon[(y + 1) * ow + x];
      const ratio2 = ((o2 - r2) + 1e-4) / (o2 + r2 + 1e-4);
      const ev = Math.max(Math.abs(o - r2), Math.abs(r - o2));
      if (ratio < 0.02 && ratio2 < 0.02 && ev > d && ev < 2 * d + 10) sc += 0.75;
    }
    if (x + 1 < ow) {
      const o2 = orig[y * ow + x + 1], r2 = recon[y * ow + x + 1];
      const ratio2 = ((o2 - r2) + 1e-4) / (o2 + r2 + 1e-4);
      const eh = Math.max(Math.abs(o - r2), Math.abs(r - o2));
      if (ratio < 0.02 && ratio2 < 0.02 && eh > d && eh < 2 * d + 10) sc += 0.75;
    }
    if (sc > 1) sc = 1;
    scoreSum += sc;
    if (sc > scoreMax) scoreMax = sc;
  }
  const nGate = Math.max(1, (nx - 1) * (ny - 1));
  let gate = 3 * scoreSum / nGate + 0.3 * scoreMax - 0.25;
  gate = Math.min(1, Math.max(0, gate));
  // block PSNR + metric A
  const nb = ny * nx;
  const bp = new Float64Array(nb);
  let bpMin = Infinity, bpSum = 0;
  for (let by = 0; by < ny; by++) for (let bx = 0; bx < nx; bx++) {
    let sse = 0;
    for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
      const d = orig[(by * 8 + i) * ow + bx * 8 + j] - recon[(by * 8 + i) * ow + bx * 8 + j];
      sse += d * d;
    }
    const v = sse === 0 ? 1000 : 20 * Math.log10(256 / Math.sqrt(sse / 64));
    bp[by * nx + bx] = v; bpSum += v;
    if (v < bpMin) bpMin = v;
  }
  if (bpSum === 0) return { score: 1, gate, a: 1, b: 1, c: 1 };
  const lim = Math.min(2.5 * bpMin, 47.5);
  let x;
  if (lim <= bpMin) x = bpMin;
  else {
    let selSum = 0, selN = 0;
    for (let i = 0; i < nb; i++) if (bp[i] < lim) { selSum += bp[i]; selN++; }
    x = 0.5 * ((selN ? selSum / selN : bpMin) + bpMin);
  }
  const a = x > 50 ? 1 : x / 50;
  // metric B
  const base = gate > 0 ? (1 - gate) * 0.4 + 1.1 : 1.5;
  let cnt = 0;
  for (let y = 8; y < oh; y += 8) for (let xx = 1; xx < ow; xx++) {
    const jump = Math.abs(coefPlane[y * ow + xx] - coefPlane[(y - 1) * ow + xx]);
    const loc = Math.abs(coefPlane[y * ow + xx] - coefPlane[y * ow + xx - 1])
      + Math.abs(coefPlane[(y - 1) * ow + xx] - coefPlane[(y - 1) * ow + xx - 1]);
    if (jump > base * loc) cnt++;
  }
  for (let xx = 8; xx < ow; xx += 8) for (let yy = 1; yy < oh; yy++) {
    const jump = Math.abs(coefPlane[yy * ow + xx] - coefPlane[yy * ow + xx - 1]);
    const loc = Math.abs(coefPlane[yy * ow + xx] - coefPlane[(yy - 1) * ow + xx])
      + Math.abs(coefPlane[yy * ow + xx - 1] - coefPlane[(yy - 1) * ow + xx - 1]);
    if (jump > base * loc) cnt++;
  }
  const nB = Math.floor((oh - 1) / 8) * ow + Math.floor((ow - 1) / 8) * oh;
  const b = base - (nB ? cnt / nB : 0);
  // metric C
  let ok = 0, total = 0;
  for (let by = 0; by < oh / 4; by++) for (let bx = 0; bx < ow / 4; bx++) {
    let s = 0;
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) s += recon[(by * 4 + i) * ow + bx * 4 + j];
    const ratio = (s / 16 + 1e-4) / (origMeans[by * (ow / 4) + bx] + 1e-4);
    if (ratio > 0.6 && ratio < 1.4) ok++;
    total++;
  }
  const c = total ? ok / total : 0;
  return { score: (a ** 1.5) * b * Math.sqrt(c), gate, a, b, c };
}

function searchRegion(orig, ow, oh, blocks, qSrc, minAqf, maxAqf, start, tol, coefPlane, origMeans) {
  let thr = 0, lo = minAqf, hi = maxAqf, cur = start;
  let loScore = null, hiScore = null, best = null;
  for (let iter = 0; iter < 20; iter++) {
    const alpha = alphaWeight(cur, minAqf, maxAqf);
    const qNew = calcQuantMat(cur, alpha, qSrc, STD_LUMA);
    const { score, gate } = evalRegion(orig, ow, oh, blocks, qNew, coefPlane, origMeans);
    if (gate > 0.2) thr = Math.min(0.9, thr + Math.min(0.15, (0.5 * gate) ** 2));
    if (score >= thr) best = [cur, score];
    if (Math.abs(score - thr) < tol) break;
    if (score >= thr) { hi = cur; hiScore = score; } else { lo = cur; loScore = score; }
    if (hi - lo < 0.1) break;
    let nxt = null;
    if (loScore !== null && hiScore !== null) {
      const denom = hiScore - loScore;
      if (Math.abs(denom) > 1e-12) nxt = (lo * (hiScore - thr) - hi * (loScore - thr)) / denom;
    }
    if (nxt === null || nxt <= lo || nxt >= hi || Math.abs(nxt - cur) < 0.5) nxt = 0.5 * (lo + hi);
    const step = Math.min(8, 0.5 * Math.abs(hi - lo));
    if (Math.abs(nxt - cur) > step) nxt = cur + Math.sign(nxt - cur) * step;
    cur = nxt;
  }
  return best ? best[0] : start;
}

function fdctBlocks(plane, pw, ph) {
  // plane pw*ph（8 倍数）-> (N*64) 系数块
  const ny = ph / 8, nx = pw / 8;
  const out = new Float64Array(ny * nx * 64);
  const tmp = new Float64Array(64);
  for (let by = 0; by < ny; by++) for (let bx = 0; bx < nx; bx++) {
    for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
      let s = 0;
      for (let k = 0; k < 8; k++) s += M8[i][k] * (plane[(by * 8 + k) * pw + bx * 8 + j] - 128);
      tmp[i * 8 + j] = s;
    }
    const base = (by * nx + bx) * 64;
    for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
      let s = 0;
      for (let k = 0; k < 8; k++) s += tmp[i * 8 + k] * M8[j][k];
      out[base + i * 8 + j] = s;
    }
  }
  return out;
}

// ---------- 最优 Huffman + baseline 写入 ----------
function optimalTable(freqIn) {
  // 限长 16 的最优 Huffman 表（package-merge），伪符号保证全 1 码不出现
  const freq = Array.from(freqIn).concat([1]);
  const syms = [];
  for (let i = 0; i < freq.length; i++) if (freq[i] > 0) syms.push(i);
  if (syms.length === 1) return { counts: [1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0], symbols: syms.slice(0,1) };
  const leaves = syms.map(i => [freq[i], [i]]).sort((a,b)=>a[0]-b[0]);
  let cur = leaves;
  for (let level = 0; level < 15; level++) {
    const packages = [];
    for (let k = 0; k + 1 < cur.length; k += 2)
      packages.push([cur[k][0] + cur[k+1][0], cur[k][1].concat(cur[k+1][1])]);
    cur = packages.concat(leaves).sort((a,b)=>a[0]-b[0]);
  }
  const lengths = {};
  for (const i of syms) lengths[i] = 0;
  for (const [, group] of cur.slice(0, 2 * syms.length - 2))
    for (const i of group) lengths[i]++;
  delete lengths[freq.length - 1];
  const counts = new Array(16).fill(0);
  for (const i in lengths) counts[Math.min(lengths[i],16)-1]++;
  const symbols = [];
  for (let length = 1; length <= 16; length++)
    for (const i of Object.keys(lengths).map(Number).sort((a,b)=>a-b))
      if (lengths[i] === length) symbols.push(i);
  return { counts, symbols };
}

function makeCodes(counts, symbols) {
  const code = new Array(256).fill(0), size = new Array(256).fill(0);
  let c = 0, k = 0;
  for (let length = 1; length <= 16; length++) {
    for (let i = 0; i < counts[length - 1]; i++) {
      code[symbols[k]] = c; size[symbols[k]] = length; k++; c++;
    }
    c <<= 1;
  }
  return { code, size };
}

// 与 Python np.round 一致：四舍六入五取偶（Math.round 是 .5 向上，会对不上桌面版）
function roundEven(x) {
  const f = Math.floor(x), d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

function category(v, cap) {
  let a = Math.abs(v), c = 0;
  while (a) { c++; a >>= 1; }
  return Math.min(c, cap);
}

function writeJpeg(w, h, yBlocks, cbBlocks, crBlocks, qLuma, qChroma, subsampling) {
  const sub420 = subsampling !== '4:4:4';
  const yBw = Math.ceil(w / 8), yBh = Math.ceil(h / 8);
  const mcuX = sub420 ? Math.ceil(yBw / 2) : yBw;
  const mcuY = sub420 ? Math.ceil(yBh / 2) : yBh;
  const cBw = mcuX;
  const seq = [];
  for (let my = 0; my < mcuY; my++) for (let mx = 0; mx < mcuX; mx++) {
    if (sub420) {
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const by = Math.min(my * 2 + dy, yBh - 1), bx = Math.min(mx * 2 + dx, yBw - 1);
        seq.push([0, yBlocks, (by * yBw + bx) * 64]);
      }
      seq.push([1, cbBlocks, (my * cBw + mx) * 64]);
      seq.push([2, crBlocks, (my * cBw + mx) * 64]);
    } else {
      seq.push([0, yBlocks, (my * yBw + mx) * 64]);
      seq.push([1, cbBlocks, (my * cBw + mx) * 64]);
      seq.push([2, crBlocks, (my * cBw + mx) * 64]);
    }
  }
  const freq = [new Int32Array(256), new Int32Array(256), new Int32Array(256), new Int32Array(256)];
  const stream = [];
  const prev = [0, 0, 0];
  for (const [comp, blocks, base] of seq) {
    const dcId = comp === 0 ? 0 : 2, acId = comp === 0 ? 1 : 3;
    const diff = blocks[base] - prev[comp];
    prev[comp] = blocks[base];
    const cat = category(diff, 11);
    stream.push([dcId, cat, diff >= 0 ? diff : diff + (1 << cat) - 1, cat]);
    let prevK = 1;
    for (let k = 1; k < 64; k++) {
      if (!blocks[base + k]) continue;
      let r = k - prevK;
      const v = blocks[base + k];
      while (r > 15) { stream.push([acId, 0xF0, 0, 0]); r -= 16; }
      const cc = category(v, 10);
      stream.push([acId, (r << 4) | cc, v >= 0 ? v : v + (1 << cc) - 1, cc]);
      prevK = k + 1;
    }
    if (prevK < 64) stream.push([acId, 0x00, 0, 0]);
  }
  for (const [ctxId, sym] of stream) freq[ctxId][sym]++;

  const out = [];
  const w16 = v => { out.push(v >> 8, v & 255); };
  out.push(0xFF, 0xD8, 0xFF, 0xE0); w16(16);
  out.push(...[0x4A,0x46,0x49,0x46,0,1,1,0,0,1,0,1,0,0]);
  const writeDqt = (tq, qNat) => {
    out.push(0xFF, 0xDB); w16(67); out.push(tq);
    for (let k = 0; k < 64; k++) out.push(Math.max(1, Math.min(255, qNat[ZIGZAG[k]])));
  };
  writeDqt(0, qLuma); writeDqt(1, qChroma);
  out.push(0xFF, 0xC0); w16(17); out.push(8); w16(h); w16(w); out.push(3);
  out.push(1, sub420 ? 0x22 : 0x11, 0, 2, 0x11, 1, 3, 0x11, 1);
  const ctxs = [];
  [0x00, 0x10, 0x01, 0x11].forEach((tcTh, i) => {
    const { counts, symbols } = optimalTable(freq[i]);
    ctxs.push(makeCodes(counts, symbols));
    out.push(0xFF, 0xC4); w16(2 + 1 + 16 + symbols.length); out.push(tcTh);
    out.push(...counts, ...symbols);
  });
  out.push(0xFF, 0xDA); w16(12); out.push(3);
  out.push(1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0);
  let acc = 0, nbits = 0;
  const put = (code, size) => {
    acc = (acc << size) | code; nbits += size;
    while (nbits >= 8) {
      nbits -= 8;
      const b = (acc >> nbits) & 0xFF;
      out.push(b);
      if (b === 0xFF) out.push(0);
    }
    acc &= nbits ? (1 << nbits) - 1 : 0;
  };
  for (const [ctxId, sym, raw, sz] of stream) {
    put(ctxs[ctxId].code[sym], ctxs[ctxId].size[sym]);
    if (sz) put(raw, sz);
  }
  if (nbits) put((1 << (8 - nbits)) - 1, 8 - nbits);
  out.push(0xFF, 0xD9);
  return new Uint8Array(out);
}

// ---------- 智能压缩主流程 ----------
function defaultTileSize(w, h) {
  const area = w * h;
  if (area > 1363148) return 256;
  if (area > 262144) return 128;
  if (area > 65536) return 64;
  return 32;
}

function smoothAqf(map, ntY, ntX, maxAqf) {
  const out = new Float64Array(map);
  for (let i = 0; i < ntY; i++) for (let j = 0; j < ntX; j++) {
    let v = map[i * ntX + j], mx = -Infinity;
    if (i > 0) mx = Math.max(mx, map[(i - 1) * ntX + j]);
    if (j > 0) mx = Math.max(mx, map[i * ntX + j - 1]);
    if (i < ntY - 1) mx = Math.max(mx, map[(i + 1) * ntX + j]);
    if (j < ntX - 1) mx = Math.max(mx, map[i * ntX + j + 1]);
    if (mx !== -Infinity && mx - 4 > v) v = mx - 4;
    if (maxAqf - 12 > v) v = maxAqf - 12;
    out[i * ntX + j] = v;
  }
  return out;
}

function compressSmart(opts) {
  const { width: w, height: h, y, cb, cr } = opts;
  const quality = opts.tier || 0;
  const subsampling = opts.subsampling || '4:2:0';
  const srcBlocks = opts.srcBlocks || null; // Int32Array N*64 zigzag 行
  const srcQz = opts.srcQz || null;       // 源文件 DQT（zigzag 序，亮度）
  const srcQzC = opts.srcQzChroma || null; // 源文件 DQT（zigzag 序，色度）
  // 量化表混合的源表用源图 DQT（与桌面版一致）；无 DQT 时退回标准表
  const qSrc = srcQz ? zigzagToNatural(srcQz) : STD_LUMA;
  const qChroma = srcQzC ? zigzagToNatural(srcQzC) : STD_CHROMA;
  const w8 = Math.ceil(w / 8) * 8, h8 = Math.ceil(h / 8) * 8;
  const yp = new Float64Array(w8 * h8).fill(128);
  for (let j = 0; j < h; j++) yp.set(y.subarray(j * w, j * w + w), j * w8);

  const TS = defaultTileSize(w, h);
  const ntY = Math.ceil(h8 / TS), ntX = Math.ceil(w8 / TS);
  const minAqf = MINAQF_TBL[quality], maxAqf = NEW_AQF[quality] + 30, startAqf = NEW_AQF[quality];
  let aqfMap = new Float64Array(ntY * ntX).fill(-1);
  const nbX = w8 / 8, nbY = h8 / 8;
  const srcBw = opts.srcBw || nbX, srcBh = opts.srcBh || nbY; // 源 JPEG 块网格（MCU 对齐）

  for (let ty = 0; ty < ntY; ty++) for (let tx = 0; tx < ntX; tx++) {
    const y0 = ty * TS, x0 = tx * TS;
    const y1 = Math.min(h8, y0 + TS), x1 = Math.min(w8, x0 + TS);
    const tw = x1 - x0, th = y1 - y0;
    const orig = new Float64Array(tw * th);
    for (let j = 0; j < th; j++) orig.set(yp.subarray((y0 + j) * w8 + x0, (y0 + j) * w8 + x0 + tw), j * tw);
    let blocks;
    if (srcBlocks) {
      const bh = th / 8, bw = tw / 8;
      blocks = new Float64Array(bh * bw * 64);
      for (let dy = 0; dy < bh; dy++) for (let dx = 0; dx < bw; dx++) {
        const srcIdx = ((y0 / 8 + dy) * srcBw + (x0 / 8 + dx)) * 64;
        // 源系数反量化（与 Python 版一致：zigzag 行按 8x8 布局乘自然序表）
        for (let k = 0; k < 64; k++) {
          blocks[(dy * bw + dx) * 64 + ZIGZAG[k]] = srcBlocks[srcIdx + k] * (srcQz ? srcQz[k] : qSrc[ZIGZAG[k]]);
        }
      }
    } else {
      blocks = fdctBlocks(orig, tw, th);
    }
    // coef_plane: round(blocks) 拼回平面
    const coefPlane = new Int32Array(tw * th);
    const bh = th / 8, bw = tw / 8;
    for (let by = 0; by < bh; by++) for (let bx = 0; bx < bw; bx++)
      for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++)
        coefPlane[(by * 8 + i) * tw + bx * 8 + j] = roundEven(blocks[(by * bw + bx) * 64 + i * 8 + j]);
    const origMeans = new Float64Array((tw / 4) * (th / 4));
    for (let by = 0; by < th / 4; by++) for (let bx = 0; bx < tw / 4; bx++) {
      let s = 0;
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) s += orig[(by * 4 + i) * tw + bx * 4 + j];
      origMeans[by * (tw / 4) + bx] = s / 16;
    }
    aqfMap[ty * ntX + tx] = searchRegion(orig, tw, th, blocks, qSrc, minAqf, maxAqf,
      startAqf, TOLERANCE_TBL[quality], coefPlane, origMeans);
    if (opts.onProgress) opts.onProgress((ty * ntX + tx + 1) / (ntY * ntX));
  }

  // handle last row/col（简化：-1 填邻居）
  for (let i = 0; i < ntY; i++) for (let j = 0; j < ntX; j++) {
    if (aqfMap[i * ntX + j] === -1) {
      aqfMap[i * ntX + j] = j > 0 ? aqfMap[i * ntX + j - 1] : (i > 0 ? aqfMap[(i - 1) * ntX + j] : startAqf);
    }
  }
  const mapMax = Math.max(...aqfMap);
  aqfMap = smoothAqf(aqfMap, ntY, ntX, mapMax);
  const maxM = Math.max(...aqfMap);
  const qFinal = calcQuantMat(maxM, alphaWeight(maxM, minAqf, maxAqf), qSrc, STD_LUMA);

  let satCnt = 0;
  for (let i = 0; i < w * h; i++) {
    const dcb = cb[i] - 128, dcr = cr[i] - 128;
    if (Math.sqrt(dcb * dcb + dcr * dcr) > 40) satCnt++;
  }
  const satM = satCnt / (w * h);
  const s = satM >= 0.15 ? satM : 0;
  const aqfUv = maxM + (maxAqf - maxM) * s;
  const qChromaNew = calcQuantMat(aqfUv, alphaWeight(aqfUv, minAqf, maxAqf), qChroma, STD_CHROMA);

  // 亮度逐 tile 量化缩放进 qFinal
  let yCoef;
  if (srcBlocks && srcBlocks.length >= srcBw * srcBh * 64) {
    yCoef = new Float64Array(nbX * nbY * 64);
    for (let by = 0; by < nbY; by++) for (let bx = 0; bx < nbX; bx++) {
      const si = (by * srcBw + bx) * 64, di = (by * nbX + bx) * 64;
      for (let k = 0; k < 64; k++) yCoef[di + ZIGZAG[k]] = srcBlocks[si + k] * (srcQz ? srcQz[k] : qSrc[ZIGZAG[k]]);
    }
  } else {
    const yPad = new Float64Array(w8 * h8);
    for (let j = 0; j < h8; j++) {
      const sj = Math.min(j, h - 1);
      for (let i = 0; i < w8; i++) yPad[j * w8 + i] = y[sj * w + Math.min(i, w - 1)];
    }
    yCoef = fdctBlocks(yPad, w8, h8);
  }
  const yQ = new Float64Array(nbX * nbY * 64);
  for (let ty = 0; ty < ntY; ty++) for (let tx = 0; tx < ntX; tx++) {
    const by0 = ty * TS / 8, bx0 = tx * TS / 8;
    const by1 = ty + 1 < ntY ? (ty + 1) * TS / 8 : nbY;
    const bx1 = tx + 1 < ntX ? (tx + 1) * TS / 8 : nbX;
    const aqf = aqfMap[ty * ntX + tx];
    const qTile = calcQuantMat(aqf, alphaWeight(aqf, minAqf, maxAqf), qSrc, STD_LUMA);
    for (let by = by0; by < by1; by++) for (let bx = bx0; bx < bx1; bx++) {
      const base = (by * nbX + bx) * 64;
      for (let i = 0; i < 64; i++) {
        yQ[base + i] = roundEven(roundEven(yCoef[base + i] / qTile[i]) * qTile[i] / qFinal[i]);
      }
    }
  }
  const yBlocks = new Int32Array(nbX * nbY * 64);
  for (let n = 0; n < nbX * nbY; n++)
    for (let k = 0; k < 64; k++) yBlocks[n * 64 + k] = yQ[n * 64 + ZIGZAG[k]];

  function chromaBlocks(plane) {
    let ph, pw, p;
    if (subsampling === '4:4:4') {
      ph = h8; pw = w8;
      p = new Float64Array(pw * ph);
      for (let j = 0; j < ph; j++) {
        const sj = Math.min(j, h - 1);
        for (let i = 0; i < pw; i++) p[j * pw + i] = plane[sj * w + Math.min(i, w - 1)];
      }
    } else {
      ph = Math.ceil(h8 / 16) * 8; pw = Math.ceil(w8 / 16) * 8;
      p = new Float64Array(pw * ph);
      for (let j = 0; j < ph; j++) for (let i = 0; i < pw; i++) {
        let sum = 0;
        for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
          const sj = Math.min(j * 2 + dy, h - 1), si = Math.min(i * 2 + dx, w - 1);
          sum += plane[sj * w + si];
        }
        p[j * pw + i] = sum / 4;
      }
    }
    const coef = fdctBlocks(p, pw, ph);
    const out = new Int32Array(coef.length);
    for (let n = 0; n < coef.length / 64; n++)
      for (let k = 0; k < 64; k++)
        out[n * 64 + k] = roundEven(coef[n * 64 + ZIGZAG[k]] / qChromaNew[ZIGZAG[k]]);
    return out;
  }

  const bytes = writeJpeg(w, h, yBlocks, chromaBlocks(cb), chromaBlocks(cr),
    qFinal, qChromaNew, subsampling);
  return { bytes, aqfMap, ntX, ntY };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { compressSmart, readJpegDct, readJpegQtables, ZIGZAG, STD_LUMA, STD_CHROMA };
}
