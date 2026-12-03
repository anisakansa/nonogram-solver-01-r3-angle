// Nonogram solver R3 — belief-propagation (loopy BP) + batched decimation + repair.
// Angle: iterated BP with exact HMM line factors, qualitatively different from the
// exact-search (DP line solving + probing + DFS) that capped at 600k. BP marginals
// combine row AND column evidence globally through message passing; single-line
// marginals alone are near-useless on the 60-70 puzzles (propagation leaves ~99.9%
// of cells unknown), but iterated BP beliefs reach ~97% accuracy with ~99% accuracy
// on the most confident cells, so confident decimation + line propagation + a
// snapshot repair on contradiction can walk to a solution.
//
// Deterministic: no wall-clock, no Math.random. All budgets are work counters
// (BP iterations x cells). Reads MAKEFUN_INPUT_DIR, writes MAKEFUN_OUTPUT_DIR.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------- line DP (exact, linear domain, reused buffers) ----------------
const MAXL = 80;
const MAXK = 40;
const FW = new Float64Array((MAXK + 1) * (MAXL + 1));
const BW = new Float64Array((MAXK + 1) * (MAXL + 1));
const FB = new Uint8Array((MAXK + 1) * (MAXL + 1));
const BB = new Uint8Array((MAXK + 1) * (MAXL + 1));
const PRE_E = new Int32Array(MAXL + 1);
const PRE_F = new Int32Array(MAXL + 1);
const DIFF = new Float64Array(MAXL + 1);
const MARG = new Float64Array(MAXL);

// Total placement count of `line` under `clue` (0 if infeasible); fills MARG with
// per-cell fill probabilities among the placements.
function dpFull(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  for (let i = 0; i < L; i++) {
    PRE_E[i + 1] = PRE_E[i] + (line[i] === 2 ? 1 : 0);
    PRE_F[i + 1] = PRE_F[i] + (line[i] === 1 ? 1 : 0);
  }
  const noE = (a, b) => PRE_E[b] - PRE_E[a] === 0;
  const noF = (a, b) => PRE_F[b] - PRE_F[a] === 0;
  for (let i = 0; i <= L; i++) {
    FW[i] = noF(0, i) ? 1 : 0;
    FB[i] = FW[i] > 0 ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      let b = 0;
      if (i > 0 && line[i - 1] !== 1 && FB[base + i - 1]) {
        v = FW[base + i - 1];
        b = 1;
      }
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) {
          if (FB[s]) {
            v += FW[s];
            b = 1;
          }
        } else if (s >= 1 && line[s - 1] !== 1 && FB[prev + s - 1]) {
          v += FW[prev + s - 1];
          b = 1;
        }
      }
      FW[base + i] = v;
      FB[base + i] = b;
    }
  }
  const total = FB[k * W1 + L] ? FW[k * W1 + L] : 0;
  if (!total) return 0;
  for (let i = 0; i <= L; i++) {
    BW[k * W1 + i] = noF(i, L) ? 1 : 0;
    BB[k * W1 + i] = BW[k * W1 + i] > 0 ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W1;
    const next = (j + 1) * W1;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      let b = 0;
      if (i < L && line[i] !== 1 && BB[base + i + 1]) {
        v = BW[base + i + 1];
        b = 1;
      }
      const e = i + len;
      if (e <= L && noE(i, e)) {
        if (j === k - 1) {
          if (BB[k * W1 + e]) {
            v += BW[k * W1 + e];
            b = 1;
          }
        } else if (e < L && line[e] !== 1 && BB[next + e + 1]) {
          v += BW[next + e + 1];
          b = 1;
        }
      }
      BW[base + i] = v;
      BB[base + i] = b;
    }
  }
  DIFF.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * W1;
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left = 0;
      let lok = false;
      if (j === 0) {
        lok = FB[s] === 1;
        left = FW[s];
      } else if (s >= 1 && line[s - 1] !== 1 && FB[base + s - 1]) {
        lok = true;
        left = FW[base + s - 1];
      }
      if (!lok) continue;
      const e = s + len;
      let right = 0;
      let rok = false;
      if (j === k - 1) {
        rok = BB[k * W1 + e] === 1;
        right = BW[k * W1 + e];
      } else if (e < L && line[e] !== 1 && BB[(j + 1) * W1 + e + 1]) {
        rok = true;
        right = BW[(j + 1) * W1 + e + 1];
      }
      if (!rok) continue;
      const w = left * right;
      DIFF[s] += w;
      DIFF[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += DIFF[c];
    MARG[c] = run / total;
  }
  return total;
}

// ---------------- HMM line factor for BP (weighted, scaled, reused buffers) ----------------
function makePlan(clue) {
  const k = clue.length;
  const off = new Int32Array(k + 1);
  let S = k + 1;
  for (let j = 0; j < k; j++) {
    off[j] = S;
    S += clue[j];
  }
  const fJ = new Int32Array(S);
  const fR = new Int32Array(S);
  {
    let idx = k + 1;
    for (let j = 0; j < k; j++) {
      for (let r = 1; r <= clue[j]; r++) {
        fJ[idx] = j;
        fR[idx] = r;
        idx++;
      }
    }
  }
  const isFilled = new Uint8Array(S);
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j]; r++) isFilled[off[j] + r - 1] = 1;
  }
  const isFinal = new Uint8Array(S);
  isFinal[k] = 1;
  if (k > 0) isFinal[off[k - 1] + clue[k - 1] - 1] = 1;
  return { clue, k, S, off, fJ, fR, isFilled, isFinal };
}

const Abuf = new Float64Array(81 * 80);
const Bbuf = new Float64Array(81 * 80);
const wFbuf = new Float64Array(80);
const wEbuf = new Float64Array(80);

// Weighted factor marginals: post[c] = P(cell c filled | line clue, incoming probs).
// Returns false when the line is infeasible under its fixed cells.
function hmmFactor(line, plan, pin, post) {
  const L = line.length;
  const { clue, k, S, off, fJ, fR, isFilled, isFinal } = plan;
  const A = Abuf;
  const B = Bbuf;
  for (let c = 0; c < L; c++) {
    if (line[c] === 1) {
      wFbuf[c] = 1;
      wEbuf[c] = 0;
    } else if (line[c] === 2) {
      wFbuf[c] = 0;
      wEbuf[c] = 1;
    } else {
      const p = Math.min(0.999999, Math.max(0.000001, pin[c]));
      wFbuf[c] = p;
      wEbuf[c] = 1 - p;
    }
  }
  for (let i = 0; i < (L + 1) * S; i++) A[i] = 0;
  A[0] = 1;
  for (let c = 0; c < L; c++) {
    const prev = c * S;
    const nxt = (c + 1) * S;
    const wf = wFbuf[c];
    const we = wEbuf[c];
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const a = A[prev + s];
      if (a === 0) continue;
      if (s <= k) {
        const e = a * we;
        A[nxt + s] += e;
        sum += e;
        if (s < k) {
          const f = a * wf;
          A[nxt + off[s]] += f;
          sum += f;
        }
      } else {
        const j = fJ[s];
        const r = fR[s];
        if (r < clue[j]) {
          const f = a * wf;
          A[nxt + s + 1] += f;
          sum += f;
        } else {
          const e = a * we;
          A[nxt + j + 1] += e;
          sum += e;
        }
      }
    }
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) A[nxt + s] *= inv;
  }
  for (let i = 0; i < (L + 1) * S; i++) B[i] = 0;
  for (let s = 0; s < S; s++) B[L * S + s] = isFinal[s] ? 1 : 0;
  for (let c = L - 1; c >= 0; c--) {
    const cur = c * S;
    const nxt = (c + 1) * S;
    const wf = wFbuf[c];
    const we = wEbuf[c];
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      if (s <= k) {
        v += we * B[nxt + s];
        if (s < k) v += wf * B[nxt + off[s]];
      } else {
        const j = fJ[s];
        const r = fR[s];
        if (r < clue[j]) v += wf * B[nxt + s + 1];
        else v += we * B[nxt + j + 1];
      }
      B[cur + s] = v;
      sum += v;
    }
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) B[cur + s] *= inv;
  }
  for (let c = 0; c < L; c++) {
    const idx = (c + 1) * S;
    let num = 0;
    let den = 0;
    for (let s = 0; s < S; s++) {
      const v = A[idx + s] * B[idx + s];
      den += v;
      if (isFilled[s]) num += v;
    }
    post[c] = den > 0 ? num / den : 0.5;
  }
  return true;
}

// ---------------- one-puzzle solver: BP + decimation + repair ----------------
function lineClueOf(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === 1) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function solveOne(W, H, rows, cols, opts, budget) {
  const o = opts;
  const stats = { bpIters: 0, rounds: 0, repairs: 0, fixed: 0 };
  const grid = new Uint8Array(W * H);
  let lastBel = null;
  const rowPlans = rows.map(makePlan);
  const colPlans = cols.map(makePlan);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const postBuf = new Float64Array(Math.max(W, H));
  const pinBuf = new Float64Array(Math.max(W, H));
  const lineBuf = new Int8Array(Math.max(W, H));

  function lineMatches(buf, clue, L) {
    const got = lineClueOf(Array.from(buf.subarray(0, L)).map((v) => (v === 1 ? 1 : 0)));
    if (got.length !== clue.length) return false;
    for (let i = 0; i < got.length; i++) if (got[i] !== clue[i]) return false;
    return true;
  }
  function solveLineInto(buf, clue, out, L) {
    const total = dpFull(buf, clue);
    if (!total) return false;
    for (let c = 0; c < L; c++) {
      if (buf[c] !== 0) {
        out[c] = buf[c];
        continue;
      }
      const canF = MARG[c] > 0;
      const canE = MARG[c] < 1;
      if (!canF && !canE) return false;
      out[c] = canF && canE ? 0 : canF ? 1 : 2;
    }
    return true;
  }
  let lastFail = null;
  function propagate(g) {
    lastFail = null;
    rowDirty.fill(1);
    colDirty.fill(1);
    let more = true;
    while (more) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          rowBuf[x] = g[y * W + x];
          if (rowBuf[x] === 0) unk++;
        }
        if (unk === 0) {
          if (!lineMatches(rowBuf, rows[y], W)) {
            lastFail = { isRow: true, idx: y, kind: 'verify' };
            return 'contradiction';
          }
          continue;
        }
        if (!solveLineInto(rowBuf, rows[y], rowOut, W)) {
          lastFail = { isRow: true, idx: y, kind: 'infeasible' };
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            g[y * W + x] = rowOut[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          colBuf[y] = g[y * W + x];
          if (colBuf[y] === 0) unk++;
        }
        if (unk === 0) {
          if (!lineMatches(colBuf, cols[x], H)) {
            lastFail = { isRow: false, idx: x, kind: 'verify' };
            return 'contradiction';
          }
          continue;
        }
        if (!solveLineInto(colBuf, cols[x], colOut, H)) {
          lastFail = { isRow: false, idx: x, kind: 'infeasible' };
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            g[y * W + x] = colOut[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < g.length; i++) if (g[i] === 0) return 'stuck';
    return 'solved';
  }
  function scanFailLine() {
    lastFail = null;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === 0) unk++;
      }
      if (unk === 0) {
        if (!lineMatches(rowBuf, rows[y], W)) {
          lastFail = { isRow: true, idx: y, kind: 'verify' };
          return;
        }
        continue;
      }
      if (dpFull(rowBuf, rows[y]) === 0) {
        lastFail = { isRow: true, idx: y, kind: 'infeasible' };
        return;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === 0) unk++;
      }
      if (unk === 0) {
        if (!lineMatches(colBuf, cols[x], H)) {
          lastFail = { isRow: false, idx: x, kind: 'verify' };
          return;
        }
        continue;
      }
      if (dpFull(colBuf, cols[x]) === 0) {
        lastFail = { isRow: false, idx: x, kind: 'infeasible' };
        return;
      }
    }
  }

  // Prior log-odds. Fixed 0.04 (density ~0.51): the clue-sum density was tried and
  // changed decimation trajectories for the worse (i009's small-batch attempt
  // stopped solving); the fixed prior is the validated configuration.
  const PRIOR = 0.04;
  let msgR = new Float64Array(W * H);
  let msgC = new Float64Array(W * H);
  const newRbuf = new Float64Array(W * H);
  const newCbuf = new Float64Array(W * H);

  function bpRun(iters) {
    for (let it = 0; it < iters; it++) {
      if (budget.used >= budget.limit) return 'budget';
      budget.used += W * H;
      stats.bpIters++;
      const newR = newRbuf;
      const newC = newCbuf;
      for (let y = 0; y < H; y++) {
        let unk = 0;
        for (let x = 0; x < W; x++) {
          lineBuf[x] = grid[y * W + x];
          if (lineBuf[x] === 0) unk++;
        }
        if (unk === 0) {
          for (let x = 0; x < W; x++) newR[y * W + x] = msgR[y * W + x];
          continue;
        }
        for (let x = 0; x < W; x++) {
          pinBuf[x] = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, msgC[y * W + x] + PRIOR))));
        }
        if (!hmmFactor(lineBuf.subarray(0, W), rowPlans[y], pinBuf.subarray(0, W), postBuf)) {
          return 'infeasible';
        }
        for (let x = 0; x < W; x++) {
          const p = Math.min(0.999999, Math.max(0.000001, postBuf[x]));
          const lo = Math.log(p / (1 - p));
          newR[y * W + x] = Math.max(-30, Math.min(30, lo - (msgC[y * W + x] + PRIOR)));
        }
      }
      for (let i = 0; i < W * H; i++) msgR[i] = o.damp * newR[i] + (1 - o.damp) * msgR[i];
      for (let x = 0; x < W; x++) {
        let unk = 0;
        for (let y = 0; y < H; y++) {
          lineBuf[y] = grid[y * W + x];
          if (lineBuf[y] === 0) unk++;
        }
        if (unk === 0) {
          for (let y = 0; y < H; y++) newC[y * W + x] = msgC[y * W + x];
          continue;
        }
        for (let y = 0; y < H; y++) {
          pinBuf[y] = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, msgR[y * W + x] + PRIOR))));
        }
        if (!hmmFactor(lineBuf.subarray(0, H), colPlans[x], pinBuf.subarray(0, H), postBuf)) {
          return 'infeasible';
        }
        for (let y = 0; y < H; y++) {
          const p = Math.min(0.999999, Math.max(0.000001, postBuf[y]));
          const lo = Math.log(p / (1 - p));
          newC[y * W + x] = Math.max(-30, Math.min(30, lo - (msgR[y * W + x] + PRIOR)));
        }
      }
      for (let i = 0; i < W * H; i++) msgC[i] = o.damp * newC[i] + (1 - o.damp) * msgC[i];
    }
    return 'ok';
  }
  function beliefs() {
    const out = new Float64Array(W * H);
    for (let i = 0; i < W * H; i++) {
      const l = msgR[i] + msgC[i] + PRIOR;
      out[i] = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, l))));
    }
    return out;
  }
  function verifyGrid(g) {
    for (let y = 0; y < H; y++) {
      const got = lineClueOf(Array.from(g.subarray(y * W, (y + 1) * W)).map((v) => (v === 1 ? 1 : 0)));
      if (JSON.stringify(got) !== JSON.stringify(rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      const got = lineClueOf(Array.from({ length: H }, (_, y) => (g[y * W + x] === 1 ? 1 : 0)));
      if (JSON.stringify(got) !== JSON.stringify(cols[x])) return false;
    }
    return true;
  }

  const history = [];
  const triedFlips = new Set();
  let needReset = false;

  function repair() {
    while (stats.repairs < o.maxRepairs) {
      stats.repairs++;
      if (!lastFail) scanFailLine();
      const fl = lastFail;
      if (!fl) return false;
      let best = null;
      for (let i = 0; i < history.length; i++) {
        for (const c of history[i].cells) {
          const inLine = fl.isRow ? Math.floor(c.cell / W) === fl.idx : c.cell % W === fl.idx;
          if (!inLine) continue;
          const key = c.cell + ':' + c.val;
          if (triedFlips.has(key)) continue;
          if (!best || c.conf < best.conf) {
            best = { cell: c.cell, val: c.val, conf: c.conf, batch: i };
          }
        }
      }
      if (best) {
        triedFlips.add(best.cell + ':' + best.val);
        const h = history[best.batch];
        grid.set(h.snap);
        const newCells = h.cells.map((d) =>
          d.cell === best.cell ? { cell: d.cell, val: d.val === 1 ? 2 : 1, conf: d.conf } : d,
        );
        for (const d of newCells) grid[d.cell] = d.val;
        history.length = best.batch;
        history.push({ snap: h.snap, cells: newCells, tried: new Set() });
        const st = propagate(grid);
        if (st !== 'contradiction') {
          needReset = true;
          return true;
        }
        continue;
      }
      if (history.length === 0) return false;
      const h = history.pop();
      grid.set(h.snap);
      const st = propagate(grid);
      if (st !== 'contradiction') {
        needReset = true;
        return true;
      }
    }
    return false;
  }

  for (let round = 1; round <= o.maxRounds; round++) {
    stats.rounds = round;
    if (needReset) {
      msgR = new Float64Array(W * H);
      msgC = new Float64Array(W * H);
      needReset = false;
    }
    const r = bpRun(round === 1 ? o.firstIters : o.laterIters);
    if (r === 'budget') return { grid, beliefs: lastBel, status: 'fail-budget', stats };
    if (r === 'infeasible') {
      if (!repair()) return { grid, beliefs: lastBel, status: 'fail-contradiction', stats };
      continue;
    }
    const bel = beliefs();
    lastBel = bel;
    const cand = [];
    for (let i = 0; i < W * H; i++) {
      if (grid[i] === 0) cand.push({ i, p: bel[i], conf: Math.abs(bel[i] - 0.5) });
    }
    if (cand.length === 0) {
      return verifyGrid(grid)
        ? { grid, beliefs: bel, status: 'solved', stats }
        : { grid, beliefs: bel, status: 'fail-verify', stats };
    }
    cand.sort((a, b) => b.conf - a.conf || a.i - b.i);
    const take = cand.slice(0, o.batch);
    const snap = grid.slice();
    const cells = [];
    for (const c of take) {
      const v = c.p >= 0.5 ? 1 : 2;
      grid[c.i] = v;
      cells.push({ cell: c.i, val: v, conf: c.conf });
    }
    stats.fixed += take.length;
    history.push({ snap, cells, tried: new Set() });
    const st = propagate(grid);
    if (st === 'contradiction') {
      if (!repair()) return { grid, beliefs: lastBel, status: 'fail-contradiction', stats };
      continue;
    }
    if (st === 'solved') {
      return verifyGrid(grid)
        ? { grid, beliefs: bel, status: 'solved', stats }
        : { grid, beliefs: bel, status: 'fail-verify', stats };
    }
  }
  return { grid, beliefs: lastBel, status: 'fail-round-cap', stats };
}

// ---------------- driver: phases across the set, one global work budget ----------------
// Budget unit: BP iterations x cells. 18,000,000 ~= ~45 s on the dev machine for
// the practice set; the wall is 60 s and work (not wall-clock) is what is budgeted,
// so a harder scored set still finishes inside the wall.
const BUDGET_LIMIT = 18000000;
// Phase B (small-batch retry) gets at most 4.5M cell-iters of the budget; the rest
// is reserved for phase C, which is the attempt that actually solves the 60-70
// puzzles. Without the cap, phase B burns the whole budget on failing retries.
const PHASE_B_LIMIT = 5000000;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const parse = (s) => (s === '0' ? [] : s.split(' ').map(Number));
  const rows = lines.slice(1, 1 + H).map(parse);
  const cols = lines.slice(1 + H, 1 + H + W).map(parse);
  return { W, H, rows, cols };
}

function fallbackGrid(W, H, grid, bel) {
  const out = new Array(H);
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (grid[i] === 1) row += '#';
      else if (grid[i] === 2) row += '.';
      else row += bel && bel[i] >= 0.5 ? '#' : '.';
    }
    out[y] = row;
  }
  return out.join('\n') + '\n';
}

function gridText(W, H, grid) {
  const out = new Array(H);
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === 1 ? '#' : '.';
    out[y] = row;
  }
  return out.join('\n') + '\n';
}

const ATTEMPT_A = { batch: 60, firstIters: 30, laterIters: 12, maxRounds: 45, maxRepairs: 20, damp: 0.7 };
const ATTEMPT_B = { batch: 20, firstIters: 30, laterIters: 12, maxRounds: 80, maxRepairs: 20, damp: 0.7 };
const ATTEMPT_C = { batch: 40, firstIters: 60, laterIters: 40, maxRounds: 60, maxRepairs: 30, damp: 0.35 };

const ids = readdirSync(INPUT).sort();
const puzzles = ids.map((id) => {
  const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  return { id, ...p, solved: false, text: null, lastFailKind: null };
});
const budget = { limit: BUDGET_LIMIT, used: 0 };

function runAttempt(p, attempt) {
  if (budget.used >= budget.limit) return null;
  const res = solveOne(p.W, p.H, p.rows, p.cols, attempt, budget);
  if (res.status === 'solved') {
    p.solved = true;
    p.text = gridText(p.W, p.H, res.grid);
  } else {
    p.lastFailKind = res.status;
    // Keep the best-effort grid for the fallback output.
    p.text = fallbackGrid(p.W, p.H, res.grid, res.beliefs);
  }
  p.aRounds = res.stats.rounds;
  return res;
}

// Phase A on every puzzle (cheap; solves the small/medium ones outright).
for (const p of puzzles) runAttempt(p, ATTEMPT_A);
// Phase B on unsolved puzzles whose attempt A ended in contradiction (thrashing
// under a big batch); a small batch changes the trajectory. Ordered by how early
// attempt A failed (earliest contradictions first) and capped, so the budget is
// not spent on the hopeless late failures before the promising early ones.
{
  const phaseBStart = budget.used;
  budget.limit = Math.min(BUDGET_LIMIT, phaseBStart + PHASE_B_LIMIT);
  const cands = puzzles
    .filter((p) => !p.solved && p.lastFailKind === 'fail-contradiction')
    .sort((a, b) => a.aRounds - b.aRounds || a.id.localeCompare(b.id));
  for (const p of cands) runAttempt(p, ATTEMPT_B);
  budget.limit = BUDGET_LIMIT;
}
// Phase C (well-converged BP, small damping) on the still-unsolved large puzzles.
for (const p of puzzles) {
  if (!p.solved && p.W * p.H >= 1500) runAttempt(p, ATTEMPT_C);
}
// Any puzzle still unsolved keeps its phase-A fallback text (always valid format).
for (const p of puzzles) {
  if (p.text === null) {
    const g = new Uint8Array(p.W * p.H);
    p.text = fallbackGrid(p.W, p.H, g, null);
  }
  mkdirSync(join(OUTPUT, p.id), { recursive: true });
  writeFileSync(join(OUTPUT, p.id, 'solution.txt'), p.text);
}
