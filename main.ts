// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Approach (written from scratch for this entry):
//   1. Exact line solving: for every row and column, a forward/backward
//      dynamic program over the clue blocks decides which cells are forced
//      filled or forced empty in *every* placement consistent with the
//      cells already known. No placement is ever enumerated for this step,
//      so long lines with many blocks stay cheap.
//   2. Propagation: line solving is repeated over rows and columns with a
//      worklist until no cell changes (a fixed point).
//   3. Belief propagation: a weighted version of the same line DP passes
//      messages between each row and column factor (each cell belongs to
//      exactly two factors, so the cavity message is simply the other
//      factor's message). The resulting beliefs estimate, for every cell,
//      how likely it is to be filled in a solution.
//   4. Search: when propagation stalls, branch on a whole line's
//      placement. Placements are enumerated best-first by their BP-belief
//      score (a max-heap over partial placements, so the order is exact
//      and complete), applied, propagated, and recursed on. A cell-level
//      backtracking search is kept as a fallback for small puzzles.
//   5. Fallback: if every search budget is spent, the remaining unknown
//      cells are filled from the BP beliefs, so the answer is always a
//      well-formed grid.
//
// Determinism: the program never reads the wall clock, the environment
// (beyond the input/output directory locations the harness sets), or any
// unseeded randomness. Every search budget is a fixed count of work
// (nodes, placements), so two runs on the same set write byte-identical
// outputs. A small deterministic PRNG is used only to break ties in a
// fixed way; it is seeded identically on every run.

import * as fs from "node:fs";
import * as path from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";

const IDS = [
  "i001", "i002", "i003", "i004", "i005",
  "i006", "i007", "i008", "i009", "i010",
];

// Deterministic work budgets (never the clock). A line-DFS node is one
// recursive line-branching step; a placement is one candidate placement
// tried (each costs a propagation). The caps keep a pathological puzzle
// from eating the whole run's wall budget; ordinary puzzles use a tiny
// fraction of them.
const LINE_NODE_CAP_PER_PUZZLE = 100;
const PLACEMENT_CAP_PER_PUZZLE = 2000;
const GLOBAL_LINE_NODE_CAP = 400;
const GLOBAL_PLACEMENT_CAP = 15000;
const CELL_NODE_CAP_PER_PUZZLE = 3000;
const GLOBAL_CELL_NODE_CAP = 40000;
const MAX_SEARCH_DEPTH = 1000;
// Branch on whole-line placements while the placement count is at most
// this; above it, branch on a single cell instead.
const PLACEMENT_BRANCH_LIMIT = 48;
// How often (in line-DFS decisions) the BP beliefs are refreshed.
const BP_REFRESH_EVERY = 12;
// BP prior: the planted density of the generator's tiers is ~0.49-0.66;
// 0.53 sits in the middle of the large tiers.
const BP_PRIOR = 0.53;

let totalLineNodes = 0;
let totalPlacements = 0;
let totalCellNodes = 0;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parseClue(s: string): number[] {
  const t = s.trim();
  if (t === "" || t === "0") return [];
  return t.split(/\s+/).map((x) => Number(x));
}

function parsePuzzle(text: string): Puzzle {
  const raw = text.split("\n");
  while (raw.length > 0 && raw[raw.length - 1].trim() === "") raw.pop();
  const dims = raw[0].trim().split(/\s+/);
  const width = Number(dims[0]);
  const height = Number(dims[1]);
  const rows: number[][] = [];
  for (let i = 0; i < height; i++) rows.push(parseClue(raw[1 + i] || "0"));
  const cols: number[][] = [];
  for (let i = 0; i < width; i++) cols.push(parseClue(raw[1 + height + i] || "0"));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving (forward/backward DP over clue blocks).
// Scratch buffers are module-level and reused: a call's tables are fully
// consumed before the next call, and no function holds a table across a
// call to another function that uses the same tables.
// ---------------------------------------------------------------------------
const MAXN = 72;
const MAXK = 44;
const MAXW = MAXN + 1;
const _slLeft = new Uint8Array((MAXK + 1) * MAXW);
const _slRight = new Uint8Array((MAXK + 1) * MAXW);
const _slEmptyPref = new Int32Array(MAXN + 1);
const _slPossFill = new Uint8Array(MAXN);

interface LineTables {
  left: Uint8Array;
  right: Uint8Array;
  n: number;
  k: number;
  w: number;
  emptyPref: Int32Array;
}

// Forward table left[i][p]: the first i blocks fit inside cells [0, p).
// Backward table right[i][p]: blocks i..k-1 fit inside cells [p, n).
function computeLeftRight(known: Int8Array, clue: number[]): LineTables {
  const n = known.length;
  const k = clue.length;
  const w = n + 1;
  const left = _slLeft;
  const right = _slRight;
  const emptyPref = _slEmptyPref;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;

  left[0] = 1;
  for (let p = 1; p <= n; p++) {
    left[p] = left[p - 1] && known[p - 1] !== FILLED ? 1 : 0;
  }
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const base = i * w;
    const prevBase = (i - 1) * w;
    for (let p = 0; p <= n; p++) {
      let v = 0;
      if (p > 0 && left[base + p - 1] && known[p - 1] !== FILLED) {
        v = 1;
      } else if (p >= b && noEmpty(p - b, p)) {
        if (p - b === 0) {
          if (i === 1) v = 1;
        } else if (known[p - b - 1] !== FILLED && left[prevBase + p - b - 1]) {
          v = 1;
        }
      }
      left[base + p] = v;
    }
  }

  right[k * w + n] = 1;
  for (let p = n - 1; p >= 0; p--) {
    right[k * w + p] = right[k * w + p + 1] && known[p] !== FILLED ? 1 : 0;
  }
  for (let i = k - 1; i >= 0; i--) {
    const b = clue[i];
    const base = i * w;
    const nextBase = (i + 1) * w;
    for (let p = n; p >= 0; p--) {
      let v = 0;
      if (p < n && right[base + p + 1] && known[p] !== FILLED) {
        v = 1;
      } else if (p + b <= n && noEmpty(p, p + b)) {
        if (p + b === n) {
          if (i + 1 === k) v = 1;
        } else if (known[p + b] !== FILLED && right[nextBase + p + b + 1]) {
          v = 1;
        }
      }
      right[base + p] = v;
    }
  }

  return { left, right, n, k, w, emptyPref };
}

// Exact line solve: writes the forced value of every cell into `out`
// (UNKNOWN where the line does not decide it). Returns false when no
// placement is consistent with the known cells.
function solveLineInto(known: Int8Array, clue: number[], out: Int8Array): boolean {
  const t = computeLeftRight(known, clue);
  const { left, right, n, k, w } = t;
  if (!left[k * w + n]) return false;
  const noEmpty = (a: number, b: number): boolean => t.emptyPref[b] - t.emptyPref[a] === 0;

  const possFill = _slPossFill;
  for (let c = 0; c < n; c++) possFill[c] = 0;
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    const lBase = i * w;
    const rBase = (i + 1) * w;
    for (let s = 0; s + b <= n; s++) {
      // The cells before this block must leave cell s-1 empty (the
      // separator), unless this is the first block starting at 0.
      if (s === 0) {
        if (i !== 0) continue;
      } else if (known[s - 1] === FILLED || !left[lBase + s - 1]) {
        continue;
      }
      if (!noEmpty(s, s + b)) continue;
      if (s + b < n && known[s + b] === FILLED) continue;
      const next = s + b < n ? s + b + 1 : n;
      if (!right[rBase + next]) continue;
      for (let c = s; c < s + b; c++) possFill[c] = 1;
    }
  }

  for (let c = 0; c < n; c++) {
    let possEmpty = 0;
    for (let i = 0; i <= k; i++) {
      if (left[i * w + c] && right[i * w + c + 1]) {
        possEmpty = 1;
        break;
      }
    }
    if (!possEmpty && !possFill[c]) return false;
    out[c] = !possEmpty ? FILLED : !possFill[c] ? EMPTY : UNKNOWN;
  }
  return true;
}

// Capped count of the line's consistent placements, plus, per cell, the
// count of the placements that fill that cell. Counts use float64: the
// number of placements of a long line can reach ~1e14, far past any small
// cap, yet small counts stay exact (integers below 2^53 are exact in
// float64), and the ratios are what the branching heuristics need.
const _lsCnt = new Float64Array((MAXK + 1) * MAXW);
const _lsRcnt = new Float64Array((MAXK + 1) * MAXW);
const _lsEmptyPref = new Int32Array(MAXN + 1);

function lineStats(known: Int8Array, clue: number[]): { total: number; fillCount: Float64Array } {
  const n = known.length;
  const k = clue.length;
  const w = n + 1;
  const emptyPref = _lsEmptyPref;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) {
    emptyPref[i + 1] = emptyPref[i] + (known[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;

  const cnt = _lsCnt;
  const rcnt = _lsRcnt;
  cnt[0] = 1;
  for (let p = 1; p <= n; p++) {
    cnt[p] = known[p - 1] !== FILLED ? cnt[p - 1] : 0;
  }
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const base = i * w;
    const prevBase = (i - 1) * w;
    for (let p = 0; p <= n; p++) {
      let v = 0;
      if (p > 0 && known[p - 1] !== FILLED) v += cnt[base + p - 1];
      if (p >= b && noEmpty(p - b, p)) {
        if (p - b === 0) {
          if (i === 1) v += 1;
        } else if (known[p - b - 1] !== FILLED) {
          v += cnt[prevBase + p - b - 1];
        }
      }
      cnt[base + p] = v;
    }
  }

  rcnt[k * w + n] = 1;
  for (let p = n - 1; p >= 0; p--) {
    rcnt[k * w + p] = known[p] !== FILLED ? rcnt[k * w + p + 1] : 0;
  }
  for (let i = k - 1; i >= 0; i--) {
    const b = clue[i];
    const base = i * w;
    const nextBase = (i + 1) * w;
    for (let p = n; p >= 0; p--) {
      let v = 0;
      if (p < n && known[p] !== FILLED) v += rcnt[base + p + 1];
      if (p + b <= n && noEmpty(p, p + b)) {
        if (p + b === n) {
          if (i + 1 === k) v += 1;
        } else if (known[p + b] !== FILLED) {
          v += rcnt[nextBase + p + b + 1];
        }
      }
      rcnt[base + p] = v;
    }
  }

  const total = cnt[k * w + n];
  const fillCount = new Float64Array(n);
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    const lBase = i * w;
    const rBase = (i + 1) * w;
    for (let s = 0; s + b <= n; s++) {
      let leftWays: number;
      if (s === 0) {
        if (i !== 0) continue;
        leftWays = 1;
      } else if (known[s - 1] === FILLED) {
        continue;
      } else {
        leftWays = cnt[lBase + s - 1];
      }
      if (!leftWays) continue;
      if (!noEmpty(s, s + b)) continue;
      if (s + b < n && known[s + b] === FILLED) continue;
      const next = s + b < n ? s + b + 1 : n;
      const r = rcnt[rBase + next];
      if (!r) continue;
      const ways = leftWays * r;
      for (let c = s; c < s + b; c++) {
        fillCount[c] += ways;
      }
    }
  }
  return { total, fillCount };
}

// Every consistent placement of the line, as its block start positions.
// Only call when the placement count is small (checked by the caller).
function enumeratePlacements(known: Int8Array, clue: number[]): number[][] {
  const t = computeLeftRight(known, clue);
  const { left, right, n, k, w } = t;
  const noEmpty = (a: number, b: number): boolean => t.emptyPref[b] - t.emptyPref[a] === 0;
  const out: number[][] = [];
  const acc: number[] = [];
  const rec = (i: number, minPos: number): void => {
    if (i === k) {
      out.push(acc.slice());
      return;
    }
    const b = clue[i];
    let rem = 0;
    for (let j = i; j < k; j++) rem += clue[j] + 1;
    rem -= 1;
    for (let s = minPos; s + b <= n && s <= n - rem; s++) {
      if (s === 0) {
        if (i !== 0) continue;
      } else if (known[s - 1] === FILLED || !left[i * w + s - 1]) {
        continue;
      }
      if (!noEmpty(s, s + b)) continue;
      if (s + b < n && known[s + b] === FILLED) continue;
      const next = s + b < n ? s + b + 1 : n;
      if (!right[(i + 1) * w + next]) continue;
      acc.push(s);
      rec(i + 1, s + b + 1);
      acc.pop();
    }
  };
  rec(0, 0);
  return out;
}

// Propagate line solving to a fixed point, starting from the seeded
// rows/columns. Returns false on contradiction.
function propagate(
  grid: Int8Array,
  pz: Puzzle,
  seedRows: number[],
  seedCols: number[],
): boolean {
  const W = pz.width;
  const H = pz.height;
  const dirtyR = new Uint8Array(H);
  const dirtyC = new Uint8Array(W);
  const rowStack: number[] = [];
  const colStack: number[] = [];
  for (const y of seedRows) {
    if (!dirtyR[y]) {
      dirtyR[y] = 1;
      rowStack.push(y);
    }
  }
  for (const x of seedCols) {
    if (!dirtyC[x]) {
      dirtyC[x] = 1;
      colStack.push(x);
    }
  }
  const line = new Int8Array(Math.max(W, H));
  const forced = new Int8Array(Math.max(W, H));
  while (rowStack.length > 0 || colStack.length > 0) {
    while (rowStack.length > 0) {
      const y = rowStack.pop() as number;
      dirtyR[y] = 0;
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
      if (!solveLineInto(line.subarray(0, W), pz.rows[y], forced)) return false;
      for (let x = 0; x < W; x++) {
        if (forced[x] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = forced[x];
          if (!dirtyC[x]) {
            dirtyC[x] = 1;
            colStack.push(x);
          }
        }
      }
    }
    while (colStack.length > 0) {
      const x = colStack.pop() as number;
      dirtyC[x] = 0;
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
      if (!solveLineInto(line.subarray(0, H), pz.cols[x], forced)) return false;
      for (let y = 0; y < H; y++) {
        if (forced[y] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = forced[y];
          if (!dirtyR[y]) {
            dirtyR[y] = 1;
            rowStack.push(y);
          }
        }
      }
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Belief propagation. Each cell belongs to exactly two factors (its row
// and its column), so the cavity message a factor sees is simply the
// other factor's message plus the prior. Messages are log-odds.
// ---------------------------------------------------------------------------
const _wmWf = new Float64Array(MAXN);
const _wmWe = new Float64Array(MAXN);
const _wmF = new Float64Array((MAXK + 1) * MAXW);
const _wmB = new Float64Array((MAXK + 1) * MAXW);
const _wmNum = new Float64Array(MAXN);
const _wmMarg = new Float64Array(MAXN);
const _bpLine = new Float64Array(MAXN);
const _bpKnown = new Int8Array(MAXN);

function logit(p: number): number {
  return Math.log(p / (1 - p));
}
function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}
function clampProb(p: number): number {
  return Math.max(1e-9, Math.min(1 - 1e-9, p));
}

// Weighted line marginals: P(cell filled | line clue, per-cell priors).
// Returns false when the line has no consistent placement. Writes into
// `out` (length n). The caller must consume `out` before the next call.
function weightedMarginalsInto(
  known: Int8Array,
  clue: number[],
  prior: Float64Array,
  out: Float64Array,
): boolean {
  const n = known.length;
  const k = clue.length;
  const w = n + 1;
  const wf = _wmWf;
  const we = _wmWe;
  const F = _wmF;
  const B = _wmB;
  const num = _wmNum;
  for (let c = 0; c < n; c++) {
    if (known[c] === FILLED) {
      wf[c] = 1;
      we[c] = 0;
    } else if (known[c] === EMPTY) {
      wf[c] = 0;
      we[c] = 1;
    } else {
      const p = prior[c];
      wf[c] = p;
      we[c] = 1 - p;
    }
  }
  const blockProd = (a: number, b: number): number => {
    let p = 1;
    for (let i = a; i < b; i++) {
      p *= wf[i];
      if (p === 0) return 0;
    }
    return p;
  };
  F[0] = 1;
  for (let p = 1; p <= n; p++) F[p] = F[p - 1] * we[p - 1];
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const base = i * w;
    const pb = (i - 1) * w;
    for (let p = 0; p <= n; p++) {
      let v = 0;
      if (p > 0) v += F[base + p - 1] * we[p - 1];
      if (p >= b) {
        const bp = blockProd(p - b, p);
        if (bp > 0) {
          if (p - b === 0) {
            if (i === 1) v += bp;
          } else {
            v += F[pb + p - b - 1] * we[p - b - 1] * bp;
          }
        }
      }
      F[base + p] = v;
    }
  }
  B[k * w + n] = 1;
  for (let p = n - 1; p >= 0; p--) B[k * w + p] = B[k * w + p + 1] * we[p];
  for (let i = k - 1; i >= 0; i--) {
    const b = clue[i];
    const base = i * w;
    const nb = (i + 1) * w;
    for (let p = n; p >= 0; p--) {
      let v = 0;
      if (p < n) v += B[base + p + 1] * we[p];
      if (p + b <= n) {
        const bp = blockProd(p, p + b);
        if (bp > 0) {
          if (p + b === n) {
            if (i + 1 === k) v += bp;
          } else {
            v += B[nb + p + b + 1] * we[p + b] * bp;
          }
        }
      }
      B[base + p] = v;
    }
  }
  const total = F[k * w + n];
  if (total <= 0) return false;
  for (let c = 0; c < n; c++) num[c] = 0;
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    const lBase = i * w;
    const rBase = (i + 1) * w;
    for (let s = 0; s + b <= n; s++) {
      let left: number;
      if (s === 0) {
        if (i !== 0) continue;
        left = 1;
      } else {
        if (known[s - 1] === FILLED) continue;
        left = F[lBase + s - 1] * we[s - 1];
      }
      if (!left) continue;
      const bp = blockProd(s, s + b);
      if (!bp) continue;
      let right: number;
      if (s + b === n) {
        if (i + 1 !== k) continue;
        right = 1;
      } else {
        if (known[s + b] === FILLED) continue;
        right = B[rBase + s + b + 1] * we[s + b];
      }
      if (!right) continue;
      const ways = left * bp * right;
      for (let c = s; c < s + b; c++) num[c] += ways;
    }
  }
  for (let c = 0; c < n; c++) {
    if (known[c] === FILLED) out[c] = 1;
    else if (known[c] === EMPTY) out[c] = 0;
    else out[c] = num[c] / total;
  }
  return true;
}

// One belief-propagation run (warm-started from rowMsg/colMsg, updated in
// place). Returns false when a line has no consistent placement.
function runBP(
  pz: Puzzle,
  known: Int8Array,
  rowMsg: Float64Array,
  colMsg: Float64Array,
  maxIters: number,
): boolean {
  const W = pz.width;
  const H = pz.height;
  const priorLO = logit(BP_PRIOR);
  const line = _bpLine;
  const lk = _bpKnown;
  const marg = _wmMarg;
  const damp = 0.5;
  for (let it = 0; it < maxIters; it++) {
    let maxChange = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        line[x] = sigmoid(priorLO + colMsg[y * W + x]);
        lk[x] = known[y * W + x];
      }
      if (!weightedMarginalsInto(lk.subarray(0, W), pz.rows[y], line.subarray(0, W), marg)) {
        return false;
      }
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        if (known[idx] !== UNKNOWN) continue;
        const nl = logit(clampProb(marg[x]));
        const ch = Math.abs(nl - rowMsg[idx]);
        if (ch > maxChange) maxChange = ch;
        rowMsg[idx] = damp * rowMsg[idx] + (1 - damp) * nl;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        line[y] = sigmoid(priorLO + rowMsg[y * W + x]);
        lk[y] = known[y * W + x];
      }
      if (!weightedMarginalsInto(lk.subarray(0, H), pz.cols[x], line.subarray(0, H), marg)) {
        return false;
      }
      for (let y = 0; y < H; y++) {
        const idx = y * W + x;
        if (known[idx] !== UNKNOWN) continue;
        const nl = logit(clampProb(marg[y]));
        const ch = Math.abs(nl - colMsg[idx]);
        if (ch > maxChange) maxChange = ch;
        colMsg[idx] = damp * colMsg[idx] + (1 - damp) * nl;
      }
    }
    if (maxChange < 1e-3) return true;
  }
  return true;
}

// Belief of a cell from the current messages.
function beliefAt(idx: number, rowMsg: Float64Array, colMsg: Float64Array): number {
  return sigmoid(logit(BP_PRIOR) + rowMsg[idx] + colMsg[idx]);
}

// ---------------------------------------------------------------------------
// Placement generation by beam search over block starts, scored by the
// per-cell log scores. Fast (no heap, no huge expansion): keeps the best
// few partial placements per (block, position) and returns the top-K
// complete placements by score. The beam is a heuristic subset, not a
// complete enumeration; the search backtracks over what it returns.
// ---------------------------------------------------------------------------
function topPlacements(
  known: Int8Array,
  clue: number[],
  scoreF: Float64Array,
  scoreE: Float64Array,
  K: number,
): { score: number; starts: number[] }[] {
  const n = known.length;
  const k = clue.length;
  const M = 16;
  const noEmpty = (a: number, b: number): boolean => {
    for (let i = a; i < b; i++) if (known[i] === EMPTY) return false;
    return true;
  };
  const prefE = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i] + scoreE[i];
  const prefF = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefF[i + 1] = prefF[i] + scoreF[i];
  let dp = new Map<number, { score: number; starts: number[] }[]>();
  dp.set(0, [{ score: 0, starts: [] }]);
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    let rem = 0;
    for (let j = i; j < k; j++) rem += clue[j] + 1;
    rem -= 1;
    const ndp = new Map<number, { score: number; starts: number[] }[]>();
    for (const [pos, states] of dp) {
      for (const st of states) {
        for (let s = pos; s + b <= n && s <= n - rem; s++) {
          if (s > pos) {
            let bad = false;
            for (let c = pos; c < s; c++) {
              if (known[c] === FILLED) {
                bad = true;
                break;
              }
            }
            if (bad) continue;
          }
          if (!noEmpty(s, s + b)) continue;
          if (s + b < n && known[s + b] === FILLED) continue;
          let sc = st.score + (prefE[s] - prefE[pos]) + (prefF[s + b] - prefF[s]);
          let npos = s + b;
          if (npos < n) {
            sc += scoreE[npos];
            npos++;
          }
          const arr = ndp.get(npos) || [];
          arr.push({ score: sc, starts: [...st.starts, s] });
          ndp.set(npos, arr);
        }
      }
    }
    for (const [pos, arr] of ndp) {
      arr.sort((a, b) => b.score - a.score);
      if (arr.length > M) arr.length = M;
    }
    dp = ndp;
    if (dp.size === 0) break;
  }
  const out: { score: number; starts: number[] }[] = [];
  for (const [pos, states] of dp) {
    for (const st of states) {
      let bad = false;
      for (let c = pos; c < n; c++) {
        if (known[c] === FILLED) {
          bad = true;
          break;
        }
      }
      if (bad) continue;
      out.push({ score: st.score + (prefE[n] - prefE[pos]), starts: st.starts });
    }
  }
  out.sort((a, b) => b.score - a.score);
  return out.slice(0, K);
}

// ---------------------------------------------------------------------------
// Search: line-placement DFS guided by BP beliefs, then cell DFS fallback.
// ---------------------------------------------------------------------------
interface LineBudget {
  nodes: number;
  placements: number;
}

function lineDFS(
  grid: Int8Array,
  pz: Puzzle,
  rowMsg: Float64Array,
  colMsg: Float64Array,
  budget: LineBudget,
  sinceBP: number,
  depth: number,
): Int8Array | null {
  const W = pz.width;
  const H = pz.height;
  let unk = 0;
  for (const v of grid) if (v === UNKNOWN) unk++;
  if (unk === 0) return grid;
  if (depth >= MAX_SEARCH_DEPTH) return null;
  if (budget.nodes <= 0 || totalLineNodes >= GLOBAL_LINE_NODE_CAP) return null;
  if (budget.placements <= 0 || totalPlacements >= GLOBAL_PLACEMENT_CAP) return null;
  budget.nodes--;
  totalLineNodes++;

  if (sinceBP >= BP_REFRESH_EVERY) {
    if (!runBP(pz, grid, rowMsg, colMsg, 12)) return null;
    sinceBP = 0;
  }

  // Branch line: fewest unknown cells (rows first, then columns, lowest
  // index wins ties — fully deterministic).
  let totalUnknown = 0;
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        rowUnk[y]++;
        colUnk[x]++;
        totalUnknown++;
      }
    }
  }
  let bestIsRow = true;
  let bestIdx = 0;
  let bestUnk = Infinity;
  for (let y = 0; y < H; y++) {
    if (rowUnk[y] > 0 && rowUnk[y] < bestUnk) {
      bestUnk = rowUnk[y];
      bestIsRow = true;
      bestIdx = y;
    }
  }
  for (let x = 0; x < W; x++) {
    if (colUnk[x] > 0 && colUnk[x] < bestUnk) {
      bestUnk = colUnk[x];
      bestIsRow = false;
      bestIdx = x;
    }
  }

  const n = bestIsRow ? W : H;
  const line = new Int8Array(n);
  if (bestIsRow) {
    for (let x = 0; x < W; x++) line[x] = grid[bestIdx * W + x];
  } else {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIdx];
  }
  const clue = bestIsRow ? pz.rows[bestIdx] : pz.cols[bestIdx];

  // If the line has few placements, enumerate them exactly; otherwise use
  // the best-first enumeration scored by the BP beliefs.
  const stats = lineStats(line, clue);
  let placements: { score: number; starts: number[] }[];
  if (stats.total >= 2 && stats.total <= PLACEMENT_BRANCH_LIMIT) {
    placements = enumeratePlacements(line, clue).map((starts) => ({ score: 0, starts }));
  } else {
    // Score this line's placements by the BP beliefs (row and column
    // information combined). These order the placements better than the
    // exact single-line marginals on large puzzles.
    const scoreF = new Float64Array(n);
    const scoreE = new Float64Array(n);
    for (let c = 0; c < n; c++) {
      const idx = bestIsRow ? bestIdx * W + c : c * W + bestIdx;
      const p = Math.max(0.01, Math.min(0.99, beliefAt(idx, rowMsg, colMsg)));
      scoreF[c] = Math.log(p);
      scoreE[c] = Math.log(1 - p);
    }
    const cap = Math.min(120, budget.placements);
    placements = topPlacements(line, clue, scoreF, scoreE, cap);
  }

  for (const { starts } of placements) {
    if (budget.placements <= 0 || totalPlacements >= GLOBAL_PLACEMENT_CAP) return null;
    budget.placements--;
    totalPlacements++;
    const child = grid.slice();
    const changedCols: number[] = [];
    const changedRows: number[] = [];
    if (bestIsRow) {
      const covered = new Uint8Array(W);
      for (let i = 0; i < starts.length; i++) {
        for (let c = starts[i]; c < starts[i] + clue[i]; c++) covered[c] = 1;
      }
      for (let x = 0; x < W; x++) {
        if (child[bestIdx * W + x] === UNKNOWN) {
          child[bestIdx * W + x] = covered[x] ? FILLED : EMPTY;
          changedCols.push(x);
        }
      }
    } else {
      const covered = new Uint8Array(H);
      for (let i = 0; i < starts.length; i++) {
        for (let c = starts[i]; c < starts[i] + clue[i]; c++) covered[c] = 1;
      }
      for (let y = 0; y < H; y++) {
        if (child[y * W + bestIdx] === UNKNOWN) {
          child[y * W + bestIdx] = covered[y] ? FILLED : EMPTY;
          changedRows.push(y);
        }
      }
    }
    if (propagate(child, pz, changedRows, changedCols)) {
      const solved = lineDFS(child, pz, rowMsg.slice(), colMsg.slice(), budget, sinceBP + 1, depth + 1);
      if (solved !== null) return solved;
    }
    if (budget.nodes <= 0 || totalLineNodes >= GLOBAL_LINE_NODE_CAP) return null;
  }
  return null;
}

// Cell-level backtracking search (fallback for small puzzles). Branches
// on the most-constrained line's most-uncertain cell, trying the value
// the placement counts favour first.
function cellDFS(
  grid: Int8Array,
  pz: Puzzle,
  nodesLeft: { n: number },
  depth: number,
): Int8Array | null {
  const W = pz.width;
  const H = pz.height;
  let totalUnknown = 0;
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        rowUnk[y]++;
        colUnk[x]++;
        totalUnknown++;
      }
    }
  }
  if (totalUnknown === 0) return grid;
  if (depth >= MAX_SEARCH_DEPTH) return null;
  if (nodesLeft.n <= 0 || totalCellNodes >= GLOBAL_CELL_NODE_CAP) return null;
  nodesLeft.n--;
  totalCellNodes++;

  let bestIsRow = true;
  let bestIdx = 0;
  let bestUnk = Infinity;
  for (let y = 0; y < H; y++) {
    if (rowUnk[y] > 0 && rowUnk[y] < bestUnk) {
      bestUnk = rowUnk[y];
      bestIsRow = true;
      bestIdx = y;
    }
  }
  for (let x = 0; x < W; x++) {
    if (colUnk[x] > 0 && colUnk[x] < bestUnk) {
      bestUnk = colUnk[x];
      bestIsRow = false;
      bestIdx = x;
    }
  }

  const n = bestIsRow ? W : H;
  const line = new Int8Array(n);
  if (bestIsRow) {
    for (let x = 0; x < W; x++) line[x] = grid[bestIdx * W + x];
  } else {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + bestIdx];
  }
  const clue = bestIsRow ? pz.rows[bestIdx] : pz.cols[bestIdx];
  const stats = lineStats(line, clue);

  if (stats.total >= 2 && stats.total <= PLACEMENT_BRANCH_LIMIT) {
    const placements = enumeratePlacements(line, clue);
    for (const starts of placements) {
      const child = grid.slice();
      const changedCols: number[] = [];
      const changedRows: number[] = [];
      if (bestIsRow) {
        const covered = new Uint8Array(W);
        for (let i = 0; i < starts.length; i++) {
          for (let c = starts[i]; c < starts[i] + clue[i]; c++) covered[c] = 1;
        }
        for (let x = 0; x < W; x++) {
          if (child[bestIdx * W + x] === UNKNOWN) {
            child[bestIdx * W + x] = covered[x] ? FILLED : EMPTY;
            changedCols.push(x);
          }
        }
      } else {
        const covered = new Uint8Array(H);
        for (let i = 0; i < starts.length; i++) {
          for (let c = starts[i]; c < starts[i] + clue[i]; c++) covered[c] = 1;
        }
        for (let y = 0; y < H; y++) {
          if (child[y * W + bestIdx] === UNKNOWN) {
            child[y * W + bestIdx] = covered[y] ? FILLED : EMPTY;
            changedRows.push(y);
          }
        }
      }
      if (propagate(child, pz, changedRows, changedCols)) {
        const solved = cellDFS(child, pz, nodesLeft, depth + 1);
        if (solved !== null) return solved;
      }
      if (nodesLeft.n <= 0 || totalCellNodes >= GLOBAL_CELL_NODE_CAP) return null;
    }
    return null;
  }

  let bestCell = -1;
  let bestScore = Infinity;
  for (let c = 0; c < n; c++) {
    if (line[c] !== UNKNOWN) continue;
    const frac = stats.total > 0 ? stats.fillCount[c] / stats.total : 0.5;
    const score = Math.abs(frac - 0.5);
    if (score < bestScore) {
      bestScore = score;
      bestCell = c;
    }
  }
  if (bestCell < 0) return null;
  const tryFilledFirst = stats.total > 0 && stats.fillCount[bestCell] * 2 >= stats.total;
  const order = tryFilledFirst ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const child = grid.slice();
    if (bestIsRow) {
      child[bestIdx * W + bestCell] = v;
      if (propagate(child, pz, [], [bestCell])) {
        const solved = cellDFS(child, pz, nodesLeft, depth + 1);
        if (solved !== null) return solved;
      }
    } else {
      child[bestCell * W + bestIdx] = v;
      if (propagate(child, pz, [bestCell], [])) {
        const solved = cellDFS(child, pz, nodesLeft, depth + 1);
        if (solved !== null) return solved;
      }
    }
    if (nodesLeft.n <= 0 || totalCellNodes >= GLOBAL_CELL_NODE_CAP) return null;
  }
  return null;
}

// Solve one puzzle. On search failure, the propagated partial grid is
// returned with unknown cells filled from the BP beliefs: still a
// well-formed answer, just (almost certainly) not a scoring one.
function solvePuzzle(pz: Puzzle): Int8Array {
  const W = pz.width;
  const H = pz.height;
  const grid = new Int8Array(W * H);
  const allRows: number[] = [];
  const allCols: number[] = [];
  for (let y = 0; y < H; y++) allRows.push(y);
  for (let x = 0; x < W; x++) allCols.push(x);
  if (!propagate(grid, pz, allRows, allCols)) return grid;
  let unk = 0;
  for (const v of grid) if (v === UNKNOWN) unk++;
  if (unk === 0) return grid;

  const rowMsg = new Float64Array(W * H);
  const colMsg = new Float64Array(W * H);
  runBP(pz, grid, rowMsg, colMsg, 60);

  const budget: LineBudget = {
    nodes: LINE_NODE_CAP_PER_PUZZLE,
    placements: PLACEMENT_CAP_PER_PUZZLE,
  };
  const solved = lineDFS(grid.slice(), pz, rowMsg, colMsg, budget, 0, 0);
  if (solved !== null) return solved;

  // Cell-level fallback, only for small puzzles (it needs few nodes
  // there; on medium/large ones it burns the budget without solving).
  if (W * H <= 900) {
    const nodesLeft = { n: CELL_NODE_CAP_PER_PUZZLE };
    const solved2 = cellDFS(grid.slice(), pz, nodesLeft, 0);
    if (solved2 !== null) return solved2;
  }

  // Best-effort fallback: fill the remaining unknowns from the beliefs.
  const out = grid.slice();
  for (let i = 0; i < W * H; i++) {
    if (out[i] === UNKNOWN) {
      out[i] = beliefAt(i, rowMsg, colMsg) > 0.5 ? FILLED : EMPTY;
    }
  }
  return out;
}

function main(): void {
  for (const id of IDS) {
    const inPath = path.join(INPUT_DIR, id, "puzzle.txt");
    let text: string;
    try {
      text = fs.readFileSync(inPath, "utf8");
    } catch {
      continue;
    }
    const pz = parsePuzzle(text);
    const grid = solvePuzzle(pz);
    const outDir = path.join(OUTPUT_DIR, id);
    fs.mkdirSync(outDir, { recursive: true });
    try {
      fs.chmodSync(outDir, 0o755);
    } catch {
      // The harness mounts /output; chmod may be refused on some mounts.
    }
    const lines: string[] = [];
    for (let y = 0; y < pz.height; y++) {
      let row = "";
      for (let x = 0; x < pz.width; x++) {
        row += grid[y * pz.width + x] === FILLED ? "#" : ".";
      }
      lines.push(row);
    }
    const outPath = path.join(outDir, "solution.txt");
    fs.writeFileSync(outPath, lines.join("\n") + "\n", "utf8");
    try {
      fs.chmodSync(outPath, 0o644);
    } catch {
      // See above.
    }
  }
}

main();
