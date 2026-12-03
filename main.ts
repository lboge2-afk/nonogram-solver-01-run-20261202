// Nonogram solver for nonogram-solver-01-run-20261202.
// Fresh implementation from the competition spec: a DP line solver
// (forward/backward placement tables) that forces cells to a fixed
// point, plus depth-first search that branches on the undecided line
// with the fewest consistent placements. Deterministic: every budget
// is counted in work (search nodes), never in wall-clock time.
// Cells: 0 = unknown, 1 = filled, 2 = empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNK = 0;
const FIL = 1;
const EMP = 2;

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// A search node's work budget, shared across the whole set so the
// total stays far under the 60 s wall on the grader (about 2x slower
// than this machine). One node = one placement/cell branch plus the
// propagation that follows it.
const BUDGET = { n: 400000 };

// Parse a puzzle.txt into { w, h, rows, cols } where rows[r] and
// cols[c] are arrays of block lengths (empty clue "0" -> []).
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    w,
    h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

// Scratch buffers for the line DP (reused; a line is at most 70
// cells here, the buffers are sized well past that). P and S are
// (n+1) x (MAXK+1) tables, stride ST. P[i][j] = the first j blocks
// fit in the first i cells; S[i][j] = blocks j.. fit in cells i...
const MAXN = 128;
const MAXK = 64;
const ST = MAXK + 1;
const P = new Uint8Array((MAXN + 1) * ST);
const S = new Uint8Array((MAXN + 1) * ST);
const EMPRE = new Int32Array(MAXN + 1); // EMPRE[i] = known-empty cells in a[0..i)
const FILRE = new Int32Array(MAXN + 1); // FILRE[i] = known-filled cells in a[0..i)
const DIFF = new Int32Array(MAXN + 1);
const FPOS = new Int32Array(MAXN);
const FVAL = new Int8Array(MAXN);

// Fill P and S for line a (length n) with clue b (length k).
// Returns true when at least one placement is consistent with the
// known cells, false when the line contradicts its clue.
function lineTables(a, b) {
  const n = a.length;
  const k = b.length;
  EMPRE[0] = 0;
  FILRE[0] = 0;
  for (let i = 0; i < n; i++) {
    EMPRE[i + 1] = EMPRE[i] + (a[i] === EMP ? 1 : 0);
    FILRE[i + 1] = FILRE[i] + (a[i] === FIL ? 1 : 0);
  }
  // Forward: P[i][j], first j blocks in the first i cells.
  P[0] = 1;
  for (let j = 1; j <= k; j++) P[j] = 0;
  for (let i = 1; i <= n; i++) P[i * ST] = P[(i - 1) * ST] && a[i - 1] !== FIL ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const L = b[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (P[(i - 1) * ST + j] && a[i - 1] !== FIL) v = 1;
      else if (i - L >= 0 && EMPRE[i] - EMPRE[i - L] === 0) {
        if (i - L === 0) { if (j - 1 === 0) v = 1; }
        else if (a[i - L - 1] !== FIL && P[(i - L - 1) * ST + (j - 1)]) v = 1;
      }
      P[i * ST + j] = v;
    }
  }
  // Backward: S[i][j], blocks j.. in cells i...
  S[n * ST + k] = 1;
  for (let j = 0; j < k; j++) S[n * ST + j] = 0;
  for (let i = n - 1; i >= 0; i--) S[i * ST + k] = S[(i + 1) * ST + k] && a[i] !== FIL ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const L = b[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (S[(i + 1) * ST + j] && a[i] !== FIL) v = 1;
      else if (i + L <= n && EMPRE[i + L] - EMPRE[i] === 0) {
        if (i + L === n) { if (j + 1 === k) v = 1; }
        else if (a[i + L] !== FIL && S[(i + L + 1) * ST + (j + 1)]) v = 1;
      }
      S[i * ST + j] = v;
    }
  }
  return P[n * ST + k] === 1;
}

// From the tables lineTables just filled, find the cells this line
// forces. Fills FPOS/FVAL with the newly forced positions/values and
// returns their count, or -1 when no placement is consistent.
// A cell is forced filled when it is covered by some block in every
// consistent placement and empty in none; forced empty the reverse.
function lineForcedOnce(a, b) {
  const n = a.length;
  const k = b.length;
  // Fillable cells: mark every span a block can cover in some
  // consistent placement, with a difference array.
  for (let i = 0; i <= n; i++) DIFF[i] = 0;
  for (let j = 0; j < k; j++) {
    const L = b[j];
    for (let s = 0; s + L <= n; s++) {
      if (EMPRE[s + L] - EMPRE[s] !== 0) continue;
      if (s === 0 ? j !== 0 : (a[s - 1] === FIL || !P[(s - 1) * ST + j])) continue;
      if (s + L === n ? j + 1 !== k : (a[s + L] === FIL || !S[(s + L + 1) * ST + (j + 1)])) continue;
      DIFF[s]++;
      DIFF[s + L]--;
    }
  }
  let run = 0;
  let m = 0;
  for (let p = 0; p < n; p++) {
    run += DIFF[p];
    if (a[p] !== UNK) continue;
    const canFill = run > 0;
    let canEmpty = false;
    if (a[p] !== FIL) {
      for (let j = 0; j <= k; j++) {
        if (P[p * ST + j] && S[(p + 1) * ST + j]) { canEmpty = true; break; }
      }
    }
    if (!canFill && !canEmpty) return -1;
    if (!canEmpty && canFill) { FPOS[m] = p; FVAL[m] = FIL; m++; }
    else if (canEmpty && !canFill) { FPOS[m] = p; FVAL[m] = EMP; m++; }
  }
  return m;
}

// Solve one line to its own fixed point, writing the forced cells
// into a (the caller's line buffer) and collecting every forced
// [position, value] into outPos/outVal. Returns -1 on contradiction,
// else the number of forced cells collected.
function solveLine(a, b, outPos, outVal) {
  let total = 0;
  for (;;) {
    if (!lineTables(a, b)) return -1;
    const m = lineForcedOnce(a, b);
    if (m === -1) return -1;
    if (m === 0) break;
    for (let i = 0; i < m; i++) {
      outPos[total] = FPOS[i];
      outVal[total] = FVAL[i];
      total++;
      a[FPOS[i]] = FVAL[i];
    }
  }
  return total;
}

// Count this line's placements consistent with its known cells,
// capped at CAP (we only need to know "few" versus "many").
// Same recurrence as the forward table, but summing counts.
const CNT = new Int32Array((MAXN + 1) * ST);
const CAP = 1000000000;
function countPlacements(a, b) {
  const n = a.length;
  const k = b.length;
  EMPRE[0] = 0;
  for (let i = 0; i < n; i++) EMPRE[i + 1] = EMPRE[i] + (a[i] === EMP ? 1 : 0);
  const ep = EMPRE;
  CNT[0] = 1;
  for (let i = 1; i <= n; i++) CNT[i * ST] = a[i - 1] !== FIL ? CNT[(i - 1) * ST] : 0;
  for (let j = 1; j <= k; j++) {
    const L = b[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = a[i - 1] !== FIL ? CNT[(i - 1) * ST + j] : 0;
      if (i - L >= 0 && ep[i] - ep[i - L] === 0) {
        if (i - L === 0) { if (j - 1 === 0) v += 1; }
        else if (a[i - L - 1] !== FIL) v += CNT[(i - L - 1) * ST + (j - 1)];
      }
      CNT[i * ST + j] = v > CAP ? CAP : v;
    }
  }
  return CNT[n * ST + k];
}

// Backward placement counts: CNTB[i][j] = ways to place blocks
// j.. in cells i.., capped at CAP. Mirror of countPlacements.
const CNTB = new Int32Array((MAXN + 1) * ST);
function countBwd(a, b) {
  const n = a.length;
  const k = b.length;
  EMPRE[0] = 0;
  for (let i = 0; i < n; i++) EMPRE[i + 1] = EMPRE[i] + (a[i] === EMP ? 1 : 0);
  CNTB[n * ST + k] = 1;
  for (let i = n - 1; i >= 0; i--) CNTB[i * ST + k] = a[i] !== FIL ? CNTB[(i + 1) * ST + k] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const L = b[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = a[i] !== FIL ? CNTB[(i + 1) * ST + j] : 0;
      if (i + L <= n && EMPRE[i + L] - EMPRE[i] === 0) {
        if (i + L === n) { if (j + 1 === k) v += 1; }
        else if (a[i + L] !== FIL) v += CNTB[(i + L + 1) * ST + (j + 1)];
      }
      CNTB[i * ST + j] = v > CAP ? CAP : v;
    }
  }
  return CNTB[k];
}

// Enumerate this line's consistent placements, each as an array of
// block start positions. Returns at most `limit` placements (the
// caller only enumerates lines whose count is already known small).
// Requires the tables lineTables fills; it calls lineTables itself.
function enumPlacements(a, b, limit) {
  const n = a.length;
  const k = b.length;
  if (!lineTables(a, b)) return [];
  const out = [];
  const starts = new Int32Array(k);
  function rec(j, pos) {
    if (out.length >= limit) return;
    if (j === k) {
      // No cells left after pos (pos may pass n when the last block
      // ends exactly at the line's end); otherwise the tail must
      // hold no known-filled cell.
      if (pos >= n || FILRE[n] - FILRE[pos] === 0) out.push(Array.from(starts));
      return;
    }
    const L = b[j];
    for (let s = pos; s + L <= n; s++) {
      if (s > pos && a[s - 1] === FIL) break;
      if (EMPRE[s + L] - EMPRE[s] !== 0) continue;
      if (s + L === n) { if (j + 1 !== k) continue; }
      else if (a[s + L] === FIL || !S[(s + L + 1) * ST + (j + 1)]) continue;
      starts[j] = s;
      rec(j + 1, s + L + 1);
      if (out.length >= limit) return;
    }
  }
  rec(0, 0);
  return out;
}

// For a line, find the unknown cell whose filled/empty split over
// the line's consistent placements is closest to even: branching on
// it learns the most. Returns [position, fillFirst] where fillFirst
// says whether filled is the more likely value (try it first).
// Uses forward counts (CNT, from countPlacements) and backward
// counts (CNTB, from countBwd): a placement with block j starting
// at s contributes before*after to every cell it covers.
const FILLW = new Float64Array(MAXN + 1);
// Fill FILLW with, for each cell of the line, the (capped) number
// of consistent placements that fill it, using forward counts
// (CNT) and backward counts (CNTB). Returns the total placement
// count. Also leaves CNT/CNTB holding this line's tables.
function fillWeights(a, b) {
  const n = a.length;
  const k = b.length;
  const total = countPlacements(a, b);
  countBwd(a, b);
  for (let i = 0; i <= n; i++) FILLW[i] = 0;
  for (let j = 0; j < k; j++) {
    const L = b[j];
    for (let s = 0; s + L <= n; s++) {
      if (EMPRE[s + L] - EMPRE[s] !== 0) continue;
      let before;
      if (s === 0) before = j === 0 ? 1 : 0;
      else before = a[s - 1] !== FIL ? CNT[(s - 1) * ST + j] : 0;
      if (!before) continue;
      let after;
      if (s + L === n) after = j + 1 === k ? 1 : 0;
      else after = a[s + L] !== FIL ? CNTB[(s + L + 1) * ST + (j + 1)] : 0;
      if (!after) continue;
      let w = before * after;
      if (w > CAP) w = CAP;
      FILLW[s] += w;
      FILLW[s + L] -= w;
    }
  }
  return total;
}

// For a line, find the unknown cell whose filled/empty split over
// the line's consistent placements is closest to even: branching on
// it learns the most. Returns [position, fillFirst] where fillFirst
// says whether filled is the more likely value (try it first).
function bestCell(a, b) {
  const n = a.length;
  const total = fillWeights(a, b);
  let bestPos = -1;
  let bestScore = Infinity;
  let bestFill = true;
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += FILLW[p];
    if (a[p] !== UNK) continue;
    const score = Math.abs(run * 2 - total);
    if (score < bestScore) { bestScore = score; bestPos = p; bestFill = run * 2 >= total; }
  }
  return [bestPos, bestFill];
}

// Line buffer and solveLine output, reused across calls.
const LB = new Int8Array(MAXN);
const OP = new Int32Array(MAXN);
const OV = new Int8Array(MAXN);

// Copy line id into LB and return its length. Line ids 0..H-1 are
// rows, H..H+W-1 are columns.
function readLine(grid, W, H, id) {
  if (id < H) {
    const base = id * W;
    for (let c = 0; c < W; c++) LB[c] = grid[base + c];
    return W;
  }
  const c = id - H;
  for (let r = 0; r < H; r++) LB[r] = grid[r * W + c];
  return H;
}

// Propagate line solving to a fixed point. seed holds the line ids to
// start from (all of them for a fresh puzzle). Returns false on a
// contradiction, true when the queue drains with no contradiction.
// Every forced cell enqueues the perpendicular line crossing it.
function propagate(grid, W, H, rows, cols, seed) {
  const total = H + W;
  const inQ = new Uint8Array(total);
  const q = [];
  for (const id of seed) if (!inQ[id]) { inQ[id] = 1; q.push(id); }
  while (q.length) {
    const id = q.pop();
    inQ[id] = 0;
    const isRow = id < H;
    const clue = isRow ? rows[id] : cols[id - H];
    const len = readLine(grid, W, H, id);
    const m = solveLine(LB.subarray(0, len), clue, OP, OV);
    if (m === -1) return false;
    for (let i = 0; i < m; i++) {
      const pos = OP[i];
      const val = OV[i];
      let r, c;
      if (isRow) { r = id; c = pos; } else { r = pos; c = id - H; }
      grid[r * W + c] = val;
      const perp = isRow ? H + c : r;
      if (!inQ[perp]) { inQ[perp] = 1; q.push(perp); }
    }
  }
  return true;
}

// True when no cell is unknown.
function isSolved(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) return false;
  return true;
}

// Depth-first search on a grid already propagated to a fixed point.
// seed lists the lines to start propagation from. Returns 1 when the
// grid (copied back into `grid`) is a full solution, 0 when the node
// budget ran out, -1 when this branch contradicts. budget.n is
// decremented once per node, so the whole run is deterministic.
function dfs(grid, W, H, rows, cols, seed, budget) {
  if (budget.n <= 0) return 0;
  budget.n--;
  if (!propagate(grid, W, H, rows, cols, seed)) return -1;
  if (isSolved(grid)) return 1;
  // Undecided line with the fewest consistent placements.
  let bestId = -1;
  let bestCnt = Infinity;
  let bestRow = true;
  for (let id = 0; id < H + W; id++) {
    const isRow = id < H;
    const clue = isRow ? rows[id] : cols[id - H];
    const len = readLine(grid, W, H, id);
    let unk = false;
    for (let i = 0; i < len; i++) if (LB[i] === UNK) { unk = true; break; }
    if (!unk) continue;
    const cnt = countPlacements(LB.subarray(0, len), clue);
    if (cnt === 0) return -1;
    if (cnt < bestCnt) { bestCnt = cnt; bestId = id; bestRow = isRow; if (cnt === 2) break; }
  }
  if (bestId === -1) return 1;
  if (bestCnt <= 64) {
    const len = readLine(grid, W, H, bestId);
    const clue = bestRow ? rows[bestId] : cols[bestId - H];
    const placements = enumPlacements(LB.subarray(0, len), clue, 65);
    if (placements.length === 0) return -1;
    // Try the most likely placement first: score each by the
    // per-cell fill weights (a placement agreeing with the line's
    // fill probabilities is more likely the true one). Without
    // this the search burns whole subtrees on placements that
    // were never plausible.
    const total = fillWeights(LB.subarray(0, len), clue);
    const fillP = new Float64Array(len);
    let run = 0;
    for (let p = 0; p < len; p++) { run += FILLW[p]; fillP[p] = run; }
    const scored = placements.map(starts => {
      const filled = new Uint8Array(len);
      for (let j = 0; j < clue.length; j++) for (let p = starts[j]; p < starts[j] + clue[j]; p++) filled[p] = 1;
      let sc = 0;
      for (let p = 0; p < len; p++) sc += filled[p] ? fillP[p] : (total - fillP[p]);
      return [sc, starts];
    });
    scored.sort((a, b) => b[0] - a[0]);
    for (const [, starts] of scored) {
      const child = grid.slice();
      const line = new Int8Array(len).fill(EMP);
      for (let j = 0; j < clue.length; j++) {
        for (let p = starts[j]; p < starts[j] + clue[j]; p++) line[p] = FIL;
      }
      const seed2 = [];
      const seen = new Uint8Array(H + W);
      for (let i = 0; i < len; i++) {
        let r, c;
        if (bestRow) { r = bestId; c = i; } else { r = i; c = bestId - H; }
        if (grid[r * W + c] !== UNK) continue;
        child[r * W + c] = line[i];
        const perp = bestRow ? H + c : r;
        if (!seen[perp]) { seen[perp] = 1; seed2.push(perp); }
      }
      const res = dfs(child, W, H, rows, cols, seed2, budget);
      if (res === 1) { grid.set(child); return 1; }
      if (res === 0) return 0;
    }
    return -1;
  }
  // Many placements: branch on the line's most balanced unknown
  // cell (closest to an even filled/empty split), likelier value
  // first. A first-unknown-cell branch here is what explodes the
  // tree on the big puzzles.
  const len = readLine(grid, W, H, bestId);
  const clue = bestRow ? rows[bestId] : cols[bestId - H];
  const [pos, fillFirst] = bestCell(LB.subarray(0, len), clue);
  if (pos === -1) return -1;
  let cr, cc;
  if (bestRow) { cr = bestId; cc = pos; } else { cr = pos; cc = bestId - H; }
  for (const val of fillFirst ? [FIL, EMP] : [EMP, FIL]) {
    const child = grid.slice();
    child[cr * W + cc] = val;
    const res = dfs(child, W, H, rows, cols, [cr, H + cc], budget);
    if (res === 1) { grid.set(child); return 1; }
    if (res === 0) return 0;
  }
  return -1;
}

// Probing (lookahead): for each unknown cell in `cells`, try both
// values on a scratch copy with propagation. If exactly one value
// contradicts, the cell is forced to the other value. If BOTH
// values are consistent, every cell forced to the SAME value in
// both trials is forced in the real grid too (it holds regardless
// of the probed cell's value) — this intersection is what makes
// probing strong: a single cell rarely contradicts, but the two
// trials agree on most cells. Returns the number of cells forced,
// or -1 on contradiction. `trials` counts probe trials against a
// work budget (deterministic).
function probeCells(grid, W, H, rows, cols, cells, trials) {
  let forced = 0;
  const n = W * H;
  for (const [r, c] of cells) {
    if (grid[r * W + c] !== UNK) continue;
    if (trials.n <= 0) break;
    trials.n--;
    const g1 = grid.slice();
    g1[r * W + c] = FIL;
    const ok1 = propagate(g1, W, H, rows, cols, [r, H + c]);
    if (!ok1) {
      grid[r * W + c] = EMP;
      if (!propagate(grid, W, H, rows, cols, [r, H + c])) return -1;
      forced++;
      continue;
    }
    if (trials.n <= 0) break;
    trials.n--;
    const g2 = grid.slice();
    g2[r * W + c] = EMP;
    const ok2 = propagate(g2, W, H, rows, cols, [r, H + c]);
    if (!ok2) {
      grid[r * W + c] = FIL;
      if (!propagate(grid, W, H, rows, cols, [r, H + c])) return -1;
      forced++;
      continue;
    }
    // Both consistent: force every cell the two trials agree on.
    let inter = 0;
    for (let i = 0; i < n; i++) {
      if (grid[i] === UNK && g1[i] !== UNK && g1[i] === g2[i]) { grid[i] = g1[i]; inter++; }
    }
    if (inter > 0) {
      if (!propagate(grid, W, H, rows, cols, allLines(W, H))) return -1;
      forced += inter;
    }
  }
  return forced;
}

// All line ids (rows 0..H-1, cols H..H+W-1), rebuilt per call.
function allLines(W, H) {
  const a = [];
  for (let i = 0; i < H + W; i++) a.push(i);
  return a;
}

// Solve one puzzle. Returns the grid and whether it is a full
// solution; when the budget runs out the grid is the propagated
// partial grid, still written out in valid format.
function solvePuzzle(puzzle) {
  const W = puzzle.w;
  const H = puzzle.h;
  const grid = new Int8Array(W * H);
  const all = [];
  for (let i = 0; i < H + W; i++) all.push(i);
  // Line solving to a fixed point, then probing ITERATED to a
  // fixed point: after forcing cells, re-probe everything, because
  // newly forced cells make more probes contradict. A single
  // probing pass forces almost nothing here (7 cells); iterating
  // forces nearly the whole puzzle. This is what cracks the big
  // puzzles — after it, only a handful of cells stay unknown and
  // the search is trivial.
  if (!propagate(grid, W, H, puzzle.rows, puzzle.cols, all)) return { grid, solved: false };
  if (isSolved(grid)) return { grid, solved: true };
  const trials = { n: 300000 };
  for (;;) {
    const cells = [];
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (grid[r * W + c] === UNK) cells.push([r, c]);
    if (cells.length === 0) break;
    const forced = probeCells(grid, W, H, puzzle.rows, puzzle.cols, cells, trials);
    if (forced === -1) return { grid, solved: false };
    if (forced === 0) break;
    if (isSolved(grid)) return { grid, solved: true };
  }
  // Per-puzzle cap: one hard puzzle must not eat the whole set's
  // budget and starve the rest. The global budget still bounds the
  // total; the spent nodes are charged back to it. Kept small: a
  // puzzle that needs more than this many search nodes is not
  // going to solve by searching — it must fall out of probing —
  // and the set still has to finish inside the 60 s wall, so the
  // search must fail fast and leave a valid partial grid.
  const startN = Math.min(BUDGET.n, 200);
  const pb = { n: startN };
  const res = dfs(grid, W, H, puzzle.rows, puzzle.cols, all, pb);
  BUDGET.n -= (startN - pb.n);
  return { grid, solved: res === 1 };
}

// Render a grid as solution.txt: '#' for filled, '.' for everything
// else (unknown cells in a partial grid count as empty).
function gridText(grid, W, H) {
  const lines = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] === FIL ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

for (const id of readdirSync(IN_DIR).sort()) {
  const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), gridText(grid, puzzle.w, puzzle.h));
}

