import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Deduction = { masks: Uint8Array; count: number } | null;
type Line = { cells: number[]; zero: number[]; one: number[]; end: number; terminal: number; states: number; cache: Map<string, Deduction> };
function makeLine(cells: number[], clues: number[]): Line {
  const zero: number[] = [], one: number[] = [], gaps: number[] = [], runs: number[][] = [];
  for (let k = 0; k <= clues.length; k++) {
    gaps.push(zero.length); zero.push(-1); one.push(-1);
    if (k < clues.length) {
      runs[k] = [];
      for (let j = 1; j <= clues[k]; j++) { runs[k][j] = zero.length; zero.push(-1); one.push(-1); }
    }
  }
  for (let k = 0; k <= clues.length; k++) {
    zero[gaps[k]] = gaps[k];
    if (k < clues.length) {
      one[gaps[k]] = runs[k][1];
      for (let j = 1; j < clues[k]; j++) one[runs[k][j]] = runs[k][j + 1];
      zero[runs[k][clues[k]]] = gaps[k + 1];
    }
  }
  return { cells, zero, one, end: clues.length ? runs[clues.length - 1][clues[clues.length - 1]] : -1, terminal: gaps[clues.length], states: zero.length, cache: new Map() };
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
let globalWork = 0;
const GLOBAL_LIMIT = 2700000000;
for (const id of readdirSync(input).sort()) {
  const text = readFileSync(join(input, id, 'puzzle.txt'), 'utf8').trimEnd().split(/\r?\n/);
  const [w, h] = text[0].trim().split(/\s+/).map(Number);
  const clues = text.slice(1, 1 + h + w).map(s => s.trim().split(/\s+/).map(Number).filter(n => n > 0));
  const lines: Line[] = [];
  for (let y = 0; y < h; y++) lines.push(makeLine(Array.from({ length: w }, (_, x) => y * w + x), clues[y]));
  for (let x = 0; x < w; x++) lines.push(makeLine(Array.from({ length: h }, (_, y) => y * w + x), clues[h + x]));
  let best = new Int8Array(w * h), bestKnown = 0, nodes = 0, probes = 0;
  const nodeLimit = Math.max(50000, Math.floor(30000000 / (w * h)));
  const startWork = globalWork;
  const puzzleWorkLimit = globalWork + (w * h >= 1800 ? 450000000 : 80000000);

  // Forward and backward path counts over the clue automaton.
  function deduce(grid: Int8Array, line: Line): { masks: Uint8Array; count: number } | null {
    const n = line.cells.length, s = line.states, size = (n + 1) * s;
    globalWork += n * s;
    let key = '';
    for (let i = 0; i < n; i++) key += String.fromCharCode(48 + grid[line.cells[i]]);
    const cached = line.cache.get(key);
    if (cached !== undefined) return cached;
    const f = new Float64Array(size), b = new Float64Array(size), cap = 1e15;
    f[0] = 1;
    for (let i = 0; i < n; i++) {
      const v = grid[line.cells[i]], off = i * s, dest = off + s;
      for (let q = 0; q < s; q++) if (f[off + q]) {
        const a = line.zero[q], z = line.one[q], c = f[off + q];
        if (v !== 1 && a >= 0) f[dest + a] = Math.min(cap, f[dest + a] + c);
        if (v !== 2 && z >= 0) f[dest + z] = Math.min(cap, f[dest + z] + c);
      }
    }
    const last = n * s;
    b[last + line.terminal] = 1;
    if (line.end >= 0) b[last + line.end] = 1;
    const count = f[last + line.terminal] + (line.end >= 0 ? f[last + line.end] : 0);
    if (!count) {
      if (line.cache.size >= 256) line.cache.clear();
      line.cache.set(key, null);
      return null;
    }
    const masks = new Uint8Array(n);
    for (let i = n - 1; i >= 0; i--) {
      const v = grid[line.cells[i]], off = i * s, dest = off + s;
      let mask = 0;
      for (let q = 0; q < s; q++) {
        const a = line.zero[q], z = line.one[q];
        if (v !== 1 && a >= 0 && b[dest + a]) {
          b[off + q] = Math.min(cap, b[off + q] + b[dest + a]);
          if (f[off + q]) mask |= 2;
        }
        if (v !== 2 && z >= 0 && b[dest + z]) {
          b[off + q] = Math.min(cap, b[off + q] + b[dest + z]);
          if (f[off + q]) mask |= 1;
        }
      }
      masks[i] = mask;
    }
    const result = { masks, count };
    if (line.cache.size >= 256) line.cache.clear();
    line.cache.set(key, result);
    return result;
  }
  function propagate(grid: Int8Array, initial: number[], counts: Float64Array): boolean {
    const queue = initial.slice(), dirty = new Uint8Array(lines.length);
    for (const l of queue) dirty[l] = 1;
    for (let head = 0; head < queue.length; head++) {
      const li = queue[head]; dirty[li] = 0;
      const line = lines[li], result = deduce(grid, line);
      if (!result) return false;
      counts[li] = result.count;
      for (let i = 0; i < line.cells.length; i++) {
        const p = line.cells[i], m = result.masks[i];
        if (!grid[p] && (m === 1 || m === 2)) {
          grid[p] = m;
          const other = li < h ? h + p % w : Math.floor(p / w);
          if (!dirty[other]) { dirty[other] = 1; queue.push(other); }
        }
      }
    }
    return true;
  }
  function search(grid: Int8Array, initial: number[], inherited?: Float64Array): boolean {
    if (++nodes > nodeLimit || globalWork > GLOBAL_LIMIT || globalWork > puzzleWorkLimit) return false;
    const counts = inherited ? inherited.slice() : new Float64Array(lines.length);
    if (!propagate(grid, initial, counts)) return false;
    let known = 0;
    for (const v of grid) if (v) known++;
    if (known > bestKnown) { bestKnown = known; best = grid.slice(); }
    if (known === grid.length) return true;
    // Probe both values and retain consequences common to both branches.
    let chosen = -1;
    for (;;) {
      let lineIndex = -1, minCount = Infinity;
      for (let li = 0; li < lines.length; li++) {
        if (counts[li] > 1 && counts[li] < minCount && lines[li].cells.some(p => !grid[p])) {
          minCount = counts[li]; lineIndex = li;
        }
      }
      if (lineIndex < 0) return false;
      const candidates = Array.from({ length: grid.length }, (_, p) => p).filter(p => !grid[p]);
      candidates.sort((a, b) => {
        const la = lineIndex < h ? Math.floor(a / w) === lineIndex : h + a % w === lineIndex;
        const lb = lineIndex < h ? Math.floor(b / w) === lineIndex : h + b % w === lineIndex;
        const ca = Math.min(counts[Math.floor(a / w)], counts[h + a % w]);
        const cb = Math.min(counts[Math.floor(b / w)], counts[h + b % w]);
        return Number(lb) - Number(la) || ca - cb || a - b;
      });
      chosen = candidates[0];
      let bestImpact = -1, changed = false;
      for (const p of candidates) {
        if (globalWork > GLOBAL_LIMIT || globalWork > puzzleWorkLimit) return false;
        const y = Math.floor(p / w), x = p % w;
        const a = grid.slice(), b = grid.slice(); a[p] = 1; b[p] = 2;
        probes += 2;
        const okA = propagate(a, [y, h + x], counts.slice());
        const okB = propagate(b, [y, h + x], counts.slice());
        if (!okA && !okB) return false;
        const dirtyLines: number[] = [], dirty = new Uint8Array(lines.length);
        let impactA = 0, impactB = 0;
        for (let q = 0; q < grid.length; q++) if (!grid[q]) {
          if (a[q]) impactA++;
          if (b[q]) impactB++;
          const v = !okA ? b[q] : !okB ? a[q] : a[q] && a[q] === b[q] ? a[q] : 0;
          if (v) {
            grid[q] = v; changed = true;
            const r = Math.floor(q / w), c = h + q % w;
            if (!dirty[r]) { dirty[r] = 1; dirtyLines.push(r); }
            if (!dirty[c]) { dirty[c] = 1; dirtyLines.push(c); }
          }
        }
        if (changed) {
          if (!propagate(grid, dirtyLines, counts)) return false;
          break;
        }
        const impact = Math.min(impactA, impactB) * 2 + Math.max(impactA, impactB);
        if (lines[lineIndex].cells.includes(p) && impact > bestImpact) { bestImpact = impact; chosen = p; }
      }
      if (!changed) break;
      known = 0;
      for (const v of grid) if (v) known++;
      if (known > bestKnown) { bestKnown = known; best = grid.slice(); }
      if (known === grid.length) return true;
    }
    const y = Math.floor(chosen / w), x = chosen % w;
    for (const value of [1, 2]) {
      const child = grid.slice(); child[chosen] = value;
      if (search(child, [y, h + x], counts)) return true;
      if (nodes >= nodeLimit || globalWork > GLOBAL_LIMIT || globalWork > puzzleWorkLimit) break;
    }
    return false;
  }
  const solved = search(new Int8Array(w * h), lines.map((_, i) => i));
  console.error(id, solved ? 'solved' : nodes > nodeLimit ? 'node limit' : globalWork > GLOBAL_LIMIT ? 'global work limit' : globalWork > puzzleWorkLimit ? 'puzzle work limit' : 'search exhausted', 'nodes', nodes, 'probes', probes, 'work', globalWork - startWork, 'known', bestKnown);
  const rows: string[] = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += best[y * w + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(output, id), { recursive: true });
  writeFileSync(join(output, id, 'solution.txt'), rows.join('\n') + '\n');
}
