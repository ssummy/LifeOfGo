import { applyAction, getNeighborTable } from '@go-life/engine';
import type { Action, GameState } from '@go-life/engine';
import type { HeuristicManifest } from '../artifact/manifest';
import { extractFeatures } from '../features/feat-v1';
import { scoreFeatures, terminalScore } from '../heuristic/evaluator';
import { selectBest, type Rng } from './select';
import type { MoveResult } from './rlMove';

const PASS: Action = { type: 'pass' };

/**
 * Candidate points: empty points within Chebyshev `radius` of any stone, ranked by occupied Moore
 * neighbors (descending), distance to the center (ascending), then index, truncated to
 * `maxCandidates`. An empty board yields the empty point nearest the center.
 */
export function evoCandidates(board: Uint8Array, radius: number, maxCandidates: number): number[] {
  const N = board.length;
  const size = Math.round(Math.sqrt(N));
  const moore = getNeighborTable(size).moore;
  const c = (size - 1) / 2;
  const dist = (p: number): number => Math.hypot((p % size) - c, Math.floor(p / size) - c);

  let any = false;
  for (let p = 0; p < N; p++) if (board[p] !== 0) any = true;
  if (!any) {
    let best = 0;
    for (let p = 1; p < N; p++) if (dist(p) < dist(best)) best = p;
    return [best];
  }

  const near = new Uint8Array(N);
  for (let p = 0; p < N; p++) {
    if (board[p] === 0) continue;
    const px = p % size;
    const py = Math.floor(p / size);
    for (let y = Math.max(0, py - radius); y <= Math.min(size - 1, py + radius); y++) {
      for (let x = Math.max(0, px - radius); x <= Math.min(size - 1, px + radius); x++) near[y * size + x] = 1;
    }
  }
  const items: { p: number; occ: number; d: number }[] = [];
  for (let p = 0; p < N; p++) {
    if (board[p] !== 0 || !near[p]) continue;
    let occ = 0;
    for (const q of moore[p]!) if (board[q] !== 0) occ++;
    items.push({ p, occ, d: dist(p) });
  }
  items.sort((a, b) => b.occ - a.occ || a.d - b.d || a.p - b.p);
  return items.slice(0, maxCandidates).map((i) => i.p);
}

/**
 * One-ply Evo Bot move. Scores each candidate (and pass) by the terminal value or the dot product
 * of the weights and the move features; rejected actions are skipped.
 */
export function chooseEvoMove(
  state: GameState,
  weights: Float32Array,
  manifest: HeuristicManifest,
  rng: Rng,
): MoveResult {
  if (state.status !== 'playing') return { kind: 'action', action: PASS };
  const N = state.config.size * state.config.size;
  const L = weights.length;
  const me = state.toMove;
  const feats = new Float64Array(L);

  /** Scores `points` (pass is id N). Rejected actions get NaN. Returns scores and the accepted count. */
  const evaluate = (points: number[]): { scores: number[]; accepted: number } => {
    const scores: number[] = [];
    let accepted = 0;
    for (const p of points) {
      const action: Action = p === N ? PASS : { type: 'place', point: p };
      const r = applyAction(state, action);
      if (!r.ok) {
        scores.push(NaN);
        continue;
      }
      accepted++;
      const t = terminalScore(r.state, me);
      if (t !== null) {
        scores.push(t);
        continue;
      }
      extractFeatures(state, r.state, r.trace, action, L, feats);
      scores.push(scoreFeatures(weights, feats));
    }
    return { scores, accepted };
  };

  const toAction = (id: number): MoveResult => ({
    kind: 'action',
    action: id === N ? PASS : { type: 'place', point: id },
  });
  const always = (): boolean => true;

  const candidates = evoCandidates(state.board, manifest.search.radius, manifest.search.maxCandidates);
  candidates.push(N);
  const first = evaluate(candidates);
  if (first.accepted > 0) {
    const pick = selectBest(first.scores, candidates, always, rng);
    return pick === null ? { kind: 'fallback', reason: 'non-finite' } : toAction(pick);
  }

  // The cap must not turn a position with legal moves into a forced pass.
  const tried = new Set(candidates);
  const rest: number[] = [];
  for (let p = 0; p < N; p++) if (state.board[p] === 0 && !tried.has(p)) rest.push(p);
  const second = evaluate(rest);
  if (second.accepted > 0) {
    const pick = selectBest(second.scores, rest, always, rng);
    return pick === null ? { kind: 'fallback', reason: 'non-finite' } : toAction(pick);
  }
  return { kind: 'action', action: PASS };
}
