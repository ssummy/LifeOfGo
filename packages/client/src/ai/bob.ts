import { applyAction, boardSize } from '@go-life/engine';
import type { Action, GameState, Team } from '@go-life/engine';
import type { Rng } from './search';

/** Own weight = OWN_WEIGHT_PER_N * N. */
export const OWN_WEIGHT_PER_N = 10;
/** Enemy weight = ENEMY_BASE_PER_N * N - ENEMY_SLOPE * e. */
export const ENEMY_BASE_PER_N = 8;
export const ENEMY_SLOPE = 2;
/** Bonus when no enemy piece remains. Exceeds every score with e >= 1 (max 1,303,210 on 19x19). */
export const NO_ENEMY_BONUS = 10_000_000;
export const WIN_SCORE = 1_000_000_000;
export const LOSS_SCORE = -1_000_000_000;
export const DRAW_SCORE = 0;

export interface BobOptions {
  rng: Rng;
  /** Test seam. Defaults to the engine's applyAction. */
  apply?: typeof applyAction;
}

const PASS: Action = { type: 'pass' };

/**
 * Empty points among the 8 neighbors of any stone, in ascending index order.
 * With no stones, the empty point nearest the board center.
 */
export function bobCandidatePoints(board: Uint8Array): number[] {
  const size = boardSize(board);
  const near = new Uint8Array(board.length);
  let any = false;
  for (let p = 0; p < board.length; p++) {
    if (board[p] === 0) continue;
    any = true;
    const px = p % size;
    const py = (p - px) / size;
    for (let dy = -1; dy <= 1; dy++) {
      const y = py + dy;
      if (y < 0 || y >= size) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const x = px + dx;
        if (x < 0 || x >= size) continue;
        near[y * size + x] = 1;
      }
    }
  }
  const out: number[] = [];
  if (!any) {
    const c = Math.floor(size / 2);
    let best = -1;
    let bestDist = Infinity;
    for (let p = 0; p < board.length; p++) {
      if (board[p] !== 0) continue;
      const px = p % size;
      const py = (p - px) / size;
      const d = (px - c) * (px - c) + (py - c) * (py - c);
      if (d < bestDist) {
        bestDist = d;
        best = p;
      }
    }
    if (best >= 0) out.push(best);
    return out;
  }
  for (let p = 0; p < board.length; p++) if (near[p] && board[p] === 0) out.push(p);
  return out;
}

export function ownWeight(n: number): number {
  return OWN_WEIGHT_PER_N * n;
}

export function enemyWeight(enemy: number, n: number): number {
  return ENEMY_BASE_PER_N * n - ENEMY_SLOPE * enemy;
}

/** Integer heuristic from piece counts. `n` is the number of board points. */
export function heuristicScore(own: number, enemy: number, n: number): number {
  const base = ownWeight(n) * own - enemy * enemyWeight(enemy, n);
  return enemy === 0 ? base + NO_ENEMY_BONUS : base;
}

/** Score of a state reached after `me` moved, from `me`'s point of view. */
export function scoreState(next: Pick<GameState, 'board' | 'status' | 'result'>, me: Team): number {
  if (next.status === 'ended') {
    const winner = next.result?.winner;
    if (winner === undefined || winner === 'draw') return DRAW_SCORE;
    return winner === me ? WIN_SCORE : LOSS_SCORE;
  }
  const mine = me === 'black' ? 1 : 2;
  const theirs = me === 'black' ? 2 : 1;
  let own = 0;
  let enemy = 0;
  const board = next.board;
  for (let p = 0; p < board.length; p++) {
    const c = board[p];
    if (c === mine) own++;
    else if (c === theirs) enemy++;
  }
  return heuristicScore(own, enemy, board.length);
}

/** One-ply greedy choice. Returns `pass` or a placement accepted by the engine on `state`. */
export function bobBestAction(state: GameState, options: BobOptions): Action {
  if (state.status !== 'playing') return PASS;
  const apply = options.apply ?? applyAction;
  const me = state.toMove;
  const actions: Action[] = bobCandidatePoints(state.board).map((point) => ({ type: 'place', point }));
  actions.push(PASS);

  let bestScore = -Infinity;
  let best: Action[] = [];
  for (const action of actions) {
    const r = apply(state, action);
    if (!r.ok) continue;
    const score = scoreState(r.state, me);
    if (score > bestScore) {
      bestScore = score;
      best = [action];
    } else if (score === bestScore) {
      best.push(action);
    }
  }
  if (best.length === 0) return PASS;
  if (best.length === 1) return best[0]!;
  const i = Math.min(best.length - 1, Math.floor(options.rng() * best.length));
  return best[i]!;
}
