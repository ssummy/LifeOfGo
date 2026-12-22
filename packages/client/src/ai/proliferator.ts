import { applyAction } from '@go-life/engine';
import type { Action, GameState, Team } from '@go-life/engine';
import { bobCandidatePoints, DRAW_SCORE, LOSS_SCORE, WIN_SCORE } from './bob';
import type { Rng } from './search';

export interface ProliferatorOptions {
  rng: Rng;
  /** Test seam. Defaults to the engine's applyAction. */
  apply?: typeof applyAction;
}

const PASS: Action = { type: 'pass' };

/**
 * Score of a state reached after Proliferator moved, from `me`'s point of view.
 * Ended games use Bob's win/draw/loss convention; otherwise the score is the
 * raw count of `me`'s pieces, so enemy pieces never affect it.
 */
export function proliferationScore(next: Pick<GameState, 'board' | 'status' | 'result'>, me: Team): number {
  if (next.status === 'ended') {
    const winner = next.result?.winner;
    if (winner === undefined || winner === 'draw') return DRAW_SCORE;
    return winner === me ? WIN_SCORE : LOSS_SCORE;
  }
  const mine = me === 'black' ? 1 : 2;
  let own = 0;
  const board = next.board;
  for (let p = 0; p < board.length; p++) if (board[p] === mine) own++;
  return own;
}

/** One-ply greedy choice maximizing own pieces. Returns `pass` or a placement accepted by the engine on `state`. */
export function proliferatorBestAction(state: GameState, options: ProliferatorOptions): Action {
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
    const score = proliferationScore(r.state, me);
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
