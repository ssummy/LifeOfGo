import type { GameState, Team } from '@go-life/engine';
import { DRAW_SCORE, LOSS_SCORE, WIN_SCORE } from '../constants';

/** Dot product of weights and features, summed in index order in double precision. */
export function scoreFeatures(w: Float32Array, f: Float64Array): number {
  const n = Math.min(w.length, f.length);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += w[i]! * f[i]!;
  return sum;
}

/**
 * Terminal value of `next` for `me`: WIN_SCORE, LOSS_SCORE or DRAW_SCORE when
 * the game has ended, `null` while it is still being played.
 */
export function terminalScore(
  next: Pick<GameState, 'status' | 'result'>,
  me: Team,
): number | null {
  if (next.status !== 'ended') return null;
  const winner = next.result?.winner;
  if (winner === undefined || winner === 'draw') return DRAW_SCORE;
  return winner === me ? WIN_SCORE : LOSS_SCORE;
}
