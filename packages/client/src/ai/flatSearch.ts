import { applyAction, scoreArea } from '@go-life/engine';
import type { Action, GameState, Team } from '@go-life/engine';
import { candidatePoints, DEFAULT_BUDGET_MS } from './search';
import type { Rng, SearchOptions } from './search';

/**
 * The original flat Monte Carlo search, kept as a baseline opponent for
 * benchmarking the MCTS in `search.ts`. Not used by the game.
 */

const PASS: Action = { type: 'pass' };
const MAX_PLAYOUT_PLIES = 40;

function defaultNow(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function evaluate(state: GameState, me: Team): number {
  const winner = state.result ? state.result.winner : scoreArea(state).winner;
  return winner === 'draw' ? 0.5 : winner === me ? 1 : 0;
}

function playout(start: GameState, me: Team, rng: Rng, maxPlies: number): number {
  let s = start;
  for (let ply = 0; ply < maxPlies && s.status === 'playing'; ply++) {
    const empties: number[] = [];
    for (let p = 0; p < s.board.length; p++) if (s.board[p] === 0) empties.push(p);
    let next: GameState | null = null;
    for (let tries = 0; tries < 8 && empties.length > 0; tries++) {
      const i = Math.floor(rng() * empties.length);
      const point = empties[i]!;
      empties[i] = empties[empties.length - 1]!;
      empties.pop();
      const r = applyAction(s, { type: 'place', point });
      if (r.ok) {
        next = r.state;
        break;
      }
    }
    if (!next) {
      const r = applyAction(s, PASS);
      if (!r.ok) break;
      next = r.state;
    }
    s = next;
  }
  return evaluate(s, me);
}

export function flatSearchBestAction(state: GameState, options: SearchOptions): Action {
  if (state.status !== 'playing') return PASS;
  const { rng } = options;
  const now = options.now ?? defaultNow;
  const deadline = now() + (options.budgetMs ?? DEFAULT_BUDGET_MS);
  const me = state.toMove;

  const children: { action: Action; state: GameState }[] = [];
  for (const point of candidatePoints(state.board)) {
    const r = applyAction(state, { type: 'place', point });
    if (r.ok) children.push({ action: { type: 'place', point }, state: r.state });
  }
  const passResult = applyAction(state, PASS);
  if (passResult.ok) children.push({ action: PASS, state: passResult.state });
  if (children.length === 0) return PASS;

  const wins = new Array<number>(children.length).fill(0);
  const plays = new Array<number>(children.length).fill(0);
  let i = 0;
  do {
    const c = children[i]!;
    wins[i]! += playout(c.state, me, rng, MAX_PLAYOUT_PLIES);
    plays[i]!++;
    i = (i + 1) % children.length;
  } while (now() < deadline);

  let best = -1;
  let bestRate = -1;
  for (let k = 0; k < children.length; k++) {
    if (plays[k]! === 0) continue;
    const rate = wins[k]! / plays[k]!;
    if (rate > bestRate) {
      bestRate = rate;
      best = k;
    }
  }
  return best >= 0 ? children[best]!.action : PASS;
}
