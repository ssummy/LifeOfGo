import { applyAction, boardSize, scoreArea } from '@go-life/engine';
import type { Action, GameState, Team } from '@go-life/engine';

/** Request posted to the AI worker. */
export interface AIRequest {
  state: GameState;
  /** Time budget in milliseconds. Defaults to {@link DEFAULT_BUDGET_MS}. */
  budgetMs?: number;
  /** Optional PRNG seed. The worker picks one if absent. */
  seed?: number;
}

export type AIResponse = { action: Action };

export const DEFAULT_BUDGET_MS = 3000;
export const MAX_PLAYOUT_PLIES = 40;
/** Candidate points lie within this Chebyshev distance of an existing stone. */
export const CANDIDATE_RADIUS = 2;

export type Rng = () => number;

export interface SearchOptions {
  budgetMs?: number;
  /** Injected random source returning values in [0, 1). */
  rng: Rng;
  /** Injected clock in ms. Defaults to `performance.now` / `Date.now`. */
  now?: () => number;
}

/** Small seeded PRNG (mulberry32). Returns values in [0, 1). */
export function createRng(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const PASS: Action = { type: 'pass' };

function defaultNow(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

/**
 * Empty points within {@link CANDIDATE_RADIUS} of a stone. On an empty board,
 * a few central points are used instead.
 */
export function candidatePoints(board: Uint8Array): number[] {
  const size = boardSize(board);
  const near = new Uint8Array(board.length);
  let any = false;
  for (let p = 0; p < board.length; p++) {
    if (board[p] === 0) continue;
    any = true;
    const px = p % size;
    const py = (p - px) / size;
    for (let dy = -CANDIDATE_RADIUS; dy <= CANDIDATE_RADIUS; dy++) {
      const y = py + dy;
      if (y < 0 || y >= size) continue;
      for (let dx = -CANDIDATE_RADIUS; dx <= CANDIDATE_RADIUS; dx++) {
        const x = px + dx;
        if (x < 0 || x >= size) continue;
        near[y * size + x] = 1;
      }
    }
  }
  const out: number[] = [];
  if (!any) {
    const c = Math.floor(size / 2);
    const offs = [0, -2, 2];
    for (const dy of offs) for (const dx of offs) out.push((c + dy) * size + (c + dx));
    return out;
  }
  for (let p = 0; p < board.length; p++) if (near[p] && board[p] === 0) out.push(p);
  return out;
}

/** Value of a finished or truncated position for `me`: 1 win, 0.5 draw, 0 loss. */
function evaluate(state: GameState, me: Team): number {
  const winner = state.result ? state.result.winner : scoreArea(state).winner;
  return winner === 'draw' ? 0.5 : winner === me ? 1 : 0;
}

/** Random playout of at most `maxPlies` plies using only accepted actions. */
function playout(start: GameState, me: Team, rng: Rng, maxPlies: number): number {
  let s = start;
  for (let ply = 0; ply < maxPlies && s.status === 'playing'; ply++) {
    const empties: number[] = [];
    for (let p = 0; p < s.board.length; p++) if (s.board[p] === 0) empties.push(p);
    let next: GameState | null = null;
    // Sample without replacement; give up after a few tries and pass.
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

/**
 * Flat Monte Carlo search. Runs in-process and uses no Worker globals.
 * Returns `pass` or a placement accepted by `applyAction` on `state`.
 */
export function searchBestAction(state: GameState, options: SearchOptions): Action {
  if (state.status !== 'playing') return PASS;
  const { rng } = options;
  const now = options.now ?? defaultNow;
  const budget = options.budgetMs ?? DEFAULT_BUDGET_MS;
  const deadline = now() + budget;
  const me = state.toMove;

  // Legal candidates: restricted placements plus pass.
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

/** Handles one request in-process. Shared by the worker entry and tests. */
export function handleAIRequest(req: AIRequest, now?: () => number): AIResponse {
  const seed = req.seed ?? (Date.now() & 0xffffffff);
  const options: SearchOptions = {
    budgetMs: req.budgetMs ?? DEFAULT_BUDGET_MS,
    rng: createRng(seed),
  };
  if (now) options.now = now;
  try {
    return { action: searchBestAction(req.state, options) };
  } catch {
    return { action: PASS };
  }
}
