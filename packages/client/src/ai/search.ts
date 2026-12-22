import {
  applyAction,
  boardSize,
  groupLiberties,
  scoreArea,
  stepPlayout,
  teamCell,
  toPlayoutState,
} from '@go-life/engine';
import type { Action, GameState, PlayoutState, Team } from '@go-life/engine';
import { bobBestAction } from './bob';
import type { LoadFailureReason } from '@go-life/learned';
import { isLearnedPlayer, resolvePlayer } from './players';
import { proliferatorBestAction } from './proliferator';
import { learnedAction } from './learned/learnedAction';
import type { LearnedChooser } from './learned/learnedAction';
import { defaultRegistry } from './learned/modelRegistry';
import type { ModelRegistry } from './learned/modelRegistry';
import type { LearnedPlayerId, PlayerId } from './players';

/** Request posted to the AI worker. */
export interface AIRequest {
  state: GameState;
  /** Time budget in milliseconds. Defaults to {@link DEFAULT_BUDGET_MS}. */
  budgetMs?: number;
  /** Optional PRNG seed. The worker picks one if absent. */
  seed?: number;
  /** Computer player to use. Missing or unknown values resolve to the default (UCT MCTS). */
  player?: PlayerId;
}

/** Why a learned player used the fallback player (Do Better Bob) for a move. */
export type FallbackReason =
  | LoadFailureReason
  | 'unsupported-size'
  | 'non-finite'
  | 'not-loaded'
  | 'internal-error';

export interface FallbackReport {
  player: LearnedPlayerId;
  reason: FallbackReason;
  size: number;
}

export type AIResponse = { action: Action; fallback?: FallbackReport };

export const DEFAULT_BUDGET_MS = 3000;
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

/** Playouts stop after this many plies and the position is scored heuristically. */
export const MAX_PLAYOUT_PLIES = 12;
/** UCT exploration constant. Values are in [0, 1]. */
export const UCT_C = 0.7;
/** Area-score margin (in points) at which a truncated position is valued at about 0.73. */
const MARGIN_SCALE = 6;

/** True if any stone lies within Chebyshev distance `r` of point `p`. */
function nearStone(board: Uint8Array, size: number, p: number, r: number): boolean {
  const px = p % size;
  const py = (p - px) / size;
  const y0 = Math.max(0, py - r);
  const y1 = Math.min(size - 1, py + r);
  const x0 = Math.max(0, px - r);
  const x1 = Math.min(size - 1, px + r);
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) if (board[y * size + x] !== 0) return true;
  return false;
}

/** Finished games are 1 / 0.5 / 0 for `me`; unfinished ones use a logistic of the area-score margin. */
function evaluateBoard(
  state: Pick<GameState, 'board' | 'config'>,
  me: Team,
  winner: Team | 'draw' | null,
): number {
  if (winner) return winner === 'draw' ? 0.5 : winner === me ? 1 : 0;
  const s = scoreArea(state);
  const diff = me === 'black' ? s.black.total - s.white.total : s.white.total - s.black.total;
  return 1 / (1 + Math.exp(-diff / MARGIN_SCALE));
}

/** Tunables. policySamples is the number of playout moves compared per ply (1 = purely random). */
export const tuning = { policySamples: 4 };

/**
 * Random playout of at most `maxPlies` plies on the lightweight engine path.
 * Each ply samples a few points near stones and plays the best: captures first,
 * then ordinary moves, and self-atari (a move leaving its own group with one
 * liberty) only when nothing else was found.
 */
function playout(start: GameState, me: Team, rng: Rng, maxPlies: number): number {
  if (start.status !== 'playing') return evaluateBoard(start, me, start.result?.winner ?? null);
  let s = toPlayoutState(start);
  const size = boardSize(s.board);
  for (let ply = 0; ply < maxPlies && !s.ended; ply++) {
    const empties: number[] = [];
    for (let p = 0; p < s.board.length; p++) if (s.board[p] === 0) empties.push(p);
    const mine = teamCell(s.toMove);
    let best: PlayoutState | null = null;
    let bestScore = -1;
    let sampled = 0;
    for (let tries = 0; tries < 14 && sampled < tuning.policySamples && empties.length > 0; tries++) {
      const i = Math.floor(rng() * empties.length);
      const point = empties[i]!;
      // Early tries must be near a stone; later tries accept anything.
      if (tries < 9 && !nearStone(s.board, size, point, 1)) continue;
      empties[i] = empties[empties.length - 1]!;
      empties.pop();
      const n = stepPlayout(s, { type: 'place', point });
      if (!n) continue;
      sampled++;
      let score = 1;
      if (n.lastCaptured > 0) score = 3;
      else if (n.board[point] === mine && groupLiberties(n.board, point).length <= 1) score = 0;
      if (score > bestScore) {
        best = n;
        bestScore = score;
        if (score === 3) break;
      }
    }
    const next: PlayoutState | null = best ?? stepPlayout(s, { type: 'pass' });
    if (!next) break;
    s = next;
  }
  const winner = s.ended ? scoreArea(s).winner : null;
  return evaluateBoard(s, me, winner);
}
interface Node {
  action: Action;
  state: GameState;
  parent: Node | null;
  children: Node[];
  /** Actions not yet expanded. Null until first needed. */
  untried: Action[] | null;
  visits: number;
  /** Sum of values from the root player's point of view. */
  total: number;
}

function makeNode(action: Action, state: GameState, parent: Node | null): Node {
  return { action, state, parent, children: [], untried: null, visits: 0, total: 0 };
}

function candidateActions(state: GameState): Action[] {
  const out: Action[] = candidatePoints(state.board).map((point) => ({ type: 'place', point }));
  out.push(PASS);
  return out;
}

/** Child with the best UCT score for the player to move at `node`. */
function selectChild(node: Node, me: Team): Node {
  const maximize = node.state.toMove === me;
  const logN = Math.log(Math.max(1, node.visits));
  let best = node.children[0]!;
  let bestScore = -Infinity;
  for (const c of node.children) {
    if (c.visits === 0) return c;
    const mean = c.total / c.visits;
    const score = (maximize ? mean : 1 - mean) + UCT_C * Math.sqrt(logN / c.visits);
    if (score > bestScore) {
      bestScore = score;
      best = c;
    }
  }
  return best;
}

/** Expands one random untried action. Returns null if none is legal. */
function expand(node: Node, rng: Rng): Node | null {
  if (node.untried === null) node.untried = candidateActions(node.state);
  const untried = node.untried;
  while (untried.length > 0) {
    const i = Math.floor(rng() * untried.length);
    const action = untried[i]!;
    untried[i] = untried[untried.length - 1]!;
    untried.pop();
    const r = applyAction(node.state, action);
    if (r.ok) {
      const child = makeNode(action, r.state, node);
      node.children.push(child);
      return child;
    }
  }
  return null;
}

/**
 * Monte Carlo tree search (UCT) with depth-limited playouts and a score-margin
 * evaluation. Runs in-process and uses no Worker globals.
 * Returns `pass` or a placement accepted by `applyAction` on `state`.
 */
export function searchBestAction(state: GameState, options: SearchOptions): Action {
  if (state.status !== 'playing') return PASS;
  const { rng } = options;
  const now = options.now ?? defaultNow;
  const budget = options.budgetMs ?? DEFAULT_BUDGET_MS;
  const deadline = now() + budget;
  const me = state.toMove;

  const root = makeNode(PASS, state, null);
  // Seed every legal root move once so there is always an answer.
  while (expand(root, rng) !== null) {
    /* expand all */
  }
  if (root.children.length === 0) return PASS;
  root.untried = [];

  do {
    let node = root;
    // Selection
    while (node.state.status === 'playing' && node.untried !== null && node.untried.length === 0 && node.children.length > 0) {
      node = selectChild(node, me);
    }
    // Expansion
    if (node.state.status === 'playing' && (node.untried === null || node.untried.length > 0)) {
      const child = expand(node, rng);
      if (child) node = child;
    }
    // Simulation
    const value = playout(node.state, me, rng, MAX_PLAYOUT_PLIES);
    // Backpropagation
    for (let n: Node | null = node; n; n = n.parent) {
      n.visits++;
      n.total += value;
    }
  } while (now() < deadline);

  // Most-visited root child is the most robust choice.
  let best = root.children[0]!;
  for (const c of root.children) if (c.visits > best.visits) best = c;
  return best.action;
}
/** Handles one request in-process. Shared by the worker entry and tests. */
export function handleAIRequest(
  req: AIRequest,
  now?: () => number,
  registry?: ModelRegistry,
  chooser?: LearnedChooser,
): AIResponse {
  const seed = req.seed ?? (Date.now() & 0xffffffff);
  const options: SearchOptions = {
    budgetMs: req.budgetMs ?? DEFAULT_BUDGET_MS,
    rng: createRng(seed),
  };
  if (now) options.now = now;
  try {
    const player = resolvePlayer(req.player);
    if (player === 'do-better-bob') {
      return { action: bobBestAction(req.state, { rng: createRng(seed) }) };
    }
    if (player === 'proliferator') {
      return { action: proliferatorBestAction(req.state, { rng: createRng(seed) }) };
    }
    if (isLearnedPlayer(player)) {
      const deps = chooser ? { createRng, chooser } : { createRng };
      return learnedAction(player, req.state, seed, registry ?? defaultRegistry(), deps);
    }
    return { action: searchBestAction(req.state, options) };
  } catch {
    return { action: PASS };
  }
}

/** Like {@link handleAIRequest}, but first awaits the model load for a learned player. */
export async function handleAIRequestAsync(
  req: AIRequest,
  now?: () => number,
  registry?: ModelRegistry,
  chooser?: LearnedChooser,
): Promise<AIResponse> {
  try {
    const player = resolvePlayer(req.player);
    const reg = registry ?? (isLearnedPlayer(player) ? defaultRegistry() : undefined);
    if (reg && isLearnedPlayer(player) && req.state.status === 'playing') {
      await reg.ensure(player as LearnedPlayerId);
    }
    return handleAIRequest(req, now, reg, chooser);
  } catch {
    return { action: PASS };
  }
}
