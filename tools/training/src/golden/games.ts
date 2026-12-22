/**
 * Seeded complete games for the golden corpus (design section 8.2).
 *
 * Every game replays through the TypeScript Engine, so the recorded boards, legal
 * move lists and results always agree with it. Base configurations start from the
 * Engine `DEFAULT_CONFIG` (through `caseConfig`).
 */
import { applyAction, legalMoves, newGame, scoreArea } from '@go-life/engine';
import type { Action, GameResult, GameState, RejectReason, ScoreResult, Team } from '@go-life/engine';
import { Mulberry32, deriveSeed } from '@go-life/learned';
import { bobBestAction, bobCandidatePoints } from '../../../../packages/client/src/ai/bob';
import { CASE_SIZES, caseConfig } from './cases';
import type { CaseConfig, CaseSize } from './cases';

export const GAME_POLICIES = ['random-legal', 'random-with-passes', 'bob-mixed'] as const;
export type GamePolicy = (typeof GAME_POLICIES)[number];

/** Master seed of the games corpus. */
export const GAMES_SEED = 20240611;
/** Games per size and policy that end by passes or by the ply budget (3 policies, so 60 per size). */
export const GAMES_PER_POLICY = 20;
/** Extra games per size that stop at `maxTurns`. */
export const MAX_TURN_GAMES_PER_SIZE = 10;
/** Policy plies before a normal game ends with two passes (about 150 plies in total). */
export const POLICY_PLIES = 148;
/** `turnNumber` at which the truncated games stop. Crosses the default activation turn. */
export const MAX_TURNS = 60;

/** Normal games must last at least this many plies (the life activation turn must be crossed well). */
export const MIN_PLIES = 60;
/** Seed attempts per game before the longest attempt is kept. */
const MAX_ATTEMPTS = 60;

/** Probability per ply of proposing a rejected action before the real one. */
const REJECT_PROBABILITY = 0.05;
/** Probability of a pass per ply for `random-with-passes`. */
const PASS_PROBABILITY = 0.01;
/** Probability that `bob-mixed` plays Bob's move instead of a random one. */
const BOB_PROBABILITY = 0.5;
/** Probability that a random move is restricted to points next to stones. */
const CLUSTER_PROBABILITY = 1;

export interface RejectedProposal {
  action: Action;
  reason: RejectReason;
}

/** Engine state fields recorded after a ply (shared with the diff server). */
export interface StateSnapshot {
  board: string;
  toMove: Team;
  turnNumber: number;
  consecutivePasses: number;
  status: 'playing' | 'ended';
  result?: GameResult;
  legalMoves: number[];
}

export interface GamePly extends StateSnapshot {
  action: Action;
  /** Proposals the Engine rejected just before `action` (the state did not change). */
  rejected: RejectedProposal[];
}

export interface GoldenGame {
  name: string;
  config: CaseConfig;
  seed: number;
  policy: GamePolicy;
  /** Set for games that stop when `turnNumber` reaches this value. */
  maxTurns?: number;
  actions: Action[];
  /** Position before the first action. */
  initial: StateSnapshot;
  plies: GamePly[];
  result?: GameResult;
  /** Area score of the final board with the game configuration. */
  finalScore: ScoreResult;
}

export const boardString = (b: Uint8Array): string => Array.from(b).join('');

/** Snapshot of a state, including its legal placements. */
export function snapshot(state: GameState, legal: number[] = legalMoves(state)): StateSnapshot {
  const s: StateSnapshot = {
    board: boardString(state.board),
    toMove: state.toMove,
    turnNumber: state.turnNumber,
    consecutivePasses: state.consecutivePasses,
    status: state.status,
    legalMoves: legal,
  };
  if (state.result) s.result = state.result;
  return s;
}

/**
 * Uniform random legal placement. With probability CLUSTER_PROBABILITY the choice is
 * limited to legal points next to existing stones, because scattered stones all die at the
 * life activation turn and the games would end there (empty board, forced passes).
 */
function pickLegalOrPass(rng: Mulberry32, state: GameState, legal: number[], passProbability: number): Action {
  if (legal.length === 0 || rng.next() < passProbability) return { type: 'pass' };
  let pool = legal;
  if (rng.next() < CLUSTER_PROBABILITY) {
    const near = new Set(bobCandidatePoints(state.board));
    const local = legal.filter((p) => near.has(p));
    if (local.length > 0) pool = local;
  }
  return { type: 'place', point: pool[Math.floor(rng.next() * pool.length)]! };
}

function chooseAction(policy: GamePolicy, state: GameState, legal: number[], rng: Mulberry32): Action {
  switch (policy) {
    case 'random-legal':
      return pickLegalOrPass(rng, state, legal, 0);
    case 'random-with-passes':
      return pickLegalOrPass(rng, state, legal, PASS_PROBABILITY);
    case 'bob-mixed':
      if (rng.next() < BOB_PROBABILITY) return bobBestAction(state, { rng: () => rng.next() });
      return pickLegalOrPass(rng, state, legal, 0);
  }
}

/** Proposes an empty point the Engine rejects (suicide or superko), if one exists. */
function proposeRejected(state: GameState, legal: number[], rng: Mulberry32): RejectedProposal | null {
  if (rng.next() >= REJECT_PROBABILITY) return null;
  const legalSet = new Set(legal);
  const illegal: number[] = [];
  for (let p = 0; p < state.board.length; p++) {
    if (state.board[p] === 0 && !legalSet.has(p)) illegal.push(p);
  }
  if (illegal.length === 0) return null;
  const action: Action = { type: 'place', point: illegal[Math.floor(rng.next() * illegal.length)]! };
  const r = applyAction(state, action);
  return r.ok ? null : { action, reason: r.reason };
}

export interface PlayGameOptions {
  size: CaseSize;
  policy: GamePolicy;
  seed: number;
  name: string;
  maxTurns?: number;
}

/** Plays one seeded game and records every ply. */
export function playGoldenGame(opts: PlayGameOptions): GoldenGame {
  const config = caseConfig(opts.size);
  const rng = new Mulberry32(opts.seed);
  let state = newGame(config);
  let legal = legalMoves(state);
  const initial = snapshot(state, legal);
  const actions: Action[] = [];
  const plies: GamePly[] = [];
  let policyPlies = 0;

  while (state.status === 'playing') {
    if (opts.maxTurns !== undefined && state.turnNumber >= opts.maxTurns) break;
    let action: Action;
    let rejected: RejectedProposal[] = [];
    if (opts.maxTurns === undefined && policyPlies >= POLICY_PLIES) {
      action = { type: 'pass' };
    } else {
      const proposal = proposeRejected(state, legal, rng);
      if (proposal) rejected = [proposal];
      action = chooseAction(opts.policy, state, legal, rng);
      policyPlies++;
    }
    const r = applyAction(state, action);
    if (!r.ok) throw new Error(`${opts.name}: Engine rejected a legal action (${r.reason})`);
    state = r.state;
    legal = legalMoves(state);
    actions.push(action);
    plies.push({ action, rejected, ...snapshot(state, legal) });
  }

  const game: GoldenGame = {
    name: opts.name,
    config,
    seed: opts.seed,
    policy: opts.policy,
    actions,
    initial,
    plies,
    finalScore: scoreArea(state),
  };
  if (opts.maxTurns !== undefined) game.maxTurns = opts.maxTurns;
  if (state.result) game.result = state.result;
  return game;
}

/**
 * Plays attempts with seeds derived from opts.seed until one lasts long enough: at least
 * MIN_PLIES plies, or maxTurns reached for truncated games. Short games are common
 * because Life empties sparse boards. The recorded seed is the one that was used, so the
 * game can be replayed from it. Falls back to the longest attempt.
 */
export function playAcceptedGame(opts: PlayGameOptions): GoldenGame {
  let best: GoldenGame | undefined;
  for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
    const seed = attempt === 0 ? opts.seed : deriveSeed(opts.seed, attempt);
    const g = playGoldenGame({ ...opts, seed });
    const ok = opts.maxTurns !== undefined ? g.result === undefined : g.plies.length >= MIN_PLIES;
    if (ok) return g;
    if (!best || g.plies.length > best.plies.length) best = g;
  }
  return best!;
}

/** Games for one board size: 60 normal games and 10 that stop at `maxTurns`. */
export function buildGamesForSize(size: CaseSize): GoldenGame[] {
  const out: GoldenGame[] = [];
  GAME_POLICIES.forEach((policy, policyIndex) => {
    for (let i = 0; i < GAMES_PER_POLICY; i++) {
      out.push(
        playAcceptedGame({
          size,
          policy,
          seed: deriveSeed(GAMES_SEED, size, policyIndex, i),
          name: `game-${size}-${policy}-${i}`,
        }),
      );
    }
  });
  for (let i = 0; i < MAX_TURN_GAMES_PER_SIZE; i++) {
    const policyIndex = i % GAME_POLICIES.length;
    const policy = GAME_POLICIES[policyIndex]!;
    out.push(
      playAcceptedGame({
        size,
        policy,
        seed: deriveSeed(GAMES_SEED, size, policyIndex, GAMES_PER_POLICY + i),
        name: `game-${size}-maxturns-${policy}-${i}`,
        maxTurns: MAX_TURNS,
      }),
    );
  }
  return out;
}

/** Every golden game for sizes 9, 13 and 19, in a fixed order. */
export function buildGames(): GoldenGame[] {
  return CASE_SIZES.flatMap((size) => buildGamesForSize(size));
}
