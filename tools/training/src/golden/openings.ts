/**
 * Opening golden vectors (design sections 8.2 and 9, Requirement 22.14, 22.15, 22.19).
 *
 * A small seeded library (sizes 9 and 19) with positions before, at and after the life activation turn, both
 * sides to move, and positions after a pass. Every position records the TypeScript state reached by replaying
 * its moves, the superko position keys along the replay, the legal move set, and a grid of `chooseOpening`
 * results. Kept small on purpose: the file is committed next to the 22 MB games corpus.
 */
import { DEFAULT_CONFIG, applyAction, legalMoves, newGame } from '@go-life/engine';
import type { GameState } from '@go-life/engine';
import { deriveSeed } from '@go-life/learned';
import { proliferatorBestAction } from '../../../../packages/client/src/ai/proliferator';
import { createRng } from '../../../../packages/client/src/ai/search';
import { chooseOpening } from '../openings/choose';
import { generateSlot, libraryGameConfig } from '../openings/generate';
import type { GeneratorConfig } from '../openings/generate';

/** Seed of the golden opening library. */
export const OPENINGS_SEED = 31415926;
/** Generated slots per side and board size. */
const GENERATED_PER_SIDE = 2;
/** Ply range of the generated slots. It straddles the activation turn (15). */
const PLY_RANGE: [number, number] = [8, 30];
/** Hand-picked plies on the activation boundary, played by the Proliferator. */
const BOUNDARY_PLIES = [10, 14, 15, 16, 17, 24];
/** Prefix lengths that are followed by a pass. */
const PASS_AFTER = [11, 20];

export interface OpeningVector {
  kind: 'generated' | 'boundary' | 'after-pass';
  size: number;
  toMove: 'black' | 'white';
  ply: number;
  moves: number[];
  /** `positionKey` of the initial position and of the position after each move. */
  keys: string[];
  board: string;
  turnNumber: number;
  consecutivePasses: number;
  status: 'playing' | 'ended';
  legalMoves: number[];
}

const boardString = (b: Uint8Array): string => Array.from(b).join('');

/** Plays `ply` Proliferator moves (seeded) on a fresh game. */
export function proliferatorPrefix(size: 9 | 19, seed: number, ply: number): number[] {
  let state = newGame(libraryGameConfig(size));
  const moves: number[] = [];
  while (moves.length < ply) {
    const action = proliferatorBestAction(state, { rng: createRng(deriveSeed(seed, 2, moves.length)) });
    const r = applyAction(state, action);
    if (!r.ok) throw new Error(`golden openings: Engine rejected a Proliferator action (${r.reason})`);
    state = r.state;
    moves.push(action.type === 'place' ? action.point : -1);
  }
  return moves;
}

/** Replays `moves` through the Engine and records the vector. */
function record(kind: OpeningVector['kind'], size: 9 | 19, moves: number[]): OpeningVector {
  let state: GameState = newGame(libraryGameConfig(size));
  const keys: string[] = [[...state.positionKeys][0]!];
  for (const m of moves) {
    const r = applyAction(state, m < 0 ? { type: 'pass' } : { type: 'place', point: m });
    if (!r.ok) throw new Error(`golden openings: replay rejected an action (${r.reason})`);
    state = r.state;
    keys.push(state.history[state.history.length - 1]!.positionKey);
  }
  return {
    kind,
    size,
    toMove: state.toMove,
    ply: moves.length,
    moves,
    keys,
    board: boardString(state.board),
    turnNumber: state.turnNumber,
    consecutivePasses: state.consecutivePasses,
    status: state.status,
    legalMoves: legalMoves(state),
  };
}

/** Grid of `chooseOpening` inputs and their results. */
function buildChoices(): { seed: number; iteration: number; gameIndex: number; share: number; count: number; result: number | null }[] {
  const out = [];
  for (const seed of [0, 1, 20240611])
    for (const iteration of [0, 1, 7, 39])
      for (const gameIndex of [0, 1, 2, 63, 1000])
        for (const share of [0, 0.1, 0.5, 1])
          for (const count of [1, 7, 4000])
            out.push({ seed, iteration, gameIndex, share, count, result: chooseOpening(seed, iteration, gameIndex, share, count) });
  return out;
}

/** Builds the content of `openings.json`. */
export function buildOpenings(engineVersion: string): unknown {
  const activation = DEFAULT_CONFIG.lifeActivationTurn;
  const vectors: OpeningVector[] = [];
  for (const size of [9, 19] as const) {
    const cfg: GeneratorConfig = {
      librarySeed: OPENINGS_SEED + size,
      boardSize: size,
      perSide: GENERATED_PER_SIDE,
      plyRange: PLY_RANGE,
      postActivationShare: 0.5,
      bobMixShare: 0,
      engineVersion,
    };
    for (let slot = 0; slot < 2 * GENERATED_PER_SIDE; slot++) {
      const p = generateSlot(cfg, slot);
      vectors.push(record('generated', size, p.moves));
    }
    BOUNDARY_PLIES.forEach((ply, i) => {
      const seed = deriveSeed(OPENINGS_SEED, size, i);
      vectors.push(record('boundary', size, proliferatorPrefix(size, seed, ply)));
    });
    PASS_AFTER.forEach((ply, i) => {
      const seed = deriveSeed(OPENINGS_SEED, size, 100 + i);
      vectors.push(record('after-pass', size, [...proliferatorPrefix(size, seed, ply), -1]));
    });
  }
  return {
    lifeActivationTurn: activation,
    engineVersion,
    vectors,
    choices: buildChoices(),
  };
}
