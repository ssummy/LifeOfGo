/**
 * Node reference self-play game (design section 4, "Self-play on the GameBatch").
 *
 * One `Mulberry32` per game seeded `deriveSeed(masterSeed, iteration, gameIndex)`,
 * `sampleRlMove` with a two-level temperature schedule, `applyAction` for the rules and
 * `scoreArea` when `maxTurns` is reached. `resign` is never played.
 */
import { applyAction, newGame, scoreArea } from '@go-life/engine';
import type { GameConfig, GameState, Team } from '@go-life/engine';
import {
  Mulberry32,
  SAMPLE_FLAG_PASS_ALLOWED,
  deriveSeed,
  encodePacked,
  sampleRlMove,
} from '@go-life/learned';
import type { PolicyValueManifest, PolicyValueModel, Sample } from '@go-life/learned';
import { chooseOpening } from '../openings/choose';

export interface SelfPlayConfig {
  /** Game configuration; the base is the Engine `DEFAULT_CONFIG`. */
  game?: Partial<GameConfig>;
  /** Plies of a game that stop when `turnNumber` reaches this value (scored with `scoreArea`). */
  maxTurns: number;
  /** Temperature for the first `tempMoves` plies. */
  tempEarly: number;
  /** Number of plies played with `tempEarly`. */
  tempMoves: number;
  /** Temperature after `tempMoves` plies. */
  tempLate: number;
  /** Manifest of the network (provides `passMinTurn`). */
  manifest: PolicyValueManifest;
  /**
   * Optional opening provider. Absent, or `share` 0, or no moves: every game starts from the empty board and the
   * opening stream is not read (Requirement 22.25).
   */
  openings?: OpeningsProvider;
}

/** Opening_Positions as move lists (point index, or -1 for a pass), chosen per game with `chooseOpening`. */
export interface OpeningsProvider {
  /** Opening_Share of this iteration, 0 to 1. */
  share: number;
  /** Move lists of the selected positions, replayed from `newGame` so the superko history is kept. */
  moves: readonly (readonly number[])[];
}

export const DEFAULT_SELFPLAY_TEMPS = { tempEarly: 1.0, tempMoves: 30, tempLate: 0.5, maxTurns: 300 } as const;

export interface PlayedGame {
  samples: Sample[];
  /** Winner of the game; `draw` gives reward 0 to both sides. */
  winner: Team | 'draw';
  /** Plies played (one per sample). */
  plies: number;
  /** True when the game stopped at `maxTurns` instead of by two passes. */
  truncated: boolean;
}

/** Reward for the side to move: +1 win, -1 loss, 0 draw. */
function rewardFor(toMove: Team, winner: Team | 'draw'): number {
  if (winner === 'draw') return 0;
  return winner === toMove ? 1 : -1;
}

/** Replays an Opening_Position move list with `applyAction`. Throws when the Engine rejects a move. */
function replayOpening(start: GameState, moves: readonly number[], gameIndex: number): GameState {
  let state = start;
  moves.forEach((m, i) => {
    const r = applyAction(state, m < 0 ? { type: 'pass' } : { type: 'place', point: m });
    if (!r.ok) throw new Error(`self-play: Engine rejected opening move ${i} of game ${gameIndex} (${r.reason})`);
    state = r.state;
  });
  if (state.status !== 'playing') throw new Error(`self-play: opening of game ${gameIndex} ends the game`);
  return state;
}

/** Plays one self-play game and returns its samples with rewards filled in. */
export function playGame(
  masterSeed: number,
  iteration: number,
  gameIndex: number,
  net: PolicyValueModel,
  cfg: SelfPlayConfig,
): PlayedGame {
  const rng = new Mulberry32(deriveSeed(masterSeed, iteration, gameIndex));
  let state: GameState = newGame(cfg.game);
  const op = cfg.openings;
  if (op && op.share > 0 && op.moves.length > 0) {
    const pick = chooseOpening(masterSeed, iteration, gameIndex, op.share, op.moves.length);
    if (pick !== null) state = replayOpening(state, op.moves[pick]!, gameIndex);
  }
  const samples: Sample[] = [];
  const movers: Team[] = [];
  let truncated = false;

  while (state.status === 'playing') {
    if (state.turnNumber >= cfg.maxTurns) {
      truncated = true;
      break;
    }
    const ply = samples.length;
    const temperature = ply < cfg.tempMoves ? cfg.tempEarly : cfg.tempLate;
    const move = sampleRlMove(state, net, cfg.manifest, rng, temperature);
    if (move.kind === 'fallback') throw new Error(`self-play: non-finite network output (game ${gameIndex}, ply ${ply})`);

    const packed = encodePacked(state);
    const size = state.config.size;
    const passAllowed = state.turnNumber >= cfg.manifest.policy.passMinTurn;
    samples.push({
      bits: packed.bits,
      scalars: packed.scalars,
      action: move.action.type === 'place' ? move.action.point : size * size,
      reward: 0,
      temperature,
      flags: passAllowed ? SAMPLE_FLAG_PASS_ALLOWED : 0,
    });
    movers.push(state.toMove);

    const r = applyAction(state, move.action);
    if (!r.ok) throw new Error(`self-play: Engine rejected a sampled action (${r.reason})`);
    state = r.state;
  }

  const winner: Team | 'draw' = truncated ? scoreArea(state).winner : (state.result?.winner ?? 'draw');
  samples.forEach((s, i) => {
    s.reward = rewardFor(movers[i]!, winner);
  });
  return { samples, winner, plies: samples.length, truncated };
}
