/**
 * Evo-versus-Evo games for the optional warm start of the lookahead trainer (Requirement 28, design section 11).
 *
 * Both sides play `chooseEvoMove` with the shipped Evo Bot weights on the TypeScript Engine. Evo Bot is nearly
 * deterministic, so each ply is replaced with probability `explore` by a uniformly drawn legal candidate of Evo
 * Bot's own candidate set; otherwise the game would repeat. One `Mulberry32` per game is seeded
 * `deriveSeed(masterSeed, WARM_START_ITERATION, gameIndex)`: the games depend on the seed, the game index and the
 * artifact only. `resign` is never played, and a game that reaches `maxTurns` is scored with `scoreArea`.
 *
 * One sample per ply describes the afterstate (the state after the move, `encodePacked`, relative to the side
 * to move in it). The sample file format of `samples.ts` is reused with these meanings:
 *   - `reward`: result of the side that moved (+1 win, -1 loss, 0 draw);
 *   - `temperature`: Evo Bot's evaluation of the move for the mover (`scoreFeatures`; 0 for a terminal afterstate);
 *   - `action`: point of the move, or size * size for a pass;
 *   - `flags`: bit 1 (value 2) terminal afterstate, bit 2 (value 4) last ply of the game.
 */
import { applyAction, newGame, scoreArea } from '@go-life/engine';
import type { Action, GameState, Team } from '@go-life/engine';
import {
  Mulberry32,
  chooseEvoMove,
  deriveSeed,
  encodePacked,
  evoCandidates,
  extractFeatures,
  scoreFeatures,
} from '@go-life/learned';
import type { HeuristicManifest, Sample } from '@go-life/learned';

/** Iteration slot of the seed derivation; self-play iterations are small non-negative integers. */
export const WARM_START_ITERATION = 0xffffffff;
export const FLAG_TERMINAL = 2;
export const FLAG_LAST_PLY = 4;

export interface WarmGameConfig {
  boardSize: number;
  maxTurns: number;
  /** Probability per ply of replacing Evo Bot's move with a random candidate. */
  explore: number;
}

export interface WarmGame {
  samples: Sample[];
  winner: Team | 'draw';
  truncated: boolean;
}

function rewardFor(mover: Team, winner: Team | 'draw'): number {
  if (winner === 'draw') return 0;
  return winner === mover ? 1 : -1;
}

/** Chooses the action of one ply: a random Evo candidate with probability `explore`, else Evo Bot's move. */
function choose(state: GameState, weights: Float32Array, manifest: HeuristicManifest, rng: Mulberry32, explore: number): Action {
  const roll = rng.next();
  if (roll < explore) {
    const cands = evoCandidates(state.board, manifest.search.radius, manifest.search.maxCandidates);
    const pick = cands[Math.min(cands.length - 1, Math.floor(rng.next() * cands.length))];
    if (pick !== undefined) {
      const action: Action = { type: 'place', point: pick };
      if (applyAction(state, action).ok) return action;
    }
  }
  const move = chooseEvoMove(state, weights, manifest, rng);
  if (move.kind !== 'action') throw new Error(`warm start: Evo Bot returned no move (${move.reason})`);
  return move.action;
}

export function playWarmGame(
  masterSeed: number,
  gameIndex: number,
  weights: Float32Array,
  manifest: HeuristicManifest,
  cfg: WarmGameConfig,
): WarmGame {
  const rng = new Mulberry32(deriveSeed(masterSeed, WARM_START_ITERATION, gameIndex));
  let state: GameState = newGame({ size: cfg.boardSize as 9 | 13 | 19 });
  const L = weights.length;
  const feats = new Float64Array(L);
  const samples: Sample[] = [];
  const movers: Team[] = [];
  let truncated = false;
  const n = cfg.boardSize * cfg.boardSize;

  while (state.status === 'playing') {
    if (state.turnNumber >= cfg.maxTurns) {
      truncated = true;
      break;
    }
    const action = choose(state, weights, manifest, rng, cfg.explore);
    const r = applyAction(state, action);
    if (!r.ok) throw new Error(`warm start: Engine rejected a chosen action (${r.reason})`);
    const terminal = r.state.status !== 'playing';
    let score = 0;
    if (!terminal) {
      extractFeatures(state, r.state, r.trace, action, L, feats);
      score = scoreFeatures(weights, feats);
    }
    const packed = encodePacked(r.state);
    samples.push({
      bits: packed.bits,
      scalars: packed.scalars,
      action: action.type === 'place' ? action.point : n,
      reward: 0,
      temperature: score,
      flags: terminal ? FLAG_TERMINAL : 0,
    });
    movers.push(state.toMove);
    state = r.state;
  }

  const winner: Team | 'draw' = truncated ? scoreArea(state).winner : (state.result?.winner ?? 'draw');
  samples.forEach((s, i) => {
    s.reward = rewardFor(movers[i]!, winner);
  });
  const last = samples[samples.length - 1];
  if (last) last.flags |= FLAG_LAST_PLY;
  return { samples, winner, truncated };
}
