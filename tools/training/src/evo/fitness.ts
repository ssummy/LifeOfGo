/**
 * Evo Bot fitness games (design section 5). `playEvoGame` uses `chooseEvoMove` for Evolved sides
 * (the same function the browser runs, including the candidate cap) and `bobBestAction` for the
 * anchor. A game ends by two passes or at `maxTurns`, scored with `scoreArea`.
 */
import { DEFAULT_CONFIG, applyAction, newGame, scoreArea } from '@go-life/engine';
import type { Action, GameConfig, GameState, Team } from '@go-life/engine';
import { Mulberry32, chooseEvoMove, deriveSeed } from '@go-life/learned';
import type { HeuristicManifest } from '@go-life/learned';
import { bobBestAction } from '../../../../packages/client/src/ai/bob';
import type { GameSpec } from './schedule';

export interface EvoGameConfig {
  /** Games with `turnNumber` at or above this value are scored with `scoreArea`. */
  maxTurns: number;
  featureCount: number;
  maxCandidates: number;
  /** Overrides on top of the Engine `DEFAULT_CONFIG`. */
  game?: Partial<GameConfig>;
}

/** Search radius of the Evo Bot candidate ring (design section 5). */
export const EVO_RADIUS = 2;

export interface EvoGameResult {
  winner: Team | 'draw';
  plies: number;
  /** True when the game stopped at `maxTurns`. */
  truncated: boolean;
}

/** The manifest fields `chooseEvoMove` reads are `search`; the rest are placeholders. */
export function evoSearchManifest(cfg: Pick<EvoGameConfig, 'featureCount' | 'maxCandidates'>): HeuristicManifest {
  return {
    formatVersion: 1,
    player: 'evo-bot',
    supportedSizes: [9, 13, 19],
    weightsFile: 'weights.bin',
    weightBytes: cfg.featureCount * 4,
    sha256: '',
    sizeCapBytes: 0,
    seed: 0,
    trainedAt: '1970-01-01T00:00:00.000Z',
    progress: { unit: 'generation', count: 0, trainingSeconds: 0 },
    experimental: true,
    kind: 'heuristic-weights',
    featureSetVersion: `feat-v1/${cfg.featureCount}`,
    weightCount: cfg.featureCount,
    search: { radius: EVO_RADIUS, maxCandidates: cfg.maxCandidates },
  };
}

/** Stream tags for the per-side generators of a game. */
const SIDE_STREAM = { black: 0, white: 1 } as const;

/**
 * Plays one scheduled game. `black` and `white` are the weights of an Evo side, or `'bob'`.
 * Each side's generator is `Mulberry32(deriveSeed(spec.seed, side))`.
 */
export function playEvoGame(
  spec: Pick<GameSpec, 'seed'>,
  black: Float32Array | 'bob',
  white: Float32Array | 'bob',
  cfg: EvoGameConfig,
): EvoGameResult {
  const manifest = evoSearchManifest(cfg);
  const rngs = {
    black: new Mulberry32(deriveSeed(spec.seed, SIDE_STREAM.black)),
    white: new Mulberry32(deriveSeed(spec.seed, SIDE_STREAM.white)),
  };
  let state: GameState = newGame({ ...DEFAULT_CONFIG, ...cfg.game });
  let plies = 0;
  let truncated = false;

  while (state.status === 'playing') {
    if (state.turnNumber >= cfg.maxTurns) {
      truncated = true;
      break;
    }
    const side = state.toMove;
    const rng = rngs[side];
    const who = side === 'black' ? black : white;
    let action: Action;
    if (who === 'bob') {
      action = bobBestAction(state, { rng: () => rng.next() });
    } else {
      const move = chooseEvoMove(state, who, manifest, rng);
      action = move.kind === 'action' ? move.action : { type: 'pass' };
    }
    const r = applyAction(state, action);
    if (!r.ok) throw new Error(`evo game: Engine rejected a chosen action (${r.reason})`);
    state = r.state;
    plies++;
  }

  const winner: Team | 'draw' = truncated ? scoreArea(state).winner : (state.result?.winner ?? 'draw');
  return { winner, plies, truncated };
}

/** Game score for one side: win 1, draw 0.5, loss 0. */
export function sideScore(winner: Team | 'draw', side: Team): number {
  return winner === 'draw' ? 0.5 : winner === side ? 1 : 0;
}

/**
 * Fitness of each individual: the mean score over the games it played (Bob games included).
 * `results[i]` belongs to `specs[i]`. An individual without games gets 0.
 */
export function computeFitness(
  specs: readonly GameSpec[],
  results: readonly Pick<EvoGameResult, 'winner'>[],
  populationSize: number,
): number[] {
  if (specs.length !== results.length) throw new RangeError('specs and results differ in length');
  const total = new Array<number>(populationSize).fill(0);
  const games = new Array<number>(populationSize).fill(0);
  specs.forEach((s, i) => {
    const w = results[i]!.winner;
    if (s.blackId !== 'bob') {
      total[s.blackId]! += sideScore(w, 'black');
      games[s.blackId]!++;
    }
    if (s.whiteId !== 'bob') {
      total[s.whiteId]! += sideScore(w, 'white');
      games[s.whiteId]!++;
    }
  });
  return total.map((t, i) => (games[i]! > 0 ? t / games[i]! : 0));
}
