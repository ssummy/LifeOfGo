/**
 * One Arena game (Requirements 15.1, 15.3, 15.11). Runs on the TypeScript Engine only (Requirement 6.32).
 * A game ends by two passes, or is scored with `scoreArea` when `turnNumber` reaches `maxTurns`.
 */
import { DEFAULT_CONFIG, applyAction, newGame, scoreArea } from '@go-life/engine';
import type { GameConfig, GameState, Team } from '@go-life/engine';
import { deriveSeed } from '@go-life/learned';
import type { Agent } from './agents';

export interface MatchConfig {
  /** Games stop when `turnNumber` reaches this value and are scored with `scoreArea`. */
  maxTurns: number;
  /** Overrides on top of the Engine `DEFAULT_CONFIG` (board size, ...). The default is 19x19. */
  game?: Partial<GameConfig>;
}

export const DEFAULT_ARENA_MAX_TURNS = 300;

export interface MatchResult {
  winner: Team | 'draw';
  plies: number;
  /** True when the game stopped at `maxTurns`. */
  truncated: boolean;
}

const SIDE_STREAM = { black: 0, white: 1 } as const;

/**
 * Plays one game. The seed of the agent move is `deriveSeed(seed, side, turnNumber)`, so a game is
 * a pure function of `seed` for deterministic agents. Throws when an agent returns a rejected action.
 */
export function playMatchGame(black: Agent, white: Agent, seed: number, cfg: MatchConfig): MatchResult {
  let state: GameState = newGame({ ...DEFAULT_CONFIG, ...cfg.game });
  let plies = 0;
  let truncated = false;
  while (state.status === 'playing') {
    if (state.turnNumber >= cfg.maxTurns) {
      truncated = true;
      break;
    }
    const side = state.toMove;
    const agent = side === 'black' ? black : white;
    const action = agent(state, deriveSeed(seed, SIDE_STREAM[side], state.turnNumber));
    const r = applyAction(state, action);
    if (!r.ok) throw new Error(`arena: Engine rejected the ${side} action (${r.reason})`);
    state = r.state;
    plies++;
  }
  const winner: Team | 'draw' = truncated ? scoreArea(state).winner : (state.result?.winner ?? 'draw');
  return { winner, plies, truncated };
}

export type Outcome = 'win' | 'loss' | 'draw';

/** Outcome of a game from the point of view of the side `learned`. */
export function outcomeFor(winner: Team | 'draw', learned: Team): Outcome {
  if (winner === 'draw') return 'draw';
  return winner === learned ? 'win' : 'loss';
}
