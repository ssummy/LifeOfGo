import { applyAction, legalMoves } from '@go-life/engine';
import type { Action, GameConfig, GameState, Point, Team } from '@go-life/engine';

export type Playback = 'running' | 'paused' | 'finished';

export const MOVE_DELAYS_MS = [0, 250, 500, 1000, 2000] as const;
export type MoveDelay = (typeof MOVE_DELAYS_MS)[number];
export const DEFAULT_MOVE_DELAY_MS: MoveDelay = 500;

/** Move cap that guarantees termination in practice. */
export function moveCap(size: GameConfig['size']): number {
  return 4 * size * size;
}

export type PlaybackEvent = 'pause' | 'resume' | 'game-ended';

export function nextPlayback(p: Playback, e: PlaybackEvent): Playback {
  if (e === 'game-ended') return 'finished';
  if (p === 'running' && e === 'pause') return 'paused';
  if (p === 'paused' && e === 'resume') return 'running';
  return p;
}

export interface SpectatorControls {
  pause: boolean;
  resume: boolean;
  step: boolean;
  restart: boolean;
  newGame: boolean;
  stop: boolean;
  place: false;
  pass: false;
  resign: false;
  undo: false;
}

export function controlsFor(p: Playback, status: GameState['status']): SpectatorControls {
  return {
    pause: p === 'running',
    resume: p === 'paused',
    step: p === 'paused' && status === 'playing',
    restart: p === 'finished',
    newGame: p === 'finished',
    stop: p !== 'finished',
    place: false,
    pass: false,
    resign: false,
    undo: false,
  };
}

export interface MoveView {
  moveNumber: number;
  lastMover: Team | null;
  toMove: Team | null;
  lastPoint: Point | null;
  passedTeam: Team | null;
  stones: { black: number; white: number };
}

export function moveView(state: GameState): MoveView {
  const last = state.history.length > 0 ? state.history[state.history.length - 1] : undefined;
  let black = 0;
  let white = 0;
  for (let i = 0; i < state.board.length; i++) {
    const c = state.board[i];
    if (c === 1) black++;
    else if (c === 2) white++;
  }
  return {
    moveNumber: state.history.length,
    lastMover: last ? last.team : null,
    toMove: state.status === 'ended' ? null : state.toMove,
    lastPoint: last && last.action.type === 'place' ? last.action.point : null,
    passedTeam: last && last.action.type === 'pass' ? last.team : null,
    stones: { black, white },
  };
}

/** True when `state` must be ended by passes because the cap was reached. */
export function capReached(state: GameState): boolean {
  return state.history.length >= moveCap(state.config.size);
}

/** Picks the action to apply: AI action if usable, else random legal placement, else pass. */
export function chooseAction(
  state: GameState,
  ai: Action | null,
  rng: () => number,
): { action: Action; usedFallback: boolean } {
  if (ai !== null && ai.type !== 'resign' && applyAction(state, ai).ok) {
    return { action: ai, usedFallback: false };
  }
  const moves = legalMoves(state);
  if (moves.length === 0) return { action: { type: 'pass' }, usedFallback: true };
  const idx = Math.min(moves.length - 1, Math.max(0, Math.floor(rng() * moves.length)));
  return { action: { type: 'place', point: moves[idx] as Point }, usedFallback: true };
}
