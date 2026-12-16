import type { GameConfig, Team } from './types';

/** The Position after full Turn_Resolution of a placement. */
export interface ResolvedPosition {
  board: Uint8Array;
  /** Player to move next. */
  toMove: Team;
  /** Turn number of the placement being checked. */
  turnNumber: number;
  /** Key of this position, see `positionKey`. */
  key: string;
}

/** Read-only view of earlier positions. */
export interface HistoryView {
  positionKeys: ReadonlySet<string>;
}

export interface RepetitionRule {
  readonly id: string;
  /** Called after Turn_Resolution for a placement. Return true if the move must be rejected. */
  isViolation(candidate: ResolvedPosition, history: HistoryView, config: GameConfig): boolean;
}

/** Position key: board contents (one digit per point) plus the player to move. */
export function positionKey(board: Uint8Array, toMove: Team): string {
  let s = toMove === 'black' ? 'b:' : 'w:';
  for (let i = 0; i < board.length; i++) s += board[i];
  return s;
}

export const PositionalSuperko: RepetitionRule = {
  id: 'positional-superko',
  isViolation(candidate, history) {
    return history.positionKeys.has(candidate.key);
  },
};

/** Unimplemented stub (Requirements 7.6 to 7.8 are optional). */
export const BorderRule: RepetitionRule = {
  id: 'border',
  isViolation() {
    throw new Error('Border repetition rule is not implemented');
  },
};

export const repetitionRules: Readonly<Record<GameConfig['repetitionRule'], RepetitionRule>> = {
  'positional-superko': PositionalSuperko,
  border: BorderRule,
};

export function getRepetitionRule(id: GameConfig['repetitionRule']): RepetitionRule {
  return repetitionRules[id];
}
