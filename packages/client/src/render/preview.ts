import {
  findAllGroups,
  lifeAndCapture,
  lifeGeneration,
  type Board,
  type GameState,
  type Point,
} from '@go-life/engine';

export interface LifePreview {
  /** Empty now, occupied after the next Life generation. */
  born: Point[];
  /** Occupied now, empty after the next Life generation. */
  dying: Point[];
}

export interface TurnPreview extends LifePreview {
  /** Stones in a group with exactly one liberty now: the opponent can capture them with one move. */
  atari: Point[];
  /**
   * Stones the Go capture that follows the Life step would remove if the board were left as is,
   * as the Engine resolves a pass. These points refer to the board after the Life step, so a
   * point can be a stone that is born and then immediately captured.
   */
  capturedAfterLife: Point[];
}

/** One-step Life preview: the difference between the board and its next generation. */
export function previewLife(board: Board): LifePreview {
  const next = lifeGeneration(board);
  const born: Point[] = [];
  const dying: Point[] = [];
  for (let p = 0; p < board.length; p++) {
    const before = board[p] ?? 0;
    const after = next[p] ?? 0;
    if (before === 0 && after !== 0) born.push(p);
    else if (before !== 0 && after === 0) dying.push(p);
  }
  return { born, dying };
}

/** Stones of either team whose group has exactly one liberty. */
export function atariStones(board: Board): Point[] {
  const out: Point[] = [];
  for (const g of findAllGroups(board)) {
    if (g.liberties.length === 1) out.push(...g.stones);
  }
  return out.sort((a, b) => a - b);
}

/**
 * Preview of the next turn if nobody places a stone: the Life preview, the groups in atari, and
 * the stones the post-Life Go capture removes. The capture uses the Engine's own `lifeAndCapture`,
 * so it follows the activation turn and the capture order (opponent of the side to move first).
 */
export function previewTurn(state: Pick<GameState, 'board' | 'turnNumber' | 'config' | 'toMove'>): TurnPreview {
  const life = previewLife(state.board);
  const { removedByGoAfterLife } = lifeAndCapture(state.board.slice(), state);
  return {
    ...life,
    atari: atariStones(state.board),
    capturedAfterLife: [...removedByGoAfterLife].sort((a, b) => a - b),
  };
}