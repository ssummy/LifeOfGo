import { lifeGeneration, type Board, type Point } from '@go-life/engine';

export interface LifePreview {
  /** Empty now, occupied after the next Life generation. */
  born: Point[];
  /** Occupied now, empty after the next Life generation. */
  dying: Point[];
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
