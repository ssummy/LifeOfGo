import { boardSize, getNeighborTable } from './board';
import type { Board } from './board';

/**
 * One simultaneous Life generation with team-specific counting.
 * Reads only `board` and writes to a new array; the input is never mutated.
 *
 * - Empty point: becomes black/white if exactly 3 friendly Moore neighbors of
 *   that team; a 3/3 tie stays empty.
 * - Stone: survives if it has 2 or 3 friendly neighbors and at most 3 total
 *   neighbors; otherwise removed.
 */
export function lifeGeneration(board: Board): Board {
  const moore = getNeighborTable(boardSize(board)).moore;
  const next = new Uint8Array(board.length);
  for (let p = 0; p < board.length; p++) {
    let black = 0;
    let white = 0;
    for (const n of moore[p]!) {
      const c = board[n];
      if (c === 1) black++;
      else if (c === 2) white++;
    }
    const cell = board[p]!;
    if (cell === 0) {
      if (black === 3 && white !== 3) next[p] = 1;
      else if (white === 3 && black !== 3) next[p] = 2;
    } else {
      const friendly = cell === 1 ? black : white;
      if ((friendly === 2 || friendly === 3) && black + white <= 3) next[p] = cell;
    }
  }
  return next;
}
