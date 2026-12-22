/**
 * Opening choice (design section 9). The Python `choose_opening` uses the same arithmetic.
 * Reads no batch state, so a game's choice never depends on its batch neighbors.
 */
import { Mulberry32, OPENING_TAG, deriveSeed } from '@go-life/learned';

/**
 * Returns the index of the opening to start from, or `null` for the empty board.
 * Draw 1 decides (`u1 >= share` means empty board), draw 2 picks the index.
 */
export function chooseOpening(
  seed: number,
  iteration: number,
  gameIndex: number,
  share: number,
  count: number,
): number | null {
  const rng = new Mulberry32(deriveSeed(seed, iteration, gameIndex, OPENING_TAG));
  const u1 = rng.next();
  if (!(u1 < share) || count <= 0) return null;
  const u2 = rng.next();
  return Math.min(count - 1, Math.floor(u2 * count));
}
