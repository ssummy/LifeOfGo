import { boardSize, getNeighborTable } from './board';
import type { GameState, ScoreBreakdown, Team } from './types';

export interface ScoreResult {
  black: ScoreBreakdown;
  white: ScoreBreakdown;
  winner: Team | 'draw';
}

/**
 * Area scoring (Requirement 8). All stones count as alive.
 * An empty region belongs to a team only if every bordering stone is that team's.
 * Regions bordering both teams, or no stones, belong to nobody.
 */
export function scoreArea(state: Pick<GameState, 'board' | 'config'>): ScoreResult {
  const { board, config } = state;
  const nb = getNeighborTable(boardSize(board)).orthogonal;
  const seen = new Uint8Array(board.length);
  const stones = [0, 0, 0];
  const area = [0, 0, 0];

  for (let p = 0; p < board.length; p++) {
    const c = board[p]!;
    if (c !== 0) {
      stones[c]!++;
      continue;
    }
    if (seen[p]) continue;
    const region: number[] = [p];
    seen[p] = 1;
    let borders = 0; // bit 1 = black, bit 2 = white
    for (let i = 0; i < region.length; i++) {
      for (const n of nb[region[i]!]!) {
        const v = board[n]!;
        if (v === 0) {
          if (!seen[n]) {
            seen[n] = 1;
            region.push(n);
          }
        } else {
          borders |= v;
        }
      }
    }
    if (borders === 1 || borders === 2) area[borders]! += region.length;
  }

  const make = (c: 1 | 2): ScoreBreakdown => {
    const komi = c === 2 ? config.komi : 0;
    return { stones: stones[c]!, area: area[c]!, komi, total: stones[c]! + area[c]! + komi };
  };
  const black = make(1);
  const white = make(2);
  const winner: Team | 'draw' =
    black.total > white.total ? 'black' : white.total > black.total ? 'white' : 'draw';
  return { black, white, winner };
}
