import {
  boardSize,
  findAllGroups,
  findGroup,
  getNeighborTable,
  type Board,
  type NeighborTable,
} from './board';
import type { Point, Team } from './types';

export function teamCell(team: Team): 1 | 2 {
  return team === 'black' ? 1 : 2;
}

export function opponentOf(team: Team): Team {
  return team === 'black' ? 'white' : 'black';
}

/**
 * Remove every zero-liberty group of `team` from `board`.
 * Mutates `board` in place and returns the removed points (callers copy first
 * when they need the original).
 */
export function captureZeroLiberty(board: Board, team: Team, table?: NeighborTable): Point[] {
  const cell = teamCell(team);
  const removed: Point[] = [];
  for (const g of findAllGroups(board, table)) {
    if (g.team === cell && g.liberties.length === 0) {
      for (const p of g.stones) {
        board[p] = 0;
        removed.push(p);
      }
    }
  }
  return removed;
}

/**
 * After `placed` was set to `team`'s stone, remove enemy groups orthogonally
 * adjacent to it that have zero liberties. Mutates `board` in place and
 * returns the removed points.
 */
export function captureAdjacentEnemies(
  board: Board,
  placed: Point,
  team: Team,
  table?: NeighborTable,
): Point[] {
  const t = table ?? getNeighborTable(boardSize(board));
  const enemy = teamCell(opponentOf(team));
  const removed: Point[] = [];
  for (const n of t.orthogonal[placed]!) {
    if (board[n] !== enemy) continue; // empty, friendly, or already captured
    const g = findGroup(board, n, t);
    if (g && g.liberties.length === 0) {
      for (const p of g.stones) {
        board[p] = 0;
        removed.push(p);
      }
    }
  }
  return removed;
}
