import type { Cell, Point } from './types';

/** Flat board, length size*size. 0 empty, 1 black, 2 white. */
export type Board = Uint8Array;

export type BoardSize = 9 | 13 | 19;

export const BOARD_SIZES: readonly BoardSize[] = [9, 13, 19];

export interface NeighborTable {
  readonly size: number;
  /** Orthogonal neighbors per point (2 to 4 entries). No wrap-around. */
  readonly orthogonal: readonly (readonly Point[])[];
  /** Moore neighbors per point (3 to 8 entries). No wrap-around. */
  readonly moore: readonly (readonly Point[])[];
}

export interface Group {
  team: 1 | 2;
  /** Stone points, in flood-fill order. */
  stones: Point[];
  /** Distinct empty orthogonal neighbors of the group. */
  liberties: Point[];
}

function buildTable(size: number): NeighborTable {
  const orthogonal: Point[][] = [];
  const moore: Point[][] = [];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const o: Point[] = [];
      const m: Point[] = [];
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || ny < 0 || nx >= size || ny >= size) continue;
          const p = ny * size + nx;
          m.push(p);
          if (dx === 0 || dy === 0) o.push(p);
        }
      }
      orthogonal.push(Object.freeze(o) as Point[]);
      moore.push(Object.freeze(m) as Point[]);
    }
  }
  return Object.freeze({
    size,
    orthogonal: Object.freeze(orthogonal),
    moore: Object.freeze(moore),
  });
}

const TABLES = new Map<number, NeighborTable>(
  BOARD_SIZES.map((s) => [s, buildTable(s)] as const),
);

/** Precomputed neighbor tables for sizes 9, 13, and 19. */
export function getNeighborTable(size: number): NeighborTable {
  const t = TABLES.get(size);
  if (!t) throw new RangeError(`Unsupported board size: ${size}`);
  return t;
}

/** Board side length from a flat board. */
export function boardSize(board: Board): number {
  const size = Math.round(Math.sqrt(board.length));
  if (size * size !== board.length) {
    throw new RangeError(`Board length ${board.length} is not a square`);
  }
  return size;
}

export function createBoard(size: number): Board {
  getNeighborTable(size);
  return new Uint8Array(size * size);
}

/**
 * Flood fill the orthogonally connected group containing `start`.
 * Returns null if `start` is empty.
 */
export function findGroup(board: Board, start: Point, table?: NeighborTable): Group | null {
  const team = board[start] as Cell;
  if (team === 0) return null;
  const nb = (table ?? getNeighborTable(boardSize(board))).orthogonal;
  const seen = new Uint8Array(board.length);
  const libSeen = new Uint8Array(board.length);
  const stones: Point[] = [start];
  const liberties: Point[] = [];
  seen[start] = 1;
  for (let i = 0; i < stones.length; i++) {
    for (const n of nb[stones[i]!]!) {
      const c = board[n];
      if (c === 0) {
        if (!libSeen[n]) {
          libSeen[n] = 1;
          liberties.push(n);
        }
      } else if (c === team && !seen[n]) {
        seen[n] = 1;
        stones.push(n);
      }
    }
  }
  return { team, stones, liberties };
}

/** Liberties of the group containing `start` (empty array if `start` is empty). */
export function groupLiberties(board: Board, start: Point, table?: NeighborTable): Point[] {
  return findGroup(board, start, table)?.liberties ?? [];
}

/** All groups on the board. Groups partition the stones. */
export function findAllGroups(board: Board, table?: NeighborTable): Group[] {
  const t = table ?? getNeighborTable(boardSize(board));
  const nb = t.orthogonal;
  const assigned = new Uint8Array(board.length);
  const libMark = new Int32Array(board.length).fill(-1);
  const groups: Group[] = [];
  for (let p = 0; p < board.length; p++) {
    const team = board[p];
    if (team === 0 || assigned[p]) continue;
    const stones: Point[] = [p];
    const liberties: Point[] = [];
    const id = groups.length;
    assigned[p] = 1;
    for (let i = 0; i < stones.length; i++) {
      for (const n of nb[stones[i]!]!) {
        const c = board[n];
        if (c === 0) {
          if (libMark[n] !== id) {
            libMark[n] = id;
            liberties.push(n);
          }
        } else if (c === team && !assigned[n]) {
          assigned[n] = 1;
          stones.push(n);
        }
      }
    }
    groups.push({ team: team as 1 | 2, stones, liberties });
  }
  return groups;
}
