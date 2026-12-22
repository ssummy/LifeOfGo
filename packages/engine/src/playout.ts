import { boardSize, getNeighborTable } from './board';
import { captureAdjacentEnemies, opponentOf, teamCell } from './go';
import { lifeAndCapture } from './turn';
import type { GameConfig, Point, Team } from './types';

/**
 * Lightweight position for search playouts. It carries no history and no
 * position-key set, so stepping costs far less than `applyAction`.
 * Trade-off: the repetition rule is NOT enforced, so a playout may repeat a
 * position that `applyAction` would reject. Use `applyAction` for real moves.
 */
export interface PlayoutState {
  readonly config: GameConfig;
  readonly board: Uint8Array;
  readonly toMove: Team;
  readonly turnNumber: number;
  readonly consecutivePasses: number;
  /** True once two consecutive passes have occurred. */
  readonly ended: boolean;
  /** Enemy stones removed by the placement of the last step (Go capture before Life). */
  readonly lastCaptured: number;
}

/** Starts a playout from a full game state. The board is shared, never mutated. */
export function toPlayoutState(state: {
  config: GameConfig;
  board: Uint8Array;
  toMove: Team;
  turnNumber: number;
  consecutivePasses: number;
}): PlayoutState {
  return {
    config: state.config,
    board: state.board,
    toMove: state.toMove,
    turnNumber: state.turnNumber,
    consecutivePasses: state.consecutivePasses,
    ended: false,
    lastCaptured: 0,
  };
}

/**
 * One turn (placement or pass) with the same Go and Life resolution as
 * `applyAction`, minus history and repetition checks. Returns null if the
 * placement is occupied, out of bounds, or suicide. Never mutates `ps`.
 */
export function stepPlayout(
  ps: PlayoutState,
  action: { type: 'place'; point: Point } | { type: 'pass' },
): PlayoutState | null {
  if (ps.ended) return null;
  const team = ps.toMove;
  const board = ps.board.slice();
  let captured = 0;

  if (action.type === 'place') {
    const p = action.point;
    if (!Number.isInteger(p) || p < 0 || p >= board.length || board[p] !== 0) return null;
    const table = getNeighborTable(boardSize(board));
    const mine = teamCell(team);
    board[p] = mine;
    captured = captureAdjacentEnemies(board, p, team, table).length;
    // Suicide check: the placed stone's group needs a liberty.
    const seen = new Set<number>([p]);
    const stack = [p];
    let hasLiberty = false;
    while (stack.length > 0 && !hasLiberty) {
      const q = stack.pop()!;
      for (const n of table.orthogonal[q]!) {
        const v = board[n];
        if (v === 0) {
          hasLiberty = true;
          break;
        }
        if (v === mine && !seen.has(n)) {
          seen.add(n);
          stack.push(n);
        }
      }
    }
    if (!hasLiberty) return null;
  }

  const life = lifeAndCapture(board, ps);
  const consecutivePasses = action.type === 'pass' ? ps.consecutivePasses + 1 : 0;
  return {
    config: ps.config,
    board: life.board,
    toMove: opponentOf(team),
    turnNumber: ps.turnNumber + 1,
    consecutivePasses,
    ended: consecutivePasses >= 2,
    lastCaptured: captured,
  };
}
