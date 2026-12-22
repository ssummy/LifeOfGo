import { boardSize, createBoard, getNeighborTable } from './board';
import { validateConfig } from './config';
import { captureAdjacentEnemies, captureZeroLiberty, opponentOf, teamCell } from './go';
import { lifeGeneration } from './life';
import { getRepetitionRule, positionKey } from './repetition';
import { scoreArea } from './score';
import type {
  Action,
  GameConfig,
  GameResult,
  GameState,
  Point,
  Result,
  Team,
  TurnTrace,
} from './types';

/** Creates a new game: empty board, Black to move, turn 1. Throws on an invalid config. */
export function newGame(config?: Partial<GameConfig>): GameState {
  const validated = validateConfig(config ?? {});
  if (!validated.ok) {
    throw new RangeError(
      `Invalid config: ${validated.errors.map((e) => `${e.field}: ${e.message}`).join('; ')}`,
    );
  }
  const cfg: GameConfig = { ...validated.config };
  const board = createBoard(cfg.size);
  return {
    config: cfg,
    board,
    toMove: 'black',
    turnNumber: 1,
    consecutivePasses: 0,
    status: 'playing',
    history: [],
    positionKeys: new Set([positionKey(board, 'black')]),
  };
}

/** Steps 3 and 4 shared by placements and passes. Mutates `board`. */
export function lifeAndCapture(
  board: Uint8Array,
  state: Pick<GameState, 'turnNumber' | 'config' | 'toMove'>,
): { board: Uint8Array; died: Point[]; born: Point[]; removedByGoAfterLife: Point[] } {
  const died: Point[] = [];
  const born: Point[] = [];
  let b = board;
  if (state.turnNumber >= state.config.lifeActivationTurn) {
    const next = lifeGeneration(b);
    for (let p = 0; p < b.length; p++) {
      if (b[p] !== 0 && next[p] === 0) died.push(p);
      else if (b[p] === 0 && next[p] !== 0) born.push(p);
    }
    b = next;
  }
  const table = getNeighborTable(boardSize(b));
  const team = state.toMove;
  const removedByGoAfterLife = [
    ...captureZeroLiberty(b, opponentOf(team), table),
    ...captureZeroLiberty(b, team, table),
  ];
  return { board: b, died, born, removedByGoAfterLife };
}

/**
 * Full Turn_Resolution for one action. Never mutates `state`.
 * Deterministic: no clock, no random source.
 */
export function applyAction(state: GameState, action: Action): Result {
  if (state.status !== 'playing') return { ok: false, reason: 'game-over' };

  const team = state.toMove;
  const other = opponentOf(team);

  if (action.type === 'resign') {
    const result: GameResult = { winner: other, reason: 'resign' };
    const key = positionKey(state.board, team);
    const board = state.board.slice();
    return {
      ok: true,
      state: {
        ...state,
        board,
        status: 'ended',
        result,
        history: [
          ...state.history,
          { action: { type: 'resign' }, team, turnNumber: state.turnNumber, positionKey: key },
        ],
        positionKeys: new Set(state.positionKeys),
      },
      trace: {
        afterStep2: board.slice(),
        afterStep4: board.slice(),
        removedByGo: [],
        died: [],
        born: [],
        removedByGoAfterLife: [],
      },
    };
  }

  let board: Uint8Array = state.board.slice();
  let removedByGo: Point[] = [];
  let afterStep2: Uint8Array;

  if (action.type === 'place') {
    const p = action.point;
    if (!Number.isInteger(p) || p < 0 || p >= board.length) {
      return { ok: false, reason: 'out-of-bounds' };
    }
    if (board[p] !== 0) return { ok: false, reason: 'occupied' };

    const table = getNeighborTable(boardSize(board));
    board[p] = teamCell(team);
    // Step 2
    removedByGo = captureAdjacentEnemies(board, p, team, table);
    // Suicide check: placed stone's group needs a liberty
    const mine = teamCell(team);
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
    if (!hasLiberty) return { ok: false, reason: 'suicide' };
    afterStep2 = board.slice();
  } else if (action.type === 'pass') {
    afterStep2 = board.slice();
  } else {
    return { ok: false, reason: 'out-of-bounds' };
  }

  // Steps 3 and 4
  const life = lifeAndCapture(board, state);
  board = life.board;

  const nextPlayer: Team = other;
  const key = positionKey(board, nextPlayer);

  if (action.type === 'place') {
    const rule = getRepetitionRule(state.config.repetitionRule);
    const violation = rule.isViolation(
      { board, toMove: nextPlayer, turnNumber: state.turnNumber, key },
      { positionKeys: state.positionKeys },
      state.config,
    );
    if (violation) return { ok: false, reason: 'repetition' };
  }

  const consecutivePasses = action.type === 'pass' ? state.consecutivePasses + 1 : 0;
  const positionKeys = new Set(state.positionKeys);
  positionKeys.add(key);

  const next: GameState = {
    ...state,
    board,
    toMove: nextPlayer,
    turnNumber: state.turnNumber + 1,
    consecutivePasses,
    status: 'playing',
    history: [
      ...state.history,
      { action: { ...action }, team, turnNumber: state.turnNumber, positionKey: key },
    ],
    positionKeys,
  };
  if (consecutivePasses >= 2) {
    const s = scoreArea(next);
    next.status = 'ended';
    next.result = {
      winner: s.winner,
      reason: 'passes',
      scores: { black: s.black, white: s.white },
    };
  }

  const trace: TurnTrace = {
    afterStep2,
    afterStep4: board.slice(),
    removedByGo,
    died: life.died,
    born: life.born,
    removedByGoAfterLife: life.removedByGoAfterLife,
  };
  return { ok: true, state: next, trace };
}

/** All points where a `place` action would be accepted. */
export function legalMoves(state: GameState): Point[] {
  if (state.status !== 'playing') return [];
  const moves: Point[] = [];
  for (let p = 0; p < state.board.length; p++) {
    if (state.board[p] !== 0) continue;
    if (applyAction(state, { type: 'place', point: p }).ok) moves.push(p);
  }
  return moves;
}

/**
 * Undo over a stack of earlier state snapshots (states are never mutated, so
 * snapshots are safe to keep). Returns the state `steps` snapshots back and the
 * remaining stack, or null if the stack is too short.
 */
export function undo(
  snapshots: readonly GameState[],
  steps = 1,
): { state: GameState; snapshots: GameState[] } | null {
  if (!Number.isInteger(steps) || steps < 1 || snapshots.length < steps) return null;
  const remaining = snapshots.slice(0, snapshots.length - steps);
  return { state: snapshots[snapshots.length - steps]!, snapshots: remaining };
}
