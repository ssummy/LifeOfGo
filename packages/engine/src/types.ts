export type Team = 'black' | 'white';
/** 0 = empty, 1 = black, 2 = white */
export type Cell = 0 | 1 | 2;
/** index = y * size + x */
export type Point = number;

export interface GameConfig {
  size: 9 | 13 | 19;
  komi: number;
  /** integer 1..50 */
  lifeActivationTurn: number;
  /** integer 0..100 */
  borderRuleGraceTurns: number;
  repetitionRule: 'positional-superko' | 'border';
}

export type Action =
  | { type: 'place'; point: Point }
  | { type: 'pass' }
  | { type: 'resign' };

export type RejectReason =
  | 'game-over'
  | 'out-of-bounds'
  | 'occupied'
  | 'suicide'
  | 'repetition';

export interface TurnTrace {
  /** Board after placement and first Go capture (step 2). */
  afterStep2: Uint8Array;
  /** Board after Life and second Go capture (step 4). */
  afterStep4: Uint8Array;
  /** Step 2 removals. */
  removedByGo: Point[];
  /** Step 3 deaths. */
  died: Point[];
  /** Step 3 births. */
  born: Point[];
  /** Step 4 removals. */
  removedByGoAfterLife: Point[];
}

export type Result =
  | { ok: true; state: GameState; trace: TurnTrace }
  | { ok: false; reason: RejectReason };

export interface ScoreBreakdown {
  stones: number;
  area: number;
  komi: number;
  total: number;
}

export interface GameResult {
  winner: Team | 'draw';
  reason: 'passes' | 'resign' | 'disconnect';
  scores?: { black: ScoreBreakdown; white: ScoreBreakdown };
}

export interface HistoryEntry {
  action: Action;
  team: Team;
  turnNumber: number;
  positionKey: string;
}

export interface GameState {
  config: GameConfig;
  /** length size*size */
  board: Uint8Array;
  toMove: Team;
  /** starts at 1 */
  turnNumber: number;
  /** 0..2 */
  consecutivePasses: number;
  status: 'playing' | 'ended';
  result?: GameResult;
  /** one entry per resolved turn */
  history: HistoryEntry[];
  /** keys after each resolution, includes the initial empty position */
  positionKeys: Set<string>;
}
