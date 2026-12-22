/**
 * Targeted golden case builders (design section 8.2).
 *
 * `buildCaseSpecs()` returns the inputs of every case. `recordCase()` replays the
 * actions through the TypeScript Engine and records the expected results, so the
 * recorded files always agree with the Engine. Every case configuration starts
 * from the Engine `DEFAULT_CONFIG` and overrides only the fields a case needs.
 */
import { DEFAULT_CONFIG, applyAction, legalMoves, newGame } from '@go-life/engine';
import type { Action, GameConfig, GameResult, GameState, RejectReason, Team } from '@go-life/engine';

export const CASE_SIZES = [9, 13, 19] as const;
export type CaseSize = (typeof CASE_SIZES)[number];

/** The configuration fields stored in `cases.json`. */
export interface CaseConfig {
  size: CaseSize;
  komi: number;
  lifeActivationTurn: number;
  repetitionRule: GameConfig['repetitionRule'];
}

export interface CaseSpec {
  name: string;
  config: CaseConfig;
  /** One digit per point (0 empty, 1 black, 2 white), row-major. */
  board: string;
  toMove: Team;
  turnNumber: number;
  consecutivePasses: number;
  /** Keys of earlier positions (`positionKey` format), sorted. */
  positionKeys: string[];
  actions: Action[];
}

export interface ExpectedAccepted {
  ok: true;
  board: string;
  toMove: Team;
  turnNumber: number;
  consecutivePasses: number;
  status: 'playing' | 'ended';
  result?: GameResult;
  trace: {
    removedByGo: number[];
    died: number[];
    born: number[];
    removedByGoAfterLife: number[];
  };
}

export interface ExpectedRejected {
  ok: false;
  reason: RejectReason;
}

export interface RecordedStep {
  action: Action;
  /** Legal placement points before the action. */
  legalMoves: number[];
  result: ExpectedAccepted | ExpectedRejected;
}

export interface RecordedCase extends CaseSpec {
  steps: RecordedStep[];
}

// ---------------------------------------------------------------------------
// Helpers

type Corner = 'tl' | 'tr' | 'bl' | 'br';

/** Case configuration: the Engine defaults with the board size and any overrides. */
export function caseConfig(size: CaseSize, overrides: Partial<Omit<CaseConfig, 'size'>> = {}): CaseConfig {
  return {
    size,
    komi: DEFAULT_CONFIG.komi,
    lifeActivationTurn: DEFAULT_CONFIG.lifeActivationTurn,
    repetitionRule: DEFAULT_CONFIG.repetitionRule,
    ...overrides,
  };
}

/** Board layout helper for one size and anchor corner. Local (x, y) is measured from that corner. */
class Layout {
  constructor(
    readonly size: CaseSize,
    readonly corner: Corner = 'tl',
  ) {}

  point(x: number, y: number): number {
    const s = this.size;
    const gx = this.corner === 'tr' || this.corner === 'br' ? s - 1 - x : x;
    const gy = this.corner === 'bl' || this.corner === 'br' ? s - 1 - y : y;
    return gy * s + gx;
  }

  /** Parses ASCII rows ('.' empty, 'X' black, 'O' white) anchored at the corner. */
  board(rows: readonly string[], extra: readonly [number, number, 'X' | 'O'][] = []): string {
    const cells = new Array<number>(this.size * this.size).fill(0);
    const put = (x: number, y: number, ch: string): void => {
      if (ch === '.') return;
      if (ch !== 'X' && ch !== 'O') throw new Error(`Bad board character '${ch}'`);
      if (x >= this.size || y >= this.size) throw new Error('Board rows exceed the board');
      cells[this.point(x, y)] = ch === 'X' ? 1 : 2;
    };
    rows.forEach((row, y) => {
      for (let x = 0; x < row.length; x++) put(x, y, row[x]!);
    });
    for (const [x, y, ch] of extra) put(x, y, ch);
    return cells.join('');
  }

  place(x: number, y: number): Action {
    return { type: 'place', point: this.point(x, y) };
  }
}

const PASS: Action = { type: 'pass' };
const RESIGN: Action = { type: 'resign' };

function sortedKeys(keys: Iterable<string>): string[] {
  return [...new Set(keys)].sort();
}

function spec(
  name: string,
  config: CaseConfig,
  board: string,
  actions: Action[],
  opts: {
    toMove?: Team;
    turnNumber?: number;
    consecutivePasses?: number;
    /** Extra earlier-position keys. */
    keys?: string[];
    /** When true the position's own key is not added (default false). */
    noOwnKey?: boolean;
  } = {},
): CaseSpec {
  const toMove = opts.toMove ?? 'black';
  const own = opts.noOwnKey ? [] : [`${toMove === 'black' ? 'b' : 'w'}:${board}`];
  return {
    name,
    config,
    board,
    toMove,
    turnNumber: opts.turnNumber ?? 1,
    consecutivePasses: opts.consecutivePasses ?? 0,
    positionKeys: sortedKeys([...own, ...(opts.keys ?? [])]),
    actions,
  };
}

const keyOf = (board: string, toMove: Team): string => `${toMove === 'black' ? 'b' : 'w'}:${board}`;

// ---------------------------------------------------------------------------
// Case families

function goCases(size: CaseSize): CaseSpec[] {
  const cfg = caseConfig(size);
  const L = new Layout(size);
  const out: CaseSpec[] = [];
  const n = (s: string): string => `${s}-${size}`;

  // Single-stone capture, at the top-left and (mirrored) bottom-right corner.
  for (const corner of ['tl', 'br'] as const) {
    const l = new Layout(size, corner);
    out.push(
      spec(
        n(`capture-single-${corner}`),
        cfg,
        l.board(['.X..', 'XOX.']),
        [l.place(1, 2)],
        { turnNumber: 1 },
      ),
    );
  }

  // Multi-stone capture on an edge, and a capture by the last liberty of a group.
  out.push(
    spec(n('capture-multi-edge'), cfg, L.board(['XOOX.', '.X...']), [L.place(2, 1)]),
  );
  out.push(
    spec(
      n('capture-group-last-liberty'),
      cfg,
      L.board(['.XX..', 'XOOX.', '.X...']),
      [L.place(2, 2)],
    ),
  );

  // Suicide of a single stone and of a group (both rejected).
  out.push(spec(n('suicide-single'), cfg, L.board(['.O..', 'O.O.', '.O..']), [L.place(1, 1)]));
  out.push(spec(n('suicide-group'), cfg, L.board(['.OO.', 'OX.O', '.OO.']), [L.place(2, 1)]));

  // A legal capture although the placed stone has no liberty before the capture.
  out.push(
    spec(n('capture-without-own-liberty'), cfg, L.board(['O.O.', 'XO..']), [L.place(1, 0)]),
  );

  // Superko: the recapture is rejected when the earlier position key is present, and
  // allowed when only the same board with the other player to move was seen.
  const ko = L.board(['.XO.', 'XO.O', '.XO.']);
  out.push(
    spec(n('superko-rejects-repeat'), cfg, ko, [L.place(2, 1), L.place(1, 1)], {
      keys: [keyOf(ko, 'black')],
    }),
  );
  out.push(
    spec(n('superko-allows-other-mover'), cfg, ko, [L.place(2, 1), L.place(1, 1)], {
      keys: [keyOf(ko, 'white')],
      noOwnKey: true,
    }),
  );

  // Rejections: occupied, out-of-bounds, game over.
  const occupied = L.board(['X.']);
  out.push(spec(n('reject-occupied'), cfg, occupied, [L.place(0, 0)]));
  out.push(
    spec(n('reject-out-of-bounds'), cfg, L.board([]), [
      { type: 'place', point: -1 },
      { type: 'place', point: size * size },
    ]),
  );
  out.push(spec(n('reject-after-game-ended'), cfg, L.board([]), [PASS, PASS, L.place(3, 3), PASS, RESIGN]));
  return out;
}

function lifeCases(size: CaseSize): CaseSpec[] {
  const out: CaseSpec[] = [];
  const n = (s: string): string => `${s}-${size}`;
  const act = DEFAULT_CONFIG.lifeActivationTurn;
  const L = new Layout(size);

  // Capture and Life interaction: stones that have liberties after step 2 lose them to Life
  // births and are captured only in step 4 (found by a seeded search over small positions;
  // the mover's own group is captured here). Enemy-only after-Life captures need a layout
  // that the Life survival rule makes extremely rare, so this case covers the step 4 path.
  const birthKills = L.board(['XXOO.', 'X..O.', 'O....', 'OO..X', 'X.X.X']);
  out.push(
    spec(n('life-birth-removes-own-group'), caseConfig(size), birthKills, [L.place(1, 4)], {
      turnNumber: act,
    }),
  );

  // Life births in each corner.
  for (const corner of ['tl', 'tr', 'bl', 'br'] as const) {
    const l = new Layout(size, corner);
    out.push(
      spec(
        n(`life-birth-corner-${corner}`),
        caseConfig(size),
        l.board(['.X...', 'X...O', '.X...', 'X.O..']),
        [l.place(1, 1)],
        { turnNumber: act },
      ),
    );
  }

  // Life deaths on an edge and in a corner (isolated stones).
  for (const corner of ['tl', 'tr', 'bl', 'br'] as const) {
    const l = new Layout(size, corner);
    out.push(
      spec(
        n(`life-death-edge-${corner}`),
        caseConfig(size),
        l.board(['....X', '.....', 'O.O..'], [[0, 0, 'O']]),
        [l.place(4, 3)],
        { turnNumber: act },
      ),
    );
  }

  // Births and deaths in the same generation.
  out.push(
    spec(
      n('life-birth-and-death'),
      caseConfig(size),
      L.board(['.....', '.....', 'O....', 'OO..O', '....X']),
      [L.place(3, 1)],
      { turnNumber: act },
    ),
  );

  // Activation boundary, computed from the case configuration. The board holds isolated
  // stones that die once Life runs, so the turn comparison is visible in the result.
  const isolated = L.board(['.....', '.O...', '.....', '...O.']);
  for (const [label, delta] of [
    ['before', -1],
    ['at', 0],
    ['after', 1],
  ] as const) {
    const cfg = caseConfig(size);
    const turn = cfg.lifeActivationTurn + delta;
    out.push(spec(n(`life-boundary-place-${label}`), cfg, isolated, [L.place(6, 6)], { turnNumber: turn }));
    out.push(spec(n(`life-boundary-pass-${label}`), cfg, isolated, [PASS], { turnNumber: turn }));
  }

  // A case that overrides the activation turn instead of moving the turn number.
  const early = caseConfig(size, { lifeActivationTurn: 2 });
  out.push(
    spec(n('life-boundary-config-override'), early, isolated, [L.place(6, 6), PASS], {
      turnNumber: early.lifeActivationTurn - 1,
    }),
  );
  return out;
}

function passAndEndCases(size: CaseSize): CaseSpec[] {
  const cfg = caseConfig(size);
  const L = new Layout(size);
  const n = (s: string): string => `${s}-${size}`;
  const out: CaseSpec[] = [];
  const stones = L.board(['.X.O.', '.....']);
  out.push(spec(n('pass-single'), cfg, stones, [PASS]));
  out.push(spec(n('pass-two-ends-game'), cfg, stones, [PASS, PASS]));
  out.push(spec(n('pass-after-placement'), cfg, stones, [L.place(3, 3), PASS, L.place(5, 5)]));
  out.push(spec(n('pass-counter-from-state'), cfg, stones, [PASS], { consecutivePasses: 1 }));
  out.push(spec(n('resign'), cfg, stones, [RESIGN, PASS]));
  out.push(spec(n('resign-white'), cfg, stones, [RESIGN], { toMove: 'white' }));
  return out;
}

function scoringCases(size: CaseSize): CaseSpec[] {
  const n = (s: string): string => `${s}-${size}`;
  const L = new Layout(size);
  const mid = (size - 1) / 2;
  // Black on the left, White on the right, the middle column empty and bordering both
  // teams (a neutral region). The board is full otherwise.
  const rows: string[] = [];
  for (let y = 0; y < size; y++) {
    let row = '';
    for (let x = 0; x < size; x++) row += x < mid ? 'X' : x === mid ? '.' : 'O';
    rows.push(row);
  }
  const board = L.board(rows);
  const out: CaseSpec[] = [
    spec(n('score-full-board-neutral'), caseConfig(size), board, [PASS, PASS]),
    spec(n('score-full-board-komi-zero'), caseConfig(size, { komi: 0 }), board, [PASS, PASS]),
  ];
  // Territory: a black corner region and an empty board.
  out.push(spec(n('score-territory'), caseConfig(size), L.board(['..X..', '..X..', 'XXX..']), [PASS, PASS]));
  out.push(spec(n('score-empty-board'), caseConfig(size), L.board([]), [PASS, PASS]));
  return out;
}

/** Every targeted case for sizes 9, 13 and 19, in a fixed order. */
export function buildCaseSpecs(): CaseSpec[] {
  const out: CaseSpec[] = [];
  for (const size of CASE_SIZES) {
    out.push(...goCases(size), ...lifeCases(size), ...passAndEndCases(size), ...scoringCases(size));
  }
  const names = new Set<string>();
  for (const c of out) {
    if (names.has(c.name)) throw new Error(`Duplicate case name ${c.name}`);
    names.add(c.name);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Recording

const boardString = (b: Uint8Array): string => Array.from(b).join('');

/** Builds the Engine state that a case describes. */
export function stateFromSpec(c: CaseSpec): GameState {
  const base = newGame(c.config);
  if (c.board.length !== base.board.length) throw new Error(`${c.name}: board length does not match size`);
  const board = Uint8Array.from(c.board, (ch) => Number(ch));
  return {
    ...base,
    board,
    toMove: c.toMove,
    turnNumber: c.turnNumber,
    consecutivePasses: c.consecutivePasses,
    positionKeys: new Set(c.positionKeys),
  };
}

/** Replays the case actions through the Engine and records the expected results. */
export function recordCase(c: CaseSpec): RecordedCase {
  let state = stateFromSpec(c);
  const steps: RecordedStep[] = [];
  for (const action of c.actions) {
    const legal = legalMoves(state);
    const r = applyAction(state, action);
    if (!r.ok) {
      steps.push({ action, legalMoves: legal, result: { ok: false, reason: r.reason } });
      continue;
    }
    state = r.state;
    const accepted: ExpectedAccepted = {
      ok: true,
      board: boardString(state.board),
      toMove: state.toMove,
      turnNumber: state.turnNumber,
      consecutivePasses: state.consecutivePasses,
      status: state.status,
      trace: {
        removedByGo: [...r.trace.removedByGo],
        died: [...r.trace.died],
        born: [...r.trace.born],
        removedByGoAfterLife: [...r.trace.removedByGoAfterLife],
      },
    };
    if (state.result) accepted.result = state.result;
    steps.push({ action, legalMoves: legal, result: accepted });
  }
  return { ...c, steps };
}

/** All targeted cases with their recorded expectations. */
export function buildCases(): RecordedCase[] {
  return buildCaseSpecs().map(recordCase);
}
