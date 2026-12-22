import { applyAction, legalMoves, newGame, parse, undo as undoSnapshots } from '@go-life/engine';
import type { Action, GameConfig, GameState, Team, TurnTrace } from '@go-life/engine';
import type { ServerMessage } from '@go-life/protocol';
import { DEFAULT_BUDGET_MS } from '../ai/search';
import type { AIRequest, AIResponse, FallbackReport } from '../ai/search';
import { DEFAULT_PLAYER } from '../ai/players';
import { fallbackNotice, playerLabel } from '../ai/playerLabels';
import type { PlayerId } from '../ai/players';
import { LocalStore } from './LocalStore';

export type GameMode = 'local' | 'single' | 'online';

/** Posts a state to the computer player and resolves with its action (11.7: off the UI thread). */
export interface AIClient {
  request(req: AIRequest): Promise<AIResponse>;
  terminate?(): void;
}

/** Subset of NetClient the controller needs. */
export interface NetSender {
  sendAction(action: Action): boolean;
}

export type ControllerEvent =
  /** The state changed. `trace` and `previous` are present when a turn was resolved locally or broadcast. */
  | { type: 'state'; state: GameState; previous?: GameState; trace?: TurnTrace }
  | { type: 'notice'; message: string }
  | { type: 'thinking'; thinking: boolean };

export type SubmitResult = { ok: true } | { ok: false; reason: string };

export interface GameControllerOptions {
  store?: LocalStore;
  net?: NetSender;
  /** Creates the AI client lazily on first use. Defaults to a Web Worker. */
  createAI?: () => AIClient;
  /** Milliseconds to wait for the AI before falling back. Default budget + 1500 ms. */
  aiTimeoutMs?: number;
  aiBudgetMs?: number;
  rng?: () => number;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (handle: unknown) => void;
  onEvent?: (event: ControllerEvent) => void;
}

export interface StartOptions {
  mode: GameMode;
  config?: Partial<GameConfig>;
  /** Human team in single-player mode. Default black. */
  humanTeam?: Team;
  /** Computer opponent in single-player mode. Default UCT MCTS. */
  opponent?: PlayerId;
}

const other = (t: Team): Team => (t === 'black' ? 'white' : 'black');
const cap = (t: Team): string => (t === 'black' ? 'Black' : 'White');

/** Creates the default Web Worker backed AI client. */
export function createWorkerAI(): AIClient {
  const worker = new Worker(new URL('../ai/ai.worker.ts', import.meta.url), { type: 'module' });
  // The worker answers requests in order, so a FIFO keeps stale replies (after undo) paired correctly.
  const pending: Array<{ resolve: (r: AIResponse) => void; reject: (e: unknown) => void }> = [];
  worker.onmessage = (e: MessageEvent<AIResponse>) => {
    pending.shift()?.resolve(e.data);
  };
  worker.onerror = (e) => {
    pending.shift()?.reject(e);
  };
  return {
    request(req) {
      return new Promise<AIResponse>((resolve, reject) => {
        pending.push({ resolve, reject });
        worker.postMessage(req);
      });
    },
    terminate() {
      pending.length = 0;
      worker.terminate();
    },
  };
}

export class GameController {
  private state: GameState;
  private mode: GameMode = 'local';
  private humanTeam: Team = 'black';
  private opponent: PlayerId = DEFAULT_PLAYER;
  private myTeam: Team | null = null;
  private snapshots: GameState[] = [];
  private aiToken = 0;
  private thinking = false;
  private ai: AIClient | null = null;
  private aiTimer: unknown = null;
  private disposed = false;
  /** Fallback notices already shown in this game, keyed by player, reason and size. */
  private fallbackSeen = new Set<string>();

  private readonly store: LocalStore;
  private readonly rng: () => number;
  private readonly setTimer: (fn: () => void, ms: number) => unknown;
  private readonly clearTimer: (h: unknown) => void;
  private readonly budgetMs: number;
  private readonly timeoutMs: number;

  constructor(private readonly opts: GameControllerOptions = {}) {
    this.store = opts.store ?? new LocalStore();
    this.rng = opts.rng ?? Math.random;
    this.setTimer = opts.setTimer ?? ((fn, ms) => setTimeout(fn, ms));
    this.clearTimer = opts.clearTimer ?? ((h) => clearTimeout(h as ReturnType<typeof setTimeout>));
    this.budgetMs = opts.aiBudgetMs ?? DEFAULT_BUDGET_MS;
    this.timeoutMs = opts.aiTimeoutMs ?? this.budgetMs + 1500;
    this.state = newGame();
  }

  // ---- queries -------------------------------------------------------------

  getState(): GameState {
    return this.state;
  }
  getMode(): GameMode {
    return this.mode;
  }
  /** The team this client plays online, or null before seating. */
  getMyTeam(): Team | null {
    return this.myTeam;
  }
  /** The computer opponent in single-player mode. */
  getOpponent(): PlayerId {
    return this.opponent;
  }
  isThinking(): boolean {
    return this.thinking;
  }
  computerTeam(): Team | null {
    return this.mode === 'single' ? other(this.humanTeam) : null;
  }
  /** Undo is never available online (12.13). */
  canUndo(): boolean {
    return this.mode !== 'online' && this.snapshots.length > 0;
  }

  // ---- lifecycle -----------------------------------------------------------

  /** Starts a fresh game. Online games start when the server sends `start`. */
  startNew(o: StartOptions): void {
    this.cancelAI();
    this.fallbackSeen.clear();
    this.mode = o.mode;
    this.humanTeam = o.humanTeam ?? 'black';
    this.opponent = o.opponent ?? DEFAULT_PLAYER;
    this.snapshots = [];
    if (o.mode === 'online') {
      this.state = newGame(o.config);
      this.emit({ type: 'state', state: this.state });
      return;
    }
    this.myTeam = null;
    this.state = newGame(o.config);
    this.emit({ type: 'state', state: this.state });
    this.afterChange();
  }

  /** Restores the saved local or single game. Returns true on success; emits a notice on failure (10.5). */
  restore(): boolean {
    const r = this.store.load();
    if (r.status === 'none') return false;
    if (r.status === 'error') {
      this.store.clear();
      this.emit({ type: 'notice', message: r.notice });
      return false;
    }
    this.cancelAI();
    this.fallbackSeen.clear();
    this.mode = r.game.mode;
    this.humanTeam = r.game.humanTeam;
    this.opponent = r.game.opponent ?? DEFAULT_PLAYER;
    this.myTeam = null;
    this.snapshots = [];
    this.state = r.game.state;
    this.emit({ type: 'state', state: this.state });
    this.afterChange();
    return true;
  }

  /**
   * Stops any in-flight or scheduled AI work without changing state, mode,
   * or the Local_Store (used when leaving a game, e.g. AI-vs-AI spectating).
   */
  suspend(): void {
    this.cancelAI();
  }

  dispose(): void {
    this.disposed = true;
    this.cancelAI();
    this.ai?.terminate?.();
    this.ai = null;
  }

  // ---- human actions -------------------------------------------------------

  place(point: number): SubmitResult {
    return this.submit({ type: 'place', point });
  }
  pass(): SubmitResult {
    return this.submit({ type: 'pass' });
  }
  resign(): SubmitResult {
    return this.submit({ type: 'resign' });
  }

  /** Submits a human action. In online mode it is sent to the server, not applied locally. */
  submit(action: Action): SubmitResult {
    if (this.state.status !== 'playing') return { ok: false, reason: 'game-over' };
    if (this.mode === 'online') {
      if (this.myTeam === null) return { ok: false, reason: 'not-seated' };
      if (action.type !== 'resign' && this.state.toMove !== this.myTeam) {
        return { ok: false, reason: 'not-your-turn' };
      }
      if (!this.opts.net?.sendAction(action)) {
        this.emit({ type: 'notice', message: 'Not connected to the server.' });
        return { ok: false, reason: 'not-connected' };
      }
      return { ok: true };
    }
    if (this.mode === 'single' && this.state.toMove !== this.humanTeam) {
      return { ok: false, reason: 'not-your-turn' };
    }
    const before = this.state;
    const r = applyAction(before, action);
    if (!r.ok) return { ok: false, reason: r.reason };
    this.snapshots.push(before);
    this.commit(before, r.state, r.trace);
    this.afterChange();
    return { ok: true };
  }

  /**
   * Local: restores the state before the last action. Single: restores the state before the
   * human's last action, which also removes the computer's reply (9.6). Disabled online (12.13).
   */
  undo(): boolean {
    if (!this.canUndo()) return false;
    const r = undoSnapshots(this.snapshots, 1);
    if (!r) return false;
    this.cancelAI();
    this.snapshots = r.snapshots;
    this.state = r.state;
    this.emit({ type: 'state', state: this.state });
    this.save();
    this.afterChange();
    return true;
  }

  // ---- online --------------------------------------------------------------

  /** Applies a server message. Broadcast states replace the local state (12.6, 12.7). */
  handleServerMessage(msg: ServerMessage): void {
    if (this.mode !== 'online') return;
    switch (msg.type) {
      case 'created':
      case 'joined':
        this.myTeam = msg.team;
        break;
      case 'start': {
        const s = this.parseWire(msg.state);
        if (!s) return;
        this.snapshots = [];
        this.state = s;
        this.emit({ type: 'state', state: s });
        break;
      }
      case 'update': {
        const s = this.parseWire(msg.state);
        if (!s) return;
        const previous = this.state;
        this.state = s;
        const trace: TurnTrace = {
          afterStep2: Uint8Array.from(msg.trace.afterStep2),
          afterStep4: Uint8Array.from(msg.trace.afterStep4),
          removedByGo: msg.trace.removedByGo,
          died: msg.trace.died,
          born: msg.trace.born,
          removedByGoAfterLife: msg.trace.removedByGoAfterLife,
        };
        this.emit({ type: 'state', state: s, previous, trace });
        break;
      }
      case 'rejected':
        this.emit({ type: 'notice', message: `Move rejected: ${msg.reason}.` });
        break;
      case 'error':
        this.emit({ type: 'notice', message: msg.message });
        break;
      case 'opponent-disconnected':
        this.emit({ type: 'notice', message: 'Opponent disconnected. Waiting for them to return.' });
        break;
      case 'opponent-reconnected':
        this.emit({ type: 'notice', message: 'Opponent reconnected.' });
        break;
      case 'ended': {
        if (this.state.status === 'ended') break;
        this.state = {
          ...this.state,
          status: 'ended',
          result: { winner: msg.winner, reason: msg.reason },
        };
        this.emit({ type: 'state', state: this.state });
        break;
      }
    }
  }

  private parseWire(wire: unknown): GameState | null {
    const r = parse(JSON.stringify(wire));
    if (!r.ok) {
      this.emit({ type: 'notice', message: `Received an invalid game state: ${r.error}` });
      return null;
    }
    return r.state;
  }

  // ---- internals -----------------------------------------------------------

  /** Sets the new state, emits it, and saves local games. */
  private commit(before: GameState, next: GameState, trace: TurnTrace): void {
    this.state = next;
    this.emit({ type: 'state', state: next, previous: before, trace });
    this.save();
  }

  /** Auto-pass loop (6.4), then schedule the computer if it is its turn. */
  private afterChange(): void {
    if (this.mode === 'online') return;
    this.autoPass();
    this.maybeRequestAI();
  }

  /** While the player to move has no legal placement, pass for them, until someone can move or the game ends. */
  private autoPass(): void {
    while (this.state.status === 'playing' && legalMoves(this.state).length === 0) {
      const before = this.state;
      const r = applyAction(before, { type: 'pass' });
      if (!r.ok) return;
      this.emit({
        type: 'notice',
        message: `${cap(before.toMove)} has no legal move and passes.`,
      });
      this.commit(before, r.state, r.trace);
    }
  }

  private save(): void {
    if (this.mode === 'online') return;
    this.store.save({ state: this.state, mode: this.mode, humanTeam: this.humanTeam,
      opponent: this.opponent,
    });
  }

  private maybeRequestAI(): void {
    if (this.disposed || this.mode !== 'single') return;
    if (this.state.status !== 'playing' || this.state.toMove === this.humanTeam) return;
    const token = ++this.aiToken;
    const snapshot = this.state;
    this.setThinking(true);

    let settled = false;
    const finish = (action: Action | null, fallback?: FallbackReport): void => {
      if (settled || token !== this.aiToken || this.disposed) return;
      settled = true;
      if (this.aiTimer !== null) this.clearTimer(this.aiTimer);
      this.aiTimer = null;
      this.setThinking(false);
      this.noteFallback(fallback);
      this.applyComputer(snapshot, action);
    };

    this.aiTimer = this.setTimer(() => finish(null), this.timeoutMs);
    try {
      this.ai ??= (this.opts.createAI ?? createWorkerAI)();
      this.ai.request({ state: snapshot, budgetMs: this.budgetMs, player: this.opponent }).then(
        (res) => finish(res.action, res.fallback),
        () => finish(null),
      );
    } catch {
      finish(null);
    }
  }

  /** Applies the AI action, falling back to a random legal move or pass when it is missing or rejected (11.2). */
  private applyComputer(expected: GameState, action: Action | null): void {
    if (this.state !== expected) return;
    let r = action && action.type !== 'resign' ? applyAction(expected, action) : null;
    if (!r || !r.ok) {
      if (action) this.emit({ type: 'notice', message: `${playerLabel(this.opponent)} returned an unusable move.`,
        });
      const moves = legalMoves(expected);
      const fallback: Action =
        moves.length > 0
          ? { type: 'place', point: moves[Math.floor(this.rng() * moves.length)]! }
          : { type: 'pass' };
      r = applyAction(expected, fallback);
      if (!r.ok) r = applyAction(expected, { type: 'pass' });
    }
    if (!r.ok) return;
    this.commit(expected, r.state, r.trace);
    this.afterChange();
  }

  /** Emits one notice per player, reason and size for each game. */
  private noteFallback(f: FallbackReport | undefined): void {
    if (!f) return;
    const key = `${f.player}|${f.reason}|${f.size}`;
    if (this.fallbackSeen.has(key)) return;
    this.fallbackSeen.add(key);
    this.emit({ type: 'notice', message: fallbackNotice(f.player, f.reason, f.size) });
  }

  private cancelAI(): void {
    this.aiToken++;
    if (this.aiTimer !== null) this.clearTimer(this.aiTimer);
    this.aiTimer = null;
    this.setThinking(false);
  }

  private setThinking(v: boolean): void {
    if (this.thinking === v) return;
    this.thinking = v;
    this.emit({ type: 'thinking', thinking: v });
  }

  private emit(event: ControllerEvent): void {
    this.opts.onEvent?.(event);
  }
}
