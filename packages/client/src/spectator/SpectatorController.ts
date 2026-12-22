import { applyAction, legalMoves, newGame, validateConfig } from '@go-life/engine';
import type { Action, GameConfig, GameState, TurnTrace } from '@go-life/engine';
import { DEFAULT_PLAYER } from '../ai/players';
import { fallbackNotice, playerLabel } from '../ai/playerLabels';
import type { FallbackReport } from '../ai/search';
import type { PlayerId } from '../ai/players';
import { createWorkerAI } from '../controller/GameController';
import type { AIClient, SubmitResult } from '../controller/GameController';
import { DEFAULT_MOVE_DELAY_MS, capReached, chooseAction, nextPlayback } from './spectatorModel';
import type { MoveDelay, Playback } from './spectatorModel';

export type SpectatorEvent =
  | { type: 'state'; state: GameState; previous?: GameState; trace?: TurnTrace }
  | { type: 'notice'; message: string }
  | { type: 'thinking'; thinking: boolean }
  | { type: 'playback'; playback: Playback };

/** The computer player for each side. */
export interface SpectatorPlayers {
  black: PlayerId;
  white: PlayerId;
}

export interface SpectatorOptions {
  /** Creates the AI client lazily. Defaults to a Web Worker. */
  createAI?: () => AIClient;
  /** Search budget per move. Default 1000 ms. */
  aiBudgetMs?: number;
  /** Milliseconds to wait for the AI before falling back. Default budget + 1500 ms. */
  aiTimeoutMs?: number;
  /** Drives fallback moves and per-move AI seeds. */
  rng?: () => number;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (handle: unknown) => void;
  onEvent?: (event: SpectatorEvent) => void;
}

/** Held for the browser session so the delay survives restarts and new games (7.5). */
let sessionMoveDelay: MoveDelay = DEFAULT_MOVE_DELAY_MS;

/** Controls an AI-vs-AI game. It has no LocalStore or NetSender dependency (10.1, 10.4). */
export class SpectatorController {
  private state: GameState = newGame();
  private config: GameConfig | null = null;
  private players: SpectatorPlayers = { black: DEFAULT_PLAYER, white: DEFAULT_PLAYER };
  private active = false;
  private playback: Playback = 'running';
  private thinking = false;
  private token = 0;
  private ai: AIClient | null = null;
  private moveTimer: unknown = null;
  private aiTimer: unknown = null;
  private disposed = false;
  private requesting = false;
  private stepping = false;
  private delayDone = false;
  private animDone = true;
  /** Fallback notices already shown in this game, keyed by player, reason and size. */
  private fallbackSeen = new Set<string>();

  protected readonly rng: () => number;
  protected readonly setTimer: (fn: () => void, ms: number) => unknown;
  protected readonly clearTimer: (h: unknown) => void;
  protected readonly budgetMs: number;
  protected readonly timeoutMs: number;
  protected readonly createAI: () => AIClient;

  constructor(private readonly opts: SpectatorOptions = {}) {
    this.rng = opts.rng ?? Math.random;
    this.setTimer = opts.setTimer ?? ((fn, ms) => setTimeout(fn, ms));
    this.clearTimer = opts.clearTimer ?? ((h) => clearTimeout(h as ReturnType<typeof setTimeout>));
    this.budgetMs = opts.aiBudgetMs ?? 1000;
    this.timeoutMs = opts.aiTimeoutMs ?? this.budgetMs + 1500;
    this.createAI = opts.createAI ?? createWorkerAI;
  }

  // ---- queries -------------------------------------------------------------

  isActive(): boolean {
    return this.active;
  }
  getState(): GameState {
    return this.state;
  }
  getPlayback(): Playback {
    return this.playback;
  }
  getMoveDelay(): MoveDelay {
    return sessionMoveDelay;
  }
  isThinking(): boolean {
    return this.thinking;
  }
  getPlayers(): SpectatorPlayers {
    return { ...this.players };
  }

  // ---- lifecycle -----------------------------------------------------------

  /**
   * Validates `config` and starts a Running game. An invalid config emits a notice naming
   * each invalid field and leaves the current game untouched (2.3).
   */
  start(config: Partial<GameConfig> = {}, players?: SpectatorPlayers): void {
    if (this.disposed) return;
    const v = validateConfig(config);
    if (!v.ok) {
      const fields = v.errors.map((e) => e.field).join(', ');
      this.emit({ type: 'notice', message: `Invalid setting: ${fields}. ${v.errors.map((e) => e.message).join('; ')}` });
      return;
    }
    // The border rule's engine check throws, so it cannot be used here.
    if (v.config.repetitionRule === 'border') {
      this.emit({
        type: 'notice',
        message: "Invalid setting: repetitionRule. The 'border' rule is not supported in spectator games.",
      });
      return;
    }
    this.players = players
      ? { black: players.black, white: players.white }
      : { black: DEFAULT_PLAYER, white: DEFAULT_PLAYER };
    this.begin(v.config);
  }

  /** Starts a new game with the same config and players, Running, at move 0 (8.3, 8.4). */
  restart(): void {
    if (this.disposed || this.config === null) return;
    this.begin(this.config);
  }

  /** Cancels any in-flight request and ends spectator mode (8.1). */
  stop(): void {
    this.cancelWork();
    this.active = false;
  }

  /** Cancels work and terminates the AI worker (8.6). */
  dispose(): void {
    this.disposed = true;
    this.cancelWork();
    this.active = false;
    this.ai?.terminate?.();
    this.ai = null;
  }

  /** Changes the delay for the next move request without touching game state or playback (7.3, 7.4). */
  setMoveDelay(ms: MoveDelay): void {
    sessionMoveDelay = ms;
  }

  /** Pauses a Running game and discards any in-flight AI response (5.2, 5.4). */
  pause(): void {
    if (!this.active || this.disposed || this.playback !== 'running') return;
    this.invalidateRequest();
    this.playback = nextPlayback(this.playback, 'pause');
    this.emit({ type: 'playback', playback: this.playback });
  }

  /** Resumes a Paused game. The next move follows once the delay and animation allow (5.3). */
  resume(): void {
    if (!this.active || this.disposed || this.playback !== 'paused') return;
    this.playback = nextPlayback(this.playback, 'resume');
    this.emit({ type: 'playback', playback: this.playback });
    this.tryNext();
  }

  /** Applies exactly one move while Paused. Calls during an in-flight Step are ignored (6.3, 6.4, 6.5). */
  step(): void {
    if (
      !this.active ||
      this.disposed ||
      this.playback !== 'paused' ||
      this.state.status !== 'playing' ||
      this.stepping ||
      this.requesting
    ) {
      return;
    }
    this.stepping = true;
    this.nextMove();
    if (!this.requesting) this.stepping = false;
  }

  /** Users cannot play in a spectator game (3.7). */
  place(): SubmitResult {
    return { ok: false, reason: 'spectator' };
  }
  pass(): SubmitResult {
    return { ok: false, reason: 'spectator' };
  }
  resign(): SubmitResult {
    return { ok: false, reason: 'spectator' };
  }

  /** Called when the Renderer finishes animating the last state (4.6). */
  animationDone(): void {
    this.animDone = true;
    this.tryNext();
  }

  // ---- internals -----------------------------------------------------------

  private begin(config: GameConfig): void {
    this.cancelWork();
    this.fallbackSeen.clear();
    this.config = config;
    this.state = newGame(config);
    this.active = true;
    this.playback = 'running';
    this.animDone = true;
    this.armDelay();
    this.emit({ type: 'state', state: this.state });
    this.emit({ type: 'playback', playback: this.playback });
  }

  /** Starts the Move_Delay wait, measured from now (the time the previous move was applied). */
  private armDelay(): void {
    this.delayDone = false;
    if (this.moveTimer !== null) this.clearTimer(this.moveTimer);
    this.moveTimer = this.setTimer(() => {
      this.moveTimer = null;
      this.delayDone = true;
      this.tryNext();
    }, sessionMoveDelay);
  }

  /** Requests the next move once Running, idle, the delay has elapsed, and the animation has ended. */
  protected tryNext(): void {
    if (
      !this.active ||
      this.disposed ||
      this.playback !== 'running' ||
      this.state.status !== 'playing' ||
      this.requesting ||
      !this.delayDone ||
      !this.animDone
    ) {
      return;
    }
    this.nextMove();
  }

  /** Produces one move: cap passes, auto-pass, or an AI request. */
  protected nextMove(): void {
    const state = this.state;
    if (capReached(state)) {
      this.emit({ type: 'notice', message: 'Move limit reached. The game is scored now.' });
      while (this.state.status === 'playing') {
        if (!this.applyMove({ type: 'pass' })) return;
      }
      return;
    }
    if (legalMoves(state).length === 0) {
      const team = state.toMove === 'black' ? 'Black' : 'White';
      this.emit({ type: 'notice', message: `${team} has no legal move and passes.` });
      this.applyMove({ type: 'pass' });
      return;
    }
    this.requestAI(state);
  }

  private requestAI(snapshot: GameState): void {
    const token = ++this.token;
    const player = this.players[snapshot.toMove];
    this.requesting = true;
    this.setThinking(true);

    let settled = false;
    const finish = (action: Action | null, fallback?: FallbackReport): void => {
      if (settled || token !== this.token || this.disposed) return;
      settled = true;
      if (this.aiTimer !== null) this.clearTimer(this.aiTimer);
      this.aiTimer = null;
      this.requesting = false;
      this.setThinking(false);
      this.stepping = false;
      if (fallback) {
        const key = `${fallback.player}|${fallback.reason}|${fallback.size}`;
        if (!this.fallbackSeen.has(key)) {
          this.fallbackSeen.add(key);
          this.emit({ type: 'notice', message: fallbackNotice(fallback.player, fallback.reason, fallback.size) });
        }
      }
      const chosen = chooseAction(snapshot, action, this.rng);
      if (chosen.usedFallback) {
        this.emit({ type: 'notice', message: `${playerLabel(player)} returned an unusable move.` });
      }
      this.applyMove(chosen.action);
    };

    this.aiTimer = this.setTimer(() => finish(null), this.timeoutMs);
    try {
      this.ai ??= this.createAI();
      const seed = Math.floor(this.rng() * 2 ** 32);
      this.ai.request({ state: snapshot, budgetMs: this.budgetMs, seed, player }).then(
        (res) => finish(res.action, res.fallback),
        () => finish(null),
      );
    } catch {
      finish(null);
    }
  }

  /**
   * Applies `action` through the engine and emits the result. Returns false when the engine
   * rejects it or throws, after which scheduling stops and Playback is Finished.
   */
  protected applyMove(action: Action): boolean {
    const before = this.state;
    let result: ReturnType<typeof applyAction>;
    try {
      result = applyAction(before, action);
    } catch {
      this.failEngine();
      return false;
    }
    if (!result.ok) {
      this.failEngine();
      return false;
    }
    this.state = result.state;
    if (result.state.status === 'ended') {
      this.cancelWork();
      this.playback = nextPlayback(this.playback, 'game-ended');
      this.emit({ type: 'state', state: result.state, previous: before, trace: result.trace });
      this.emit({ type: 'playback', playback: this.playback });
      return true;
    }
    // Flags are set before emitting so a synchronous animationDone() is counted.
    this.animDone = false;
    this.armDelay();
    this.emit({ type: 'state', state: result.state, previous: before, trace: result.trace });
    return true;
  }

  private failEngine(): void {
    this.cancelWork();
    this.playback = 'finished';
    this.emit({ type: 'notice', message: 'The game stopped because of an unexpected error.' });
    this.emit({ type: 'playback', playback: this.playback });
  }

  /** Discards an in-flight AI request but keeps the Move_Delay timer. */
  private invalidateRequest(): void {
    this.token++;
    if (this.aiTimer !== null) this.clearTimer(this.aiTimer);
    this.aiTimer = null;
    this.requesting = false;
    this.stepping = false;
    this.setThinking(false);
  }

  /** Invalidates in-flight requests and clears timers. */
  protected cancelWork(): void {
    this.token++;
    this.stepping = false;
    if (this.moveTimer !== null) this.clearTimer(this.moveTimer);
    if (this.aiTimer !== null) this.clearTimer(this.aiTimer);
    this.moveTimer = null;
    this.aiTimer = null;
    this.requesting = false;
    this.setThinking(false);
  }

  protected setThinking(v: boolean): void {
    if (this.thinking === v) return;
    this.thinking = v;
    this.emit({ type: 'thinking', thinking: v });
  }

  protected emit(event: SpectatorEvent): void {
    this.opts.onEvent?.(event);
  }
}
