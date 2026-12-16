import { randomBytes, randomInt, timingSafeEqual } from 'node:crypto';
import {
  applyAction,
  legalMoves,
  newGame,
  serialize,
  validateConfig,
  type Action,
  type GameConfig,
  type GameState,
  type RejectReason,
  type Team,
  type TurnTrace,
} from '@go-life/engine';
import { validateClientMessage, type ClientMessage, type ServerMessage } from '@go-life/protocol';
import { WebSocketServer, type WebSocket } from 'ws';

/** Reasons the room itself can reject an action, in addition to engine reasons. */
export type RoomRejectReason = RejectReason | 'not-started' | 'unknown-token' | 'not-your-turn';

/** One resolved turn, either submitted by a player or an automatic pass. */
export interface RoomStep {
  action: Action;
  team: Team;
  /** True when the server passed on behalf of a player with no legal placement (6.4). */
  auto: boolean;
  state: GameState;
  trace: TurnTrace;
}

export type SubmitResult =
  | {
      ok: true;
      /** The submitted action first, then any automatic passes, in order. */
      steps: RoomStep[];
      state: GameState;
    }
  | { ok: false; reason: RoomRejectReason };

export interface Seat {
  team: Team;
  token: string;
  connected: boolean;
}

export type JoinResult = { ok: true; team: Team; token: string; started: boolean } | { ok: false; reason: 'full' };

/** 128-bit random token, hex encoded. */
export function generateToken(): string {
  return randomBytes(16).toString('hex');
}

function tokensEqual(a: string, b: string): boolean {
  const ba = Buffer.from(a);
  const bb = Buffer.from(b);
  return ba.length === bb.length && timingSafeEqual(ba, bb);
}

/**
 * One online game: authoritative state, two seats, and the creator's config.
 * Has no socket or timer dependency, so it can be tested directly.
 */
export class Room {
  readonly code: string;
  /** Creator's config, applied to both players (13.6). Fixed for the room's life. */
  readonly config: GameConfig;
  private _state: GameState | null = null;
  private readonly seats: Record<Team, Seat | null> = { black: null, white: null };

  /** Throws RangeError if `config` is invalid. */
  constructor(code: string, config: Partial<GameConfig> = {}) {
    const validated = validateConfig(config);
    if (!validated.ok) {
      throw new RangeError(
        `Invalid config: ${validated.errors.map((e) => `${e.field}: ${e.message}`).join('; ')}`,
      );
    }
    this.code = code;
    this.config = { ...validated.config };
  }

  /** Authoritative state, or null before the second player has joined. */
  get state(): GameState | null {
    return this._state;
  }

  get playerCount(): number {
    return (this.seats.black ? 1 : 0) + (this.seats.white ? 1 : 0);
  }

  get isFull(): boolean {
    return this.playerCount === 2;
  }

  getSeat(team: Team): Readonly<Seat> | null {
    return this.seats[team];
  }

  /** Seats the next player: the first gets Black, the second White. Starts the game when full. */
  join(): JoinResult {
    const team: Team | null = !this.seats.black ? 'black' : !this.seats.white ? 'white' : null;
    if (team === null) return { ok: false, reason: 'full' };
    const token = generateToken();
    this.seats[team] = { team, token, connected: true };
    let started = false;
    if (this.isFull && this._state === null) {
      this._state = newGame(this.config);
      started = true;
    }
    return { ok: true, team, token, started };
  }

  /** Returns the team owning `token`, or null. */
  teamForToken(token: string): Team | null {
    for (const team of ['black', 'white'] as const) {
      const seat = this.seats[team];
      if (seat && tokensEqual(seat.token, token)) return team;
    }
    return null;
  }

  setConnected(team: Team, connected: boolean): void {
    const seat = this.seats[team];
    if (seat) seat.connected = connected;
  }

  /**
   * Validates and applies an action from the seat identified by `token`.
   * On rejection the room state is unchanged.
   */
  submit(token: string, action: Action): SubmitResult {
    const team = this.teamForToken(token);
    if (team === null) return { ok: false, reason: 'unknown-token' };
    const current = this._state;
    if (current === null) return { ok: false, reason: 'not-started' };
    if (current.status !== 'playing') return { ok: false, reason: 'game-over' };
    if (current.toMove !== team) return { ok: false, reason: 'not-your-turn' };

    const result = applyAction(current, action);
    if (!result.ok) return { ok: false, reason: result.reason };

    let state = result.state;
    const steps: RoomStep[] = [
      { action, team, auto: false, state, trace: result.trace },
    ];

    // Auto-pass (6.4). Each pass changes the board via Life, so the other player may
    // also be stuck; two consecutive passes end the game, which bounds the loop.
    while (state.status === 'playing' && legalMoves(state).length === 0) {
      const passer = state.toMove;
      const pass: Action = { type: 'pass' };
      const next = applyAction(state, pass);
      if (!next.ok) break; // cannot happen: pass is always accepted while playing
      state = next.state;
      steps.push({ action: pass, team: passer, auto: true, state, trace: next.trace });
    }

    this._state = state;
    return { ok: true, steps, state };
  }

  /**
   * Ends a game in progress with `winner` and reason 'disconnect' (12.12).
   * Returns false if there is no game in progress.
   */
  forfeit(winner: Team): boolean {
    const current = this._state;
    if (current === null || current.status !== 'playing') return false;
    this._state = { ...current, status: 'ended', result: { winner, reason: 'disconnect' } };
    return true;
  }

  /** Wire form of the current state (serializer JSON object), or null before start. */
  wireState(): unknown {
    return this._state ? JSON.parse(serialize(this._state)) : null;
  }
}

// ---------------------------------------------------------------------------
// RoomManager and WebSocket endpoint
// ---------------------------------------------------------------------------

/** Reconnection window after a client disconnects during a game (12.10). */
export const RECONNECT_WINDOW_MS = 120_000;
/** Time a room lives after the game ends or the last client leaves (12.14). */
export const ROOM_TTL_MS = 3_600_000;
/** 6-character codes; omits easily confused characters (0/O, 1/I/L). */
export const ROOM_CODE_ALPHABET = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789';
export const ROOM_CODE_LENGTH = 6;

/** Injectable timer source. The default reads the global functions at call time, so fake timers work. */
export interface Clock {
  setTimeout(fn: () => void, ms: number): unknown;
  clearTimeout(handle: unknown): void;
}

export const systemClock: Clock = {
  setTimeout: (fn, ms) => globalThis.setTimeout(fn, ms),
  clearTimeout: (handle) => globalThis.clearTimeout(handle as ReturnType<typeof setTimeout>),
};

/** Minimal transport used by RoomManager; a ws WebSocket is adapted to it. */
export interface Connection {
  send(message: ServerMessage): void;
  close(): void;
}

export interface RoomManagerOptions {
  clock?: Clock;
  reconnectWindowMs?: number;
  roomTtlMs?: number;
  /** Returns an integer in [0, max). Defaults to crypto-quality randomness. */
  randomInt?: (max: number) => number;
}

interface RoomEntry {
  room: Room;
  conns: Record<Team, Connection | null>;
  forfeitTimers: Record<Team, unknown>;
  expiry: unknown;
  /** Once the game has ended the 1 hour timer is final and reconnects do not cancel it. */
  ended: boolean;
}

interface Binding {
  code: string;
  team: Team;
  token: string;
}

const TEAMS: readonly Team[] = ['black', 'white'];
const other = (team: Team): Team => (team === 'black' ? 'white' : 'black');

export class RoomManager {
  private readonly rooms = new Map<string, RoomEntry>();
  private readonly bindings = new Map<Connection, Binding>();
  private readonly clock: Clock;
  private readonly reconnectWindowMs: number;
  private readonly roomTtlMs: number;
  private readonly randomInt: (max: number) => number;

  constructor(options: RoomManagerOptions = {}) {
    this.clock = options.clock ?? systemClock;
    this.reconnectWindowMs = options.reconnectWindowMs ?? RECONNECT_WINDOW_MS;
    this.roomTtlMs = options.roomTtlMs ?? ROOM_TTL_MS;
    this.randomInt = options.randomInt ?? ((max) => randomInt(max));
  }

  get roomCount(): number {
    return this.rooms.size;
  }

  hasRoom(code: string): boolean {
    return this.rooms.has(code);
  }

  /** Generates a code not used by any existing room. */
  generateCode(): string {
    for (;;) {
      let code = '';
      for (let i = 0; i < ROOM_CODE_LENGTH; i++) {
        code += ROOM_CODE_ALPHABET[this.randomInt(ROOM_CODE_ALPHABET.length)];
      }
      if (!this.rooms.has(code)) return code;
    }
  }

  /** Handles one raw inbound payload. Invalid payloads are discarded silently (12.15). */
  handleMessage(conn: Connection, raw: unknown): void {
    const parsed = validateClientMessage(raw);
    if (!parsed.ok) return;
    this.dispatch(conn, parsed.message);
  }

  /** Must be called when a connection closes. */
  handleClose(conn: Connection): void {
    const binding = this.bindings.get(conn);
    if (!binding) return;
    this.bindings.delete(conn);
    const entry = this.rooms.get(binding.code);
    if (!entry || entry.conns[binding.team] !== conn) return;
    entry.conns[binding.team] = null;
    entry.room.setConnected(binding.team, false);

    const state = entry.room.state;
    if (state !== null && state.status === 'playing') {
      this.send(entry.conns[other(binding.team)], { type: 'opponent-disconnected' });
      this.clearForfeit(entry, binding.team);
      entry.forfeitTimers[binding.team] = this.clock.setTimeout(
        () => this.onForfeitWindowExpired(binding.code, binding.team),
        this.reconnectWindowMs,
      );
    }
    this.scheduleExpiryIfEmpty(entry);
  }

  /** Closes every room and clears all timers. */
  shutdown(): void {
    for (const code of [...this.rooms.keys()]) this.deleteRoom(code);
  }

  // -- dispatch -------------------------------------------------------------

  private dispatch(conn: Connection, msg: ClientMessage): void {
    switch (msg.type) {
      case 'create':
        return this.onCreate(conn, msg.config);
      case 'join':
        return this.onJoin(conn, msg.code);
      case 'reconnect':
        return this.onReconnect(conn, msg.code, msg.token);
      case 'action':
        return this.onAction(conn, msg.action);
    }
  }

  private onCreate(conn: Connection, config: Partial<GameConfig> | undefined): void {
    if (this.bindings.has(conn)) {
      return this.error(conn, 'already-in-room', 'You are already in a room on this connection.');
    }
    const code = this.generateCode();
    let room: Room;
    try {
      room = new Room(code, config ?? {});
    } catch (e) {
      return this.error(conn, 'invalid-config', e instanceof Error ? e.message : 'Invalid game configuration.');
    }
    const entry: RoomEntry = {
      room,
      conns: { black: null, white: null },
      forfeitTimers: { black: null, white: null },
      expiry: null,
      ended: false,
    };
    this.rooms.set(code, entry);
    const seat = room.join();
    if (!seat.ok) return; // cannot happen for a fresh room
    this.attach(entry, conn, seat.team, seat.token);
    conn.send({ type: 'created', code, token: seat.token, team: seat.team });
  }

  private onJoin(conn: Connection, rawCode: string): void {
    if (this.bindings.has(conn)) {
      return this.error(conn, 'already-in-room', 'You are already in a room on this connection.');
    }
    const code = rawCode.toUpperCase();
    const entry = this.rooms.get(code);
    if (!entry) return this.error(conn, 'room-not-found', `No room with code ${code} exists.`);
    const seat = entry.room.join();
    if (!seat.ok) {
      return this.error(conn, 'room-full', `Room ${code} already has two players.`);
    }
    this.attach(entry, conn, seat.team, seat.token);
    conn.send({ type: 'joined', code, token: seat.token, team: seat.team });
    if (seat.started) {
      const state = entry.room.wireState() as Extract<ServerMessage, { type: 'start' }>['state'];
      const start: ServerMessage = { type: 'start', config: entry.room.config, state };
      for (const team of TEAMS) this.send(entry.conns[team], start);
    }
  }

  private onReconnect(conn: Connection, rawCode: string, token: string): void {
    if (this.bindings.has(conn)) {
      return this.error(conn, 'already-in-room', 'You are already in a room on this connection.');
    }
    const code = rawCode.toUpperCase();
    const entry = this.rooms.get(code);
    if (!entry) return this.error(conn, 'room-not-found', `No room with code ${code} exists.`);
    const team = entry.room.teamForToken(token);
    if (team === null) return this.error(conn, 'invalid-token', 'The player token is not valid for this room.');

    // A stale connection holding the seat is replaced.
    const previous = entry.conns[team];
    if (previous) {
      this.bindings.delete(previous);
      entry.conns[team] = null;
      previous.close();
    }
    this.clearForfeit(entry, team);
    this.attach(entry, conn, team, token);

    conn.send({ type: 'joined', code, token, team });
    const state = entry.room.state;
    if (state !== null) {
      const wire = entry.room.wireState() as Extract<ServerMessage, { type: 'start' }>['state'];
      conn.send({ type: 'start', config: entry.room.config, state: wire });
      if (state.status === 'ended' && state.result) {
        conn.send({ type: 'ended', winner: state.result.winner, reason: state.result.reason });
      } else {
        this.send(entry.conns[other(team)], { type: 'opponent-reconnected' });
      }
    }
  }

  private onAction(conn: Connection, action: Action): void {
    const binding = this.bindings.get(conn);
    if (!binding) return this.error(conn, 'not-in-room', 'Join or create a room first.');
    const entry = this.rooms.get(binding.code);
    if (!entry) return;
    const result = entry.room.submit(binding.token, action);
    if (!result.ok) {
      conn.send({ type: 'rejected', reason: result.reason });
      return;
    }
    for (const step of result.steps) {
      const update: ServerMessage = {
        type: 'update',
        action: step.action,
        state: JSON.parse(serialize(step.state)),
        trace: {
          afterStep2: Array.from(step.trace.afterStep2),
          afterStep4: Array.from(step.trace.afterStep4),
          removedByGo: [...step.trace.removedByGo],
          died: [...step.trace.died],
          born: [...step.trace.born],
          removedByGoAfterLife: [...step.trace.removedByGoAfterLife],
        },
      };
      for (const team of TEAMS) this.send(entry.conns[team], update);
    }
    const final = result.state;
    if (final.status === 'ended' && final.result) {
      this.onGameEnded(entry, final.result.winner, final.result.reason);
    }
  }

  // -- helpers --------------------------------------------------------------

  private attach(entry: RoomEntry, conn: Connection, team: Team, token: string): void {
    entry.conns[team] = conn;
    entry.room.setConnected(team, true);
    this.bindings.set(conn, { code: entry.room.code, team, token });
    if (!entry.ended && entry.expiry !== null) {
      this.clock.clearTimeout(entry.expiry);
      entry.expiry = null;
    }
  }

  private onForfeitWindowExpired(code: string, team: Team): void {
    const entry = this.rooms.get(code);
    if (!entry) return;
    entry.forfeitTimers[team] = null;
    if (entry.room.getSeat(team)?.connected) return;
    const winner = other(team);
    // Only a connected opponent can win; if both are gone the room just expires.
    if (!entry.room.getSeat(winner)?.connected) return;
    if (entry.room.forfeit(winner)) this.onGameEnded(entry, winner, 'disconnect');
  }

  private onGameEnded(entry: RoomEntry, winner: Team | 'draw', reason: 'passes' | 'resign' | 'disconnect'): void {
    for (const team of TEAMS) {
      this.clearForfeit(entry, team);
      this.send(entry.conns[team], { type: 'ended', winner, reason });
    }
    entry.ended = true;
    if (entry.expiry !== null) this.clock.clearTimeout(entry.expiry);
    entry.expiry = this.clock.setTimeout(() => this.deleteRoom(entry.room.code), this.roomTtlMs);
  }

  private scheduleExpiryIfEmpty(entry: RoomEntry): void {
    if (entry.ended || entry.expiry !== null) return;
    if (entry.conns.black !== null || entry.conns.white !== null) return;
    entry.expiry = this.clock.setTimeout(() => this.deleteRoom(entry.room.code), this.roomTtlMs);
  }

  private clearForfeit(entry: RoomEntry, team: Team): void {
    if (entry.forfeitTimers[team] !== null) {
      this.clock.clearTimeout(entry.forfeitTimers[team]);
      entry.forfeitTimers[team] = null;
    }
  }

  private deleteRoom(code: string): void {
    const entry = this.rooms.get(code);
    if (!entry) return;
    this.rooms.delete(code);
    if (entry.expiry !== null) this.clock.clearTimeout(entry.expiry);
    for (const team of TEAMS) {
      this.clearForfeit(entry, team);
      const conn = entry.conns[team];
      if (conn) {
        this.bindings.delete(conn);
        entry.conns[team] = null;
        conn.close();
      }
    }
  }

  private send(conn: Connection | null, message: ServerMessage): void {
    if (!conn) return;
    try {
      conn.send(message);
    } catch {
      // A failing socket is cleaned up by its close handler.
    }
  }

  private error(conn: Connection, code: string, message: string): void {
    this.send(conn, { type: 'error', code, message });
  }
}

export interface GameServerOptions extends RoomManagerOptions {
  port: number;
  host?: string;
  /** Existing manager to use instead of creating one. */
  manager?: RoomManager;
}

export interface GameServer {
  manager: RoomManager;
  wss: WebSocketServer;
  /** Actual listening port (useful when `port` is 0). */
  port: number;
  close(): Promise<void>;
}

/** Starts the WebSocket endpoint. Resolves once the server is listening. */
export function startGameServer(options: GameServerOptions): Promise<GameServer> {
  const manager = options.manager ?? new RoomManager(options);
  // Frames above the 4 KB message cap are discarded by validation; this limit only bounds memory.
  const wss = new WebSocketServer({ port: options.port, host: options.host, maxPayload: 65_536 });

  wss.on('connection', (socket: WebSocket) => {
    const conn: Connection = {
      send(message) {
        if (socket.readyState === socket.OPEN) socket.send(JSON.stringify(message));
      },
      close() {
        socket.close();
      },
    };
    socket.on('message', (data, isBinary) => {
      if (isBinary) return;
      manager.handleMessage(conn, data.toString());
    });
    socket.on('close', () => manager.handleClose(conn));
    socket.on('error', () => socket.terminate());
  });

  return new Promise((resolve, reject) => {
    wss.once('error', reject);
    wss.once('listening', () => {
      wss.off('error', reject);
      const address = wss.address();
      resolve({
        manager,
        wss,
        port: typeof address === 'object' && address ? address.port : options.port,
        close: () =>
          new Promise<void>((done) => {
            manager.shutdown();
            for (const client of wss.clients) client.terminate();
            wss.close(() => done());
          }),
      });
    });
  });
}
