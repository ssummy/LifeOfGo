import {
  validateServerMessage,
  type ClientMessage,
  type ServerMessage,
  type WireConfig,
} from '@go-life/protocol';

export const SESSION_KEY = 'go-life.session';
/** Server holds a seat for 120 s (12.11); stop retrying after that. */
export const RECONNECT_WINDOW_MS = 120_000;
export const BACKOFF_BASE_MS = 500;
export const BACKOFF_MAX_MS = 8_000;

export type NetStatus = 'idle' | 'connecting' | 'open' | 'reconnecting' | 'closed';

export interface StoredSession {
  code: string;
  token: string;
  team: 'black' | 'white';
}

export interface SocketLike {
  readyState: number;
  onopen: ((ev: unknown) => void) | null;
  onmessage: ((ev: { data: unknown }) => void) | null;
  onclose: ((ev: unknown) => void) | null;
  onerror: ((ev: unknown) => void) | null;
  send(data: string): void;
  close(): void;
}

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface NetClientOptions {
  url: string;
  onMessage: (msg: ServerMessage) => void;
  onStatus?: (status: NetStatus) => void;
  /** Called when reconnecting gives up or the stored seat is refused. */
  onGiveUp?: (reason: string) => void;
  storage?: StorageLike;
  createSocket?: (url: string) => SocketLike;
  now?: () => number;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (handle: unknown) => void;
}

const WS_OPEN = 1;

/** Delay before reconnect attempt `attempt` (0-based): exponential, capped. */
export function backoffDelay(attempt: number): number {
  return Math.min(BACKOFF_MAX_MS, BACKOFF_BASE_MS * 2 ** Math.max(0, attempt));
}

function defaultStorage(): StorageLike | undefined {
  try {
    return (globalThis as { sessionStorage?: StorageLike }).sessionStorage;
  } catch {
    return undefined;
  }
}

/** WebSocket client for the Game_Server. The token lives in sessionStorage only, never in the URL (12.22). */
export class NetClient {
  private socket: SocketLike | null = null;
  private status: NetStatus = 'idle';
  private pending: ClientMessage | null = null;
  private attempt = 0;
  private timer: unknown = null;
  private dropAt: number | null = null;
  private seated = false;
  private resuming = false;
  private closedByUser = false;
  private readonly storage: StorageLike | undefined;
  private readonly createSocket: (url: string) => SocketLike;
  private readonly now: () => number;
  private readonly setTimer: (fn: () => void, ms: number) => unknown;
  private readonly clearTimer: (h: unknown) => void;

  constructor(private readonly opts: NetClientOptions) {
    this.storage = opts.storage ?? defaultStorage();
    this.createSocket = opts.createSocket ?? ((u) => new WebSocket(u) as unknown as SocketLike);
    this.now = opts.now ?? Date.now;
    this.setTimer = opts.setTimer ?? ((fn, ms) => setTimeout(fn, ms));
    this.clearTimer = opts.clearTimer ?? ((h) => clearTimeout(h as ReturnType<typeof setTimeout>));
  }

  getStatus(): NetStatus {
    return this.status;
  }

  getSession(): StoredSession | null {
    try {
      const raw = this.storage?.getItem(SESSION_KEY);
      if (!raw) return null;
      const v = JSON.parse(raw) as Partial<StoredSession>;
      if (
        typeof v.code === 'string' &&
        typeof v.token === 'string' &&
        (v.team === 'black' || v.team === 'white')
      ) {
        return { code: v.code, token: v.token, team: v.team };
      }
    } catch {
      /* fall through */
    }
    return null;
  }

  clearSession(): void {
    try {
      this.storage?.removeItem(SESSION_KEY);
    } catch {
      /* ignore */
    }
  }

  create(config?: Partial<WireConfig>): void {
    this.start({ type: 'create', ...(config ? { config } : {}) });
  }

  join(code: string): void {
    this.start({ type: 'join', code: code.trim().toUpperCase() });
  }

  /** Resume the seat stored in sessionStorage, if any. Returns false when there is none. */
  resumeStoredSession(): boolean {
    const s = this.getSession();
    if (!s) return false;
    this.start({ type: 'reconnect', code: s.code, token: s.token });
    this.seated = true;
    return true;
  }

  sendAction(action: Extract<ClientMessage, { type: 'action' }>['action']): boolean {
    return this.send({ type: 'action', action });
  }

  send(msg: ClientMessage): boolean {
    if (this.socket && this.socket.readyState === WS_OPEN) {
      this.socket.send(JSON.stringify(msg));
      return true;
    }
    return false;
  }

  close(): void {
    this.closedByUser = true;
    if (this.timer !== null) this.clearTimer(this.timer);
    this.timer = null;
    const s = this.socket;
    this.socket = null;
    if (s) {
      s.onopen = s.onmessage = s.onclose = s.onerror = null;
      s.close();
    }
    this.setStatus('closed');
  }

  private start(first: ClientMessage): void {
    this.closedByUser = false;
    this.seated = false;
    this.pending = first;
    this.attempt = 0;
    this.dropAt = null;
    this.connect('connecting');
  }

  private connect(status: NetStatus): void {
    this.setStatus(status);
    let sock: SocketLike;
    try {
      sock = this.createSocket(this.opts.url);
    } catch {
      this.handleDrop();
      return;
    }
    this.socket = sock;
    sock.onopen = () => {
      if (this.socket !== sock) return;
      this.attempt = 0;
      this.dropAt = null;
      this.setStatus('open');
      const first = this.pending;
      this.pending = null;
      if (first) {
        this.resuming = first.type === 'reconnect';
        this.send(first);
      } else if (this.seated) {
        const s = this.getSession();
        if (s) {
          this.resuming = true;
          this.send({ type: 'reconnect', code: s.code, token: s.token });
        }
      }
    };
    sock.onmessage = (ev) => {
      if (this.socket !== sock) return;
      const res = validateServerMessage(ev.data);
      if (!res.ok) return;
      this.handle(res.message);
    };
    sock.onclose = () => {
      if (this.socket !== sock) return;
      this.socket = null;
      this.handleDrop();
    };
    sock.onerror = () => {
      /* onclose follows */
    };
  }

  private handle(msg: ServerMessage): void {
    if (msg.type === 'created' || msg.type === 'joined') {
      this.seated = true;
      try {
        const s: StoredSession = { code: msg.code, token: msg.token, team: msg.team };
        this.storage?.setItem(SESSION_KEY, JSON.stringify(s));
      } catch {
        /* storage unavailable: reconnect just won't resume */
      }
      this.resuming = false;
    } else if (msg.type === 'error' && this.resuming) {
      // Resume refused: the seat is gone.
      this.resuming = false;
      this.seated = false;
      this.clearSession();
      this.opts.onGiveUp?.(msg.message);
    }
    this.opts.onMessage(msg);
  }

  private handleDrop(): void {
    if (this.closedByUser) return;
    // Only seated clients (or ones resuming a stored seat) can recover; others just close.
    const resumable = this.seated && this.getSession() !== null;
    if (!resumable) {
      this.setStatus('closed');
      return;
    }
    const t = this.now();
    if (this.dropAt === null) this.dropAt = t;
    const delay = backoffDelay(this.attempt);
    if (t - this.dropAt + delay > RECONNECT_WINDOW_MS) {
      this.setStatus('closed');
      this.opts.onGiveUp?.('Could not reconnect within the reconnection window.');
      return;
    }
    this.attempt++;
    this.setStatus('reconnecting');
    this.timer = this.setTimer(() => {
      this.timer = null;
      if (!this.closedByUser) this.connect('reconnecting');
    }, delay);
  }

  private setStatus(s: NetStatus): void {
    if (this.status === s) return;
    this.status = s;
    this.opts.onStatus?.(s);
  }
}
