import { parse, serialize } from '@go-life/engine';
import type { GameState, Team } from '@go-life/engine';
import { resolvePlayer } from '../ai/players';
import type { PlayerId } from '../ai/players';

export const SAVE_KEY = 'go-life.save';
export const SAVE_VERSION = 1;

export type LocalMode = 'local' | 'single';

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface SavedGame {
  state: GameState;
  mode: LocalMode;
  /** The human's team in single-player mode. */
  humanTeam: Team;
  /** The computer opponent in single-player mode. Saves without it load as the default player. */
  opponent?: PlayerId;
}

export type LoadResult =
  | { status: 'none' }
  | { status: 'ok'; game: SavedGame }
  | { status: 'error'; notice: string };

function defaultStorage(): StorageLike | undefined {
  try {
    return (globalThis as { localStorage?: StorageLike }).localStorage;
  } catch {
    return undefined;
  }
}

/** Persists local and single-player games in localStorage through the engine serializer (10.5). */
export class LocalStore {
  private readonly storage: StorageLike | undefined;

  constructor(storage?: StorageLike, private readonly key: string = SAVE_KEY) {
    this.storage = storage ?? defaultStorage();
  }

  /** Returns false when the write failed (storage missing, full, or blocked). */
  save(game: SavedGame): boolean {
    try {
      if (!this.storage) return false;
      const text = JSON.stringify({
        version: SAVE_VERSION,
        mode: game.mode,
        humanTeam: game.humanTeam,
        opponent: game.opponent,
        game: serialize(game.state),
      });
      this.storage.setItem(this.key, text);
      return true;
    } catch {
      return false;
    }
  }

  /** Never throws. A corrupt or unreadable save yields `error` with a user-facing notice. */
  load(): LoadResult {
    let raw: string | null;
    try {
      raw = this.storage?.getItem(this.key) ?? null;
    } catch {
      return { status: 'error', notice: 'Saved game could not be read. Starting a new game.' };
    }
    if (raw === null) return { status: 'none' };
    const fail = (why: string): LoadResult => ({
      status: 'error',
      notice: `Saved game could not be restored (${why}). Starting a new game.`,
    });
    let data: unknown;
    try {
      data = JSON.parse(raw);
    } catch {
      return fail('invalid data');
    }
    if (typeof data !== 'object' || data === null) return fail('invalid data');
    const d = data as Record<string, unknown>;
    if (d.version !== SAVE_VERSION) return fail('unsupported version');
    if (d.mode !== 'local' && d.mode !== 'single') return fail('invalid mode');
    if (d.humanTeam !== 'black' && d.humanTeam !== 'white') return fail('invalid team');
    if (typeof d.game !== 'string') return fail('missing game');
    const parsed = parse(d.game);
    if (!parsed.ok) return fail(parsed.error);
    return {
      status: 'ok',
      game: {
        state: parsed.state,
        mode: d.mode,
        humanTeam: d.humanTeam,
        opponent: resolvePlayer(d.opponent),
      },
    };
  }

  clear(): void {
    try {
      this.storage?.removeItem(this.key);
    } catch {
      /* ignore */
    }
  }
}
