import {
  SIZE_CAP_BYTES,
  loadArtifact,
  type ArtifactSource,
  type LoadedModel,
} from '@go-life/learned';
import type { LearnedPlayerId } from '../players';
import type { FallbackReason } from '../search';

export type ModelStatus =
  | { state: 'idle' }
  | { state: 'loading' }
  | { state: 'ready'; model: LoadedModel }
  | { state: 'failed'; reason: FallbackReason; detail: string; attempts: number };

export const MAX_FETCH_ATTEMPTS = 2;

interface Entry {
  status: ModelStatus;
  attempts: number;
  inflight: Promise<ModelStatus> | null;
}

/**
 * Loads and caches the model of each learned player.
 * One shared in-flight load per player, at most `maxAttempts` fetch attempts, integrity failures cached at once.
 * Players never share state.
 */
export class ModelRegistry {
  private readonly entries = new Map<LearnedPlayerId, Entry>();

  constructor(
    private readonly source: (player: LearnedPlayerId) => ArtifactSource,
    private readonly maxAttempts: number = MAX_FETCH_ATTEMPTS,
  ) {}

  private entry(player: LearnedPlayerId): Entry {
    let e = this.entries.get(player);
    if (!e) {
      e = { status: { state: 'idle' }, attempts: 0, inflight: null };
      this.entries.set(player, e);
    }
    return e;
  }

  peek(player: LearnedPlayerId): ModelStatus {
    return this.entries.get(player)?.status ?? { state: 'idle' };
  }

  /** Resolves to the status after loading. Never rejects. */
  ensure(player: LearnedPlayerId): Promise<ModelStatus> {
    const e = this.entry(player);
    if (e.inflight) return e.inflight;
    const s = e.status;
    if (s.state === 'ready') return Promise.resolve(s);
    if (s.state === 'failed' && (s.reason !== 'fetch-failed' || e.attempts >= this.maxAttempts)) {
      return Promise.resolve(s);
    }
    e.attempts += 1;
    e.status = { state: 'loading' };
    e.inflight = this.load(player, e).then((status) => {
      e.status = status;
      e.inflight = null;
      return status;
    });
    return e.inflight;
  }

  private async load(player: LearnedPlayerId, e: Entry): Promise<ModelStatus> {
    try {
      const result = await loadArtifact(this.source(player), {
        player,
        kind: player === 'rl-bot' ? ['policy-value', 'afterstate-value'] : 'heuristic-weights',
        sizeCapBytes: SIZE_CAP_BYTES[player],
      });
      if (result.ok) return { state: 'ready', model: result.model };
      return { state: 'failed', reason: result.reason, detail: result.detail, attempts: e.attempts };
    } catch (err) {
      return { state: 'failed', reason: 'internal-error', detail: String(err), attempts: e.attempts };
    }
  }
}

/** Artifact source that fetches `<base>models/<id>/<file>`. */
function fetchSource(player: LearnedPlayerId, base: string): ArtifactSource {
  const url = (name: string): string => `${base}models/${player}/${name}`;
  const get = async (name: string): Promise<Response> => {
    const res = await fetch(url(name));
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${url(name)}`);
    return res;
  };
  return {
    readText: async (name) => (await get(name)).text(),
    readBytes: async (name) => new Uint8Array(await (await get(name)).arrayBuffer()),
  };
}

let shared: ModelRegistry | null = null;

/** The page-wide registry that fetches artifacts from `models/<id>/` under `BASE_URL`. */
export function defaultRegistry(): ModelRegistry {
  if (!shared) {
    const base = import.meta.env?.BASE_URL ?? '/';
    shared = new ModelRegistry((player) => fetchSource(player, base));
  }
  return shared;
}
