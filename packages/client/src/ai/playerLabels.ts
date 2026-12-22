import { PLAYER_NAMES, isLearnedPlayer, type LearnedPlayerId, type PlayerId } from './players';
import type { FallbackReason } from './search';

/** What the main thread knows about a learned player's shipped model (from its manifest only). */
export interface PlayerModelInfo {
  experimental: boolean;
  supportedSizes: readonly number[];
}

const DEFAULT_SUPPORTED_SIZES: readonly number[] = [19];
const FALLBACK_NAME = PLAYER_NAMES['do-better-bob'];

const infos = new Map<LearnedPlayerId, PlayerModelInfo>();
const listeners = new Set<() => void>();

function emit(): void {
  for (const fn of [...listeners]) fn();
}

/** Stores (or clears, with `null`) the manifest info of a learned player and notifies subscribers. */
export function setPlayerModelInfo(id: LearnedPlayerId, info: PlayerModelInfo | null): void {
  if (info === null) infos.delete(id);
  else infos.set(id, { experimental: info.experimental, supportedSizes: [...info.supportedSizes] });
  emit();
}

export function getPlayerModelInfo(id: PlayerId): PlayerModelInfo | null {
  return isLearnedPlayer(id) ? (infos.get(id) ?? null) : null;
}

/** Display name, with " (experimental)" for a learned player whose manifest says so. */
export function playerLabel(id: PlayerId): string {
  const name = PLAYER_NAMES[id];
  return getPlayerModelInfo(id)?.experimental ? `${name} (experimental)` : name;
}

/** Subscribes to label changes. Returns the unsubscribe function. */
export function onPlayerLabelsChange(fn: () => void): () => void {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

/** Board sizes a player supports. `null` means every size. */
export function supportedSizesOf(id: PlayerId): readonly number[] | null {
  if (!isLearnedPlayer(id)) return null;
  return getPlayerModelInfo(id)?.supportedSizes ?? DEFAULT_SUPPORTED_SIZES;
}

function sizesPhrase(sizes: readonly number[]): string {
  const names = [...sizes].sort((a, b) => a - b).map((s) => `${s}x${s}`);
  if (names.length <= 1) return names[0] ?? 'no board';
  if (names.length === 2) return `${names[0]} and ${names[1]}`;
  return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}

/** Setup screen note for a learned player on an unsupported board size, else `null`. */
export function setupNote(id: PlayerId, size: number): string | null {
  const sizes = supportedSizesOf(id);
  if (sizes === null || sizes.includes(size)) return null;
  return `${PLAYER_NAMES[id]} plays on ${sizesPhrase(sizes)} only, uses ${FALLBACK_NAME} moves on this board`;
}

const REASON_TEXT: Record<FallbackReason, string> = {
  'fetch-failed': 'model could not be fetched',
  'parse-failed': 'model file could not be parsed',
  'format-version': 'unsupported model format version',
  'kind-mismatch': 'wrong model kind',
  'owner-mismatch': 'model belongs to another player',
  'size-cap': 'model is too large',
  'byte-length': 'model file has the wrong length',
  checksum: 'checksum mismatch',
  'encoding-version': 'unsupported encoding version',
  'feature-set': 'unsupported feature set',
  'weight-length': 'wrong number of weights',
  architecture: 'invalid network architecture',
  'unsupported-size': 'unsupported board size',
  'non-finite': 'model produced invalid scores',
  'not-loaded': 'model is not loaded yet',
  'internal-error': 'internal error',
};

/** Notice text shown when a learned player used the fallback player for a move. */
export function fallbackNotice(player: LearnedPlayerId, reason: FallbackReason, size: number): string {
  const name = PLAYER_NAMES[player];
  if (reason === 'unsupported-size') {
    const sizes = supportedSizesOf(player) ?? DEFAULT_SUPPORTED_SIZES;
    return `${name} plays ${sizesPhrase(sizes)} only. ${FALLBACK_NAME} chose this move on the ${size}x${size} board.`;
  }
  return `${name} could not use its model (${REASON_TEXT[reason]}). ${FALLBACK_NAME} chose this move.`;
}
