import { parseManifest } from '@go-life/learned';
import type { LearnedPlayerId } from '../players';
import type { PlayerModelInfo } from '../playerLabels';

export type TextFetcher = (url: string) => Promise<string>;

const defaultFetcher: TextFetcher = async (url) => {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
  return res.text();
};

/**
 * Fetches only the manifest of a learned player's model (never the weights).
 * Returns `null` when the manifest is missing, unreadable or invalid, or belongs to another player.
 */
export async function loadModelInfo(
  player: LearnedPlayerId,
  base: string = import.meta.env?.BASE_URL ?? '/',
  fetchText: TextFetcher = defaultFetcher,
): Promise<PlayerModelInfo | null> {
  try {
    const text = await fetchText(`${base}models/${player}/manifest.json`);
    const parsed = parseManifest(text);
    if (!parsed.ok || parsed.manifest.player !== player) return null;
    return {
      experimental: parsed.manifest.experimental,
      supportedSizes: [...parsed.manifest.supportedSizes],
    };
  } catch {
    return null;
  }
}
