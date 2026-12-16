/** Share_Link helpers. A link carries only the room code, never a token (12.16, 12.22). */

export const ROOM_CODE_PATTERN = /^[A-Z0-9]{6}$/;

/** Returns `<origin><path>?room=<CODE>`. Defaults to the current page origin when available. */
export function buildShareLink(code: string, base?: string): string {
  const baseUrl = base ?? (globalThis as { location?: { href: string } }).location?.href;
  if (!baseUrl) throw new Error('buildShareLink needs a base URL outside the browser');
  const url = new URL(baseUrl);
  url.search = '';
  url.hash = '';
  url.searchParams.set('room', code);
  return url.toString();
}

/** Extracts the room code from a Share_Link, or null if absent or malformed. */
export function parseShareLink(link: string): string | null {
  let url: URL;
  try {
    url = new URL(link);
  } catch {
    return null;
  }
  const code = url.searchParams.get('room');
  if (code === null) return null;
  const upper = code.toUpperCase();
  return ROOM_CODE_PATTERN.test(upper) ? upper : null;
}
