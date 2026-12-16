import { ROOM_CODE_PATTERN, parseShareLink } from '@go-life/protocol';

export interface JoinTarget {
  join(code: string): void;
}

/**
 * Auto-join from `?room=CODE` (12.19). Returns the code that was joined,
 * or null when the URL has no valid room parameter.
 */
export function autoJoinFromUrl(net: JoinTarget, href: string): string | null {
  const code = parseShareLink(href);
  if (code === null) return null;
  net.join(code);
  return code;
}

/** Normalizes manual input; null when it is not a valid 6-character code. */
export function normalizeRoomCode(input: string): string | null {
  const code = input.trim().toUpperCase();
  return ROOM_CODE_PATTERN.test(code) ? code : null;
}

export type CopyResult = { ok: true } | { ok: false; fallbackText: string };

/**
 * Copies the link with the Clipboard API (12.17). When the API is missing
 * or rejects, returns the text for display as selectable text (12.18).
 */
export async function copyShareLink(
  link: string,
  clipboard: { writeText(text: string): Promise<void> } | undefined = (
    globalThis as { navigator?: { clipboard?: { writeText(t: string): Promise<void> } } }
  ).navigator?.clipboard,
): Promise<CopyResult> {
  if (!clipboard || typeof clipboard.writeText !== 'function') {
    return { ok: false, fallbackText: link };
  }
  try {
    await clipboard.writeText(link);
    return { ok: true };
  } catch {
    return { ok: false, fallbackText: link };
  }
}

/** Shows the link in a read-only input, selected, so the user can copy it manually (12.18). */
export function showSelectableLink(container: HTMLElement, link: string): HTMLInputElement {
  const doc = container.ownerDocument;
  const input = doc.createElement('input');
  input.type = 'text';
  input.readOnly = true;
  input.value = link;
  input.className = 'share-link-fallback';
  input.setAttribute('aria-label', 'Share link');
  container.appendChild(input);
  input.focus();
  input.select();
  return input;
}

export interface JoinErrorView {
  show(message: string): void;
  hide(): void;
}

/**
 * Error display with a manual code entry form (12.20, 12.21). Submitting a
 * valid code calls `onSubmit(code)`; an invalid one shows a format message.
 */
export function createJoinErrorView(
  container: HTMLElement,
  onSubmit: (code: string) => void,
): JoinErrorView {
  const doc = container.ownerDocument;
  const root = doc.createElement('form');
  root.className = 'join-error';
  root.hidden = true;

  const msg = doc.createElement('p');
  msg.setAttribute('role', 'alert');

  const label = doc.createElement('label');
  label.textContent = 'Room code ';
  const input = doc.createElement('input');
  input.type = 'text';
  input.maxLength = 6;
  input.autocomplete = 'off';
  input.setAttribute('aria-label', 'Room code');
  label.appendChild(input);

  const button = doc.createElement('button');
  button.type = 'submit';
  button.textContent = 'Join';

  root.append(msg, label, button);
  root.addEventListener('submit', (e) => {
    e.preventDefault();
    const code = normalizeRoomCode(input.value);
    if (code === null) {
      msg.textContent = 'Room codes are 6 letters or digits.';
      return;
    }
    onSubmit(code);
  });
  container.appendChild(root);

  return {
    show(message) {
      msg.textContent = message;
      root.hidden = false;
      input.value = '';
      input.focus();
    },
    hide() {
      root.hidden = true;
    },
  };
}
