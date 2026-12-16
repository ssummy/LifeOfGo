import { describe, expect, it } from 'vitest';
import fc from 'fast-check';
import { buildShareLink, parseShareLink, validateClientMessage, validateServerMessage } from './index';

describe('validateClientMessage', () => {
  it('accepts valid messages', () => {
    for (const m of [
      { type: 'create', config: { size: 9 } },
      { type: 'join', code: 'ABC234' },
      { type: 'reconnect', code: 'ABC234', token: 'tok' },
      { type: 'action', action: { type: 'place', point: 4 } },
      { type: 'action', action: { type: 'pass' } },
    ]) {
      expect(validateClientMessage(JSON.stringify(m)).ok).toBe(true);
    }
  });

  it('rejects oversize, bad JSON, and wrong shapes', () => {
    const big = JSON.stringify({ type: 'reconnect', code: 'ABC234', token: 'x'.repeat(5000) });
    expect(validateClientMessage(big)).toEqual({ ok: false, error: 'too-large' });
    expect(validateClientMessage('{nope')).toEqual({ ok: false, error: 'invalid-json' });
    expect(validateClientMessage('{"type":"join","code":"x"}').ok).toBe(false);
    expect(validateClientMessage('{"type":"action","action":{"type":"place","point":-1}}').ok).toBe(false);
  });

  it('never throws on arbitrary input', () => {
    fc.assert(fc.property(fc.anything(), (v) => { validateClientMessage(v); }));
  });
});

describe('validateServerMessage', () => {
  it('accepts presence and error messages', () => {
    expect(validateServerMessage('{"type":"opponent-disconnected"}').ok).toBe(true);
    expect(validateServerMessage('{"type":"error","code":"full","message":"Room full"}').ok).toBe(true);
  });
});

describe('share link', () => {
  it('round trips the code and carries no token', () => {
    const link = buildShareLink('ABC234', 'https://example.com/play?x=1#h');
    expect(link).toBe('https://example.com/play?room=ABC234');
    expect(parseShareLink(link)).toBe('ABC234');
    expect(link).not.toMatch(/token/i);
  });

  it('returns null for missing or malformed codes', () => {
    expect(parseShareLink('https://example.com/')).toBeNull();
    expect(parseShareLink('not a url')).toBeNull();
    expect(parseShareLink('https://example.com/?room=zz')).toBeNull();
  });

  it('round trips any valid code', () => {
    fc.assert(
      fc.property(fc.stringMatching(/^[A-Z0-9]{6}$/), (code) => {
        expect(parseShareLink(buildShareLink(code, 'https://h.example/'))).toBe(code);
      }),
    );
  });
});
