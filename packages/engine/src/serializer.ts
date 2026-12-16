import { validateConfig } from './config';
import { applyAction, newGame } from './turn';
import type { Action, GameConfig, GameState, Team } from './types';

export const SERIALIZER_VERSION = 1;

export type ParseResult = { ok: true; state: GameState } | { ok: false; error: string };

/**
 * Serializes config, move list and resigned flag to JSON text. The text is derived
 * from config and moves only, so serialize(parse(serialize(s))) === serialize(s).
 * `resigned` is the team that resigned, or null.
 */
export function serialize(state: GameState): string {
  const c = state.config;
  const config: GameConfig = {
    size: c.size,
    komi: c.komi,
    lifeActivationTurn: c.lifeActivationTurn,
    borderRuleGraceTurns: c.borderRuleGraceTurns,
    repetitionRule: c.repetitionRule,
  };
  const moves: Action[] = [];
  let resigned: Team | null = null;
  for (const h of state.history) {
    if (h.action.type === 'resign') resigned = h.team;
    else if (h.action.type === 'place') moves.push({ type: 'place', point: h.action.point });
    else moves.push({ type: 'pass' });
  }
  return JSON.stringify({ version: SERIALIZER_VERSION, config, moves, resigned });
}

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v);

/** Parses serialized text and replays moves from an empty board. Never throws. */
export function parse(text: string): ParseResult {
  try {
    if (typeof text !== 'string') return { ok: false, error: 'input must be a string' };
    let data: unknown;
    try {
      data = JSON.parse(text);
    } catch {
      return { ok: false, error: 'invalid JSON' };
    }
    if (!isRecord(data)) return { ok: false, error: 'root must be an object' };
    if (data.version !== SERIALIZER_VERSION) {
      return { ok: false, error: `unsupported version: ${String(data.version)}` };
    }
    if (!isRecord(data.config)) return { ok: false, error: 'config must be an object' };
    const cfg = validateConfig(data.config);
    if (!cfg.ok) {
      return {
        ok: false,
        error: `invalid config: ${cfg.errors.map((e) => `${e.field}: ${e.message}`).join('; ')}`,
      };
    }
    if (!Array.isArray(data.moves)) return { ok: false, error: 'moves must be an array' };
    const resigned = data.resigned;
    if (resigned !== null && resigned !== 'black' && resigned !== 'white') {
      return { ok: false, error: "resigned must be null, 'black', or 'white'" };
    }

    const max = cfg.config.size * cfg.config.size;
    const moves: Action[] = [];
    for (let i = 0; i < data.moves.length; i++) {
      const m: unknown = data.moves[i];
      if (!isRecord(m)) return { ok: false, error: `move ${i}: must be an object` };
      if (m.type === 'pass') {
        moves.push({ type: 'pass' });
      } else if (m.type === 'place') {
        const p = m.point;
        if (typeof p !== 'number' || !Number.isInteger(p) || p < 0 || p >= max) {
          return { ok: false, error: `move ${i}: point must be an integer from 0 to ${max - 1}` };
        }
        moves.push({ type: 'place', point: p });
      } else {
        return { ok: false, error: `move ${i}: type must be 'place' or 'pass'` };
      }
    }

    let state = newGame(cfg.config);
    for (let i = 0; i < moves.length; i++) {
      const r = applyAction(state, moves[i]!);
      if (!r.ok) return { ok: false, error: `move ${i}: rejected (${r.reason})` };
      state = r.state;
    }
    if (resigned !== null) {
      if (state.status !== 'playing') return { ok: false, error: 'resignation after game end' };
      if (state.toMove !== resigned) {
        return { ok: false, error: `resignation by ${resigned} out of turn` };
      }
      const r = applyAction(state, { type: 'resign' });
      if (!r.ok) return { ok: false, error: `resignation rejected (${r.reason})` };
      state = r.state;
    }
    return { ok: true, state };
  } catch (e) {
    return { ok: false, error: e instanceof Error ? e.message : 'unknown error' };
  }
}
