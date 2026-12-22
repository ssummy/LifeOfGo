import type { GameConfig } from './types';

export const DEFAULT_CONFIG: Readonly<GameConfig> = Object.freeze({
  size: 19,
  komi: 6.5,
  lifeActivationTurn: 15,
  borderRuleGraceTurns: 20,
  repetitionRule: 'positional-superko',
});

export interface ConfigError {
  field: string;
  message: string;
}

export type ConfigResult =
  | { ok: true; config: GameConfig }
  | { ok: false; errors: ConfigError[] };

const isInt = (v: unknown, min: number, max: number): boolean =>
  typeof v === 'number' && Number.isInteger(v) && v >= min && v <= max;

/**
 * Validates a partial config. Missing (undefined) fields come from `base`
 * (defaults unless given). On any error nothing is applied: the caller keeps
 * `base` and receives the list of errors. Inputs are never mutated.
 */
export function validateConfig(
  partial: Partial<Record<keyof GameConfig, unknown>> = {},
  base: GameConfig = DEFAULT_CONFIG,
): ConfigResult {
  const errors: ConfigError[] = [];
  const merged: Record<string, unknown> = { ...base };
  if (typeof partial !== 'object' || partial === null) {
    return { ok: false, errors: [{ field: '', message: 'config must be an object' }] };
  }
  for (const key of Object.keys(DEFAULT_CONFIG)) {
    const v = (partial as Record<string, unknown>)[key];
    if (v !== undefined) merged[key] = v;
  }

  if (merged.size !== 9 && merged.size !== 13 && merged.size !== 19) {
    errors.push({ field: 'size', message: 'size must be 9, 13, or 19' });
  }
  if (typeof merged.komi !== 'number' || !Number.isFinite(merged.komi)) {
    errors.push({ field: 'komi', message: 'komi must be a finite number' });
  }
  if (!isInt(merged.lifeActivationTurn, 1, 50)) {
    errors.push({ field: 'lifeActivationTurn', message: 'lifeActivationTurn must be an integer from 1 to 50' });
  }
  if (!isInt(merged.borderRuleGraceTurns, 0, 100)) {
    errors.push({ field: 'borderRuleGraceTurns', message: 'borderRuleGraceTurns must be an integer from 0 to 100' });
  }
  if (merged.repetitionRule !== 'positional-superko' && merged.repetitionRule !== 'border') {
    errors.push({ field: 'repetitionRule', message: "repetitionRule must be 'positional-superko' or 'border'" });
  }

  if (errors.length > 0) return { ok: false, errors };
  return { ok: true, config: merged as unknown as GameConfig };
}
