/**
 * Evolution_Trainer configuration (design section 5). Every field is validated; an invalid
 * field throws an `EvoConfigError` that names it (Requirement 7.21).
 */
import { cpus } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

/** `tools/training/checkpoints/evo-bot`, resolved from this file so the default does not depend on the working directory. */
export const DEFAULT_EVO_CHECKPOINT_DIR = join(dirname(fileURLToPath(import.meta.url)), '..', '..', 'checkpoints', 'evo-bot');

export interface EvoConfig {
  seed: number;
  featureCount: number;
  populationSize: number;
  generations: number;
  budgetSeconds: number;
  tournamentRounds: number;
  anchorGames: number;
  maxTurns: number;
  eliteCount: number;
  selectionTournamentSize: number;
  crossoverRate: number;
  mutationRate: number;
  mutationSigma: number;
  sigmaDecay: number;
  maxCandidates: number;
  workers: number;
  checkpointDir: string;
}

export class EvoConfigError extends Error {
  readonly field: string;
  constructor(field: string, message: string) {
    super(`invalid config field "${field}": ${message}`);
    this.name = 'EvoConfigError';
    this.field = field;
  }
}

export function defaultWorkers(): number {
  return Math.max(1, cpus().length - 1);
}

export function defaultEvoConfig(): EvoConfig {
  return {
    seed: 1,
    featureCount: 32,
    populationSize: 64,
    generations: 1000,
    budgetSeconds: 14400,
    tournamentRounds: 4,
    anchorGames: 2,
    maxTurns: 250,
    eliteCount: 4,
    selectionTournamentSize: 3,
    crossoverRate: 0.9,
    mutationRate: 0.15,
    mutationSigma: 0.1,
    sigmaDecay: 0.98,
    maxCandidates: 80,
    workers: defaultWorkers(),
    checkpointDir: DEFAULT_EVO_CHECKPOINT_DIR,
  };
}

const KEYS: ReadonlyArray<keyof EvoConfig> = Object.keys(defaultEvoConfig()) as Array<keyof EvoConfig>;

function isInt(v: unknown): v is number {
  return typeof v === 'number' && Number.isInteger(v);
}

function isFiniteNum(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

/**
 * Merge `partial` over the defaults and validate every field. Unknown fields are rejected.
 * Throws `EvoConfigError` naming the first invalid field.
 */
export function validateEvoConfig(partial: Record<string, unknown> = {}): EvoConfig {
  if (partial === null || typeof partial !== 'object' || Array.isArray(partial)) {
    throw new EvoConfigError('config', 'must be an object');
  }
  for (const key of Object.keys(partial)) {
    if (!(KEYS as readonly string[]).includes(key)) throw new EvoConfigError(key, 'unknown field');
  }
  const c: Record<string, unknown> = { ...defaultEvoConfig(), ...partial };

  const need = (field: keyof EvoConfig, ok: boolean, rule: string): void => {
    if (!ok) throw new EvoConfigError(field, `${rule} (got ${JSON.stringify(c[field])})`);
  };
  const v = (f: keyof EvoConfig): unknown => c[f];

  need('seed', isInt(v('seed')) && (v('seed') as number) >= 0 && (v('seed') as number) <= 0xffffffff, 'must be a uint32');
  need('featureCount', isInt(v('featureCount')) && (v('featureCount') as number) >= 20 && (v('featureCount') as number) <= 50, 'must be an integer from 20 to 50');
  need('populationSize', isInt(v('populationSize')) && (v('populationSize') as number) >= 4 && (v('populationSize') as number) % 2 === 0, 'must be an even integer of at least 4');
  need('generations', isInt(v('generations')) && (v('generations') as number) > 0, 'must be a positive integer');
  need('budgetSeconds', isFiniteNum(v('budgetSeconds')) && (v('budgetSeconds') as number) > 0, 'must be a positive number');
  need('tournamentRounds', isInt(v('tournamentRounds')) && (v('tournamentRounds') as number) >= 0, 'must be a non-negative integer');
  need('anchorGames', isInt(v('anchorGames')) && (v('anchorGames') as number) >= 0, 'must be a non-negative integer');
  need(
    'tournamentRounds',
    (v('tournamentRounds') as number) + (v('anchorGames') as number) > 0,
    'tournamentRounds + anchorGames must be positive',
  );
  need('maxTurns', isInt(v('maxTurns')) && (v('maxTurns') as number) > 0, 'must be a positive integer');
  need(
    'eliteCount',
    isInt(v('eliteCount')) && (v('eliteCount') as number) >= 0 && (v('eliteCount') as number) < (v('populationSize') as number),
    'must be an integer from 0 to populationSize - 1',
  );
  need('selectionTournamentSize', isInt(v('selectionTournamentSize')) && (v('selectionTournamentSize') as number) >= 1, 'must be a positive integer');
  need('crossoverRate', isFiniteNum(v('crossoverRate')) && (v('crossoverRate') as number) >= 0 && (v('crossoverRate') as number) <= 1, 'must be in [0, 1]');
  need('mutationRate', isFiniteNum(v('mutationRate')) && (v('mutationRate') as number) >= 0 && (v('mutationRate') as number) <= 1, 'must be in [0, 1]');
  need('mutationSigma', isFiniteNum(v('mutationSigma')) && (v('mutationSigma') as number) >= 0, 'must be a non-negative number');
  need('sigmaDecay', isFiniteNum(v('sigmaDecay')) && (v('sigmaDecay') as number) > 0 && (v('sigmaDecay') as number) <= 1, 'must be in (0, 1]');
  need('maxCandidates', isInt(v('maxCandidates')) && (v('maxCandidates') as number) >= 1, 'must be a positive integer');
  need('workers', isInt(v('workers')) && (v('workers') as number) >= 1, 'must be a positive integer');
  need('checkpointDir', typeof v('checkpointDir') === 'string' && (v('checkpointDir') as string).length > 0, 'must be a non-empty string');

  return c as unknown as EvoConfig;
}
