/**
 * Evolution loop (design section 5): evaluate, log, checkpoint, stop or breed. Resume reads the
 * checkpoint of the last completed generation and breeds from its stored fitness. Every generator is
 * derived from the seed and the generation, so a resumed run equals an uninterrupted one.
 */
import { appendFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { fsSource } from '@go-life/learned';
import type { ModelManifest } from '@go-life/learned';
import { exportArtifact } from '@go-life/learned';
import type { GameConfig } from '@go-life/engine';
import { EvoCheckpointError, EVO_CKPT_FORMAT, EVO_CODE_VERSION, hasCheckpoint, readLatestCheckpoint, writeCheckpoint } from './checkpoint';
import type { EvoCheckpoint } from './checkpoint';
import { validateEvoConfig } from './config';
import type { EvoConfig } from './config';
import { computeFitness, playEvoGame } from './fitness';
import type { EvoGameConfig, EvoGameResult } from './fitness';
import { bobPrior, initialPopulation, nextGeneration } from './operators';
import type { Individual } from './operators';
import { createEvoPool } from './pool';
import type { EvoPool } from './pool';
import { buildSchedule, sideScoreFor } from './schedule';

export interface GenerationStats {
  generation: number;
  best: number;
  mean: number;
  worst: number;
  /** Win rate (draw counts half) of the best individual in its games against Bob; null with no such games. */
  bestVsBob: number | null;
  /** Wall-clock seconds of this generation's evaluation. */
  seconds: number;
  /** Cumulative generations including earlier runs. */
  cumulativeGenerations: number;
  cumulativeSeconds: number;
}

export interface EvolveOptions {
  config: EvoConfig;
  /** Resume from the checkpoint in `config.checkpointDir`. Without it, an existing checkpoint is an error. */
  resume?: boolean;
  /** Artifact directory. Default: `<checkpointDir>/model`. */
  outDir?: string;
  /** Overrides on top of the Engine `DEFAULT_CONFIG` (tests only; training is on 19x19). */
  game?: Partial<GameConfig>;
  /** Injected pool (tests); otherwise one is created from `config.workers`. */
  pool?: EvoPool;
  /** Seconds clock; defaults to `performance.now() / 1000`. */
  clock?: () => number;
  /** Receives every log record in addition to the log file. */
  onLog?: (record: Record<string, unknown>) => void;
  /** Disable writing `<checkpointDir>/evolution.log`. */
  logFile?: boolean;
}

export interface EvolveResult {
  /** Last evaluated generation. */
  generation: number;
  stoppedBy: 'generations' | 'budget';
  best: { index: number; fitness: number; weights: Float32Array };
  manifest: ModelManifest;
  outDir: string;
  checkpointDir: string;
}

const RUN_FIELDS: ReadonlyArray<keyof EvoConfig> = [
  'seed',
  'featureCount',
  'populationSize',
  'tournamentRounds',
  'anchorGames',
  'maxTurns',
  'eliteCount',
  'selectionTournamentSize',
  'crossoverRate',
  'mutationRate',
  'mutationSigma',
  'sigmaDecay',
  'maxCandidates',
];

function gameConfig(cfg: EvoConfig, game?: Partial<GameConfig>): EvoGameConfig {
  return { maxTurns: cfg.maxTurns, featureCount: cfg.featureCount, maxCandidates: cfg.maxCandidates, ...(game ? { game } : {}) };
}

/** Index of the highest fitness; ties go to the lower index. */
export function bestIndex(fitness: readonly number[]): number {
  let b = 0;
  for (let i = 1; i < fitness.length; i++) if (fitness[i]! > fitness[b]!) b = i;
  return b;
}

/**
 * Plays `games` timed sample games (the Bob-style prior against Bob) in this process and returns the
 * fitness games per generation and an estimate of the seconds per generation (Requirement 7.19).
 */
export function timedSample(
  cfg: EvoConfig,
  opts: { games?: number; game?: Partial<GameConfig>; clock?: () => number } = {},
): { gamesPerGeneration: number; secondsPerGame: number; estimatedSecondsPerGeneration: number } {
  const clock = opts.clock ?? (() => performance.now() / 1000);
  const n = Math.max(1, opts.games ?? 2);
  const gcfg = gameConfig(cfg, opts.game);
  const prior = bobPrior(cfg.featureCount);
  const t0 = clock();
  for (let i = 0; i < n; i++) playEvoGame({ seed: 1000 + i }, prior, 'bob', gcfg);
  const secondsPerGame = (clock() - t0) / n;
  const gamesPerGeneration = buildSchedule(cfg, 0).length;
  return {
    gamesPerGeneration,
    secondsPerGame,
    estimatedSecondsPerGeneration: (gamesPerGeneration * secondsPerGame) / cfg.workers,
  };
}

function toIndividuals(c: EvoCheckpoint): Individual[] {
  return c.population.map((p) => ({ weights: Float32Array.from(p.weights), fitness: p.fitness }));
}

/** Win rate of individual `idx` against Bob over the scheduled games. */
function winRateVsBob(
  specs: ReturnType<typeof buildSchedule>,
  results: readonly Pick<EvoGameResult, 'winner'>[],
  idx: number,
): number | null {
  let total = 0;
  let games = 0;
  specs.forEach((s, i) => {
    const s1 = sideScoreFor(s, idx, results[i]!.winner);
    if (s1 === null) return;
    const other = s.blackId === idx ? s.whiteId : s.blackId;
    if (other !== 'bob') return;
    total += s1;
    games++;
  });
  return games > 0 ? total / games : null;
}

export async function evolve(opts: EvolveOptions): Promise<EvolveResult> {
  const cfg = validateEvoConfig({ ...opts.config });
  const clock = opts.clock ?? (() => performance.now() / 1000);
  const dir = cfg.checkpointDir;
  const outDir = opts.outDir ?? join(dir, 'model');

  const existing = hasCheckpoint(dir);
  let ckpt: EvoCheckpoint | null = null;
  if (opts.resume) {
    ckpt = readLatestCheckpoint(dir);
    if (!ckpt) throw new EvoCheckpointError(`no checkpoint to resume in ${dir}`);
    for (const f of RUN_FIELDS) {
      if (ckpt.config[f] !== cfg[f]) {
        throw new EvoCheckpointError(
          `config field "${f}" is ${JSON.stringify(cfg[f])} but the checkpoint was written with ${JSON.stringify(ckpt.config[f])}`,
        );
      }
    }
  } else if (existing) {
    throw new EvoCheckpointError(`${dir} already holds a checkpoint; pass resume or choose another directory`);
  }

  mkdirSync(dir, { recursive: true });
  const log = (record: Record<string, unknown>): void => {
    opts.onLog?.(record);
    if (opts.logFile !== false) appendFileSync(join(dir, 'evolution.log'), `${JSON.stringify(record)}\n`);
  };
  log({ event: ckpt ? 'resume' : 'start', seed: cfg.seed, config: cfg, formatVersion: EVO_CKPT_FORMAT, codeVersion: EVO_CODE_VERSION });

  const gcfg = gameConfig(cfg, opts.game);
  const ownPool = !opts.pool;
  const pool = opts.pool ?? createEvoPool(cfg.workers, gcfg);
  const runStart = clock();
  const elapsedBefore = ckpt?.elapsedSeconds ?? 0;
  const cumulative = (): number => elapsedBefore + (clock() - runStart);

  try {
    let g = ckpt ? ckpt.generation : 0;
    let individuals: Individual[] = ckpt ? toIndividuals(ckpt) : [];
    let population: Float32Array[] = ckpt ? [] : initialPopulation(cfg);
    let evaluated = ckpt !== null;
    let stoppedBy: 'generations' | 'budget';

    for (;;) {
      if (!evaluated) {
        const t0 = clock();
        const specs = buildSchedule(cfg, g);
        const results = await pool.play(specs, population);
        const fitness = computeFitness(specs, results, cfg.populationSize);
        individuals = population.map((weights, i) => ({ weights, fitness: fitness[i]! }));
        const bi = bestIndex(fitness);
        const elapsed = cumulative();
        const stats: GenerationStats = {
          generation: g,
          best: fitness[bi]!,
          mean: fitness.reduce((a, b) => a + b, 0) / fitness.length,
          worst: Math.min(...fitness),
          bestVsBob: winRateVsBob(specs, results, bi),
          seconds: clock() - t0,
          cumulativeGenerations: g + 1,
          cumulativeSeconds: elapsed,
        };
        writeCheckpoint(dir, {
          format: EVO_CKPT_FORMAT,
          codeVersion: EVO_CODE_VERSION,
          generation: g,
          elapsedSeconds: elapsed,
          seed: cfg.seed,
          rngState: { seed: cfg.seed, generation: g },
          config: cfg,
          population: individuals.map((p) => ({ weights: Array.from(p.weights), fitness: p.fitness })),
          best: { index: bi, fitness: fitness[bi]!, weights: Array.from(population[bi]!) },
        });
        log({ event: 'generation', ...stats });
      }
      evaluated = false;

      if (g + 1 >= cfg.generations) {
        stoppedBy = 'generations';
        break;
      }
      if (clock() - runStart >= cfg.budgetSeconds) {
        stoppedBy = 'budget';
        break;
      }
      population = nextGeneration(individuals, cfg, g, cfg.seed);
      g++;
    }

    const bi = bestIndex(individuals.map((p) => p.fitness));
    const best = individuals[bi]!;
    const elapsed = cumulative();
    const manifest = await exportArtifact(fsSource(outDir), {
      manifest: {
        kind: 'heuristic-weights',
        player: 'evo-bot',
        supportedSizes: [9, 13, 19],
        seed: cfg.seed,
        trainedAt: new Date().toISOString(),
        progress: { unit: 'generation', count: g + 1, trainingSeconds: Math.round(elapsed * 1000) / 1000 },
        featureSetVersion: `feat-v1/${cfg.featureCount}`,
        weightCount: cfg.featureCount,
        search: { radius: 2, maxCandidates: cfg.maxCandidates },
      },
      weights: best.weights,
    });
    log({ event: 'export', stoppedBy, generation: g, sha256: manifest.sha256, outDir });
    return { generation: g, stoppedBy, best: { index: bi, fitness: best.fitness, weights: best.weights }, manifest, outDir, checkpointDir: dir };
  } finally {
    if (ownPool) await pool.close();
  }
}
