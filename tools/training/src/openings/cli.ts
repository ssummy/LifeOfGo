/**
 * Opening_Generator CLI.
 *
 *   npm run openings -w tools/training -- [--seed 1] [--per-side 2000] [--board-size 19]
 *     [--ply-min 20] [--ply-max 120] [--post-activation-share 0.5] [--bob-mix-share 0]
 *     [--workers N] [--out runs/openings/library-19.json]
 *
 * Writes one library file atomically. Exits non-zero with a message on a bad argument or a failed slot.
 */
import { availableParallelism } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { computeEngineVersion } from '../golden/generate';
import { DEFAULT_GENERATOR_CONFIG, validateGeneratorConfig, writeLibrary } from './generate';
import type { GeneratorConfig } from './generate';

export interface CliOptions {
  config: GeneratorConfig;
  workers: number;
  out: string;
}

const HERE = dirname(fileURLToPath(import.meta.url));
export const DEFAULT_OUT = join(HERE, '..', '..', 'runs', 'openings', 'library-19.json');

const FLAGS = new Set([
  'seed',
  'per-side',
  'board-size',
  'ply-min',
  'ply-max',
  'post-activation-share',
  'bob-mix-share',
  'workers',
  'out',
]);

/** Parses argv (without node and script). Throws an `Error` naming the invalid argument. */
export function parseArgs(argv: readonly string[], engineVersion: string): CliOptions {
  const raw = new Map<string, string>();
  for (let i = 0; i < argv.length; i += 2) {
    const flag = argv[i]!;
    if (!flag.startsWith('--')) throw new Error(`unexpected argument ${flag}`);
    if (!FLAGS.has(flag.slice(2))) throw new Error(`unknown option ${flag}`);
    const value = argv[i + 1];
    if (value === undefined) throw new Error(`option ${flag} needs a value`);
    raw.set(flag.slice(2), value);
  }
  const int = (name: string, def: number): number => {
    const v = raw.get(name);
    if (v === undefined) return def;
    if (!/^-?\d+$/.test(v) || !Number.isSafeInteger(Number(v))) throw new Error(`option --${name} must be an integer`);
    return Number(v);
  };
  const num = (name: string, def: number): number => {
    const v = raw.get(name);
    if (v === undefined) return def;
    const n = Number(v);
    if (v.trim() === '' || !Number.isFinite(n)) throw new Error(`option --${name} must be a number`);
    return n;
  };
  const d = DEFAULT_GENERATOR_CONFIG;
  const config = {
    librarySeed: int('seed', 1),
    boardSize: int('board-size', d.boardSize),
    perSide: int('per-side', d.perSide),
    plyRange: [int('ply-min', d.plyRange[0]), int('ply-max', d.plyRange[1])],
    postActivationShare: num('post-activation-share', d.postActivationShare),
    bobMixShare: num('bob-mix-share', d.bobMixShare),
    engineVersion,
  } as GeneratorConfig;
  validateGeneratorConfig(config);
  const workers = int('workers', Math.max(1, availableParallelism() - 1));
  if (workers < 1) throw new Error('option --workers must be at least 1');
  return { config, workers, out: resolve(raw.get('out') ?? DEFAULT_OUT) };
}

/** Generates the library and prints a one-line JSON summary. */
export async function runCli(opts: CliOptions): Promise<void> {
  const t0 = Date.now();
  let lastPct = -1;
  const lib = await writeLibrary(opts.out, opts.config, {
    workers: opts.workers,
    onProgress: (done, total) => {
      const pct = Math.floor((done * 100) / total / 10) * 10;
      if (pct !== lastPct) {
        lastPct = pct;
        console.error(`openings: ${done}/${total} positions`);
      }
    },
  });
  const seconds = (Date.now() - t0) / 1000;
  console.log(
    JSON.stringify({
      out: opts.out,
      counts: lib.header.counts,
      bodySha256: lib.header.bodySha256,
      seconds,
      secondsPerPosition: seconds / Math.max(1, lib.positions.length),
    }),
  );
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    await runCli(parseArgs(process.argv.slice(2), computeEngineVersion()));
  } catch (e) {
    console.error(`openings: ${(e as Error).message}`);
    process.exit(1);
  }
}
