/**
 * Evolution_Trainer CLI.
 *
 *   node --import tsx src/evo/cli.ts [--config file.json] [--resume] [--out <dir>] [--<field> <value>]...
 *
 * Every EvoConfig field is accepted in kebab-case (for example `--population-size 64`). Flags override
 * the config file, which overrides the defaults. Exits non-zero with a message on an invalid
 * configuration or checkpoint.
 */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { EvoCheckpointError } from './checkpoint';
import { EvoConfigError, defaultEvoConfig, validateEvoConfig } from './config';
import type { EvoConfig } from './config';
import { evolve, timedSample } from './evolve';

export interface CliArgs {
  config: EvoConfig;
  resume: boolean;
  out?: string;
}

const kebabToCamel = (s: string): string => s.replace(/-([a-z])/g, (_, c: string) => c.toUpperCase());

/** Parses argv (without node and script). Throws `EvoConfigError` or `Error` naming the problem. */
export function parseArgs(argv: readonly string[]): CliArgs {
  const defaults = defaultEvoConfig() as unknown as Record<string, unknown>;
  const overrides: Record<string, unknown> = {};
  let file: Record<string, unknown> = {};
  let resume = false;
  let out: string | undefined;
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i]!;
    if (!flag.startsWith('--')) throw new Error(`unexpected argument ${flag}`);
    const name = flag.slice(2);
    if (name === 'resume') {
      resume = true;
      continue;
    }
    const value = argv[++i];
    if (value === undefined) throw new Error(`option ${flag} needs a value`);
    if (name === 'out') {
      out = value;
    } else if (name === 'config') {
      try {
        file = JSON.parse(readFileSync(value, 'utf8')) as Record<string, unknown>;
      } catch (e) {
        throw new EvoConfigError('config', `cannot read ${value}: ${(e as Error).message}`);
      }
    } else {
      const key = kebabToCamel(name);
      if (!(key in defaults)) throw new EvoConfigError(key, 'unknown field');
      overrides[key] = typeof defaults[key] === 'number' ? Number(value) : value;
    }
  }
  return { config: validateEvoConfig({ ...file, ...overrides }), resume, ...(out ? { out } : {}) };
}

export async function main(argv: readonly string[]): Promise<void> {
  const args = parseArgs(argv);
  const { config } = args;
  console.log(JSON.stringify({ event: 'config', seed: config.seed, config }));

  const sample = timedSample(config);
  console.log(
    JSON.stringify({
      event: 'timed-sample',
      gamesPerGeneration: sample.gamesPerGeneration,
      estimatedSecondsPerGeneration: Math.round(sample.estimatedSecondsPerGeneration * 10) / 10,
    }),
  );

  const result = await evolve({
    config,
    resume: args.resume,
    ...(args.out ? { outDir: args.out } : {}),
    onLog: (r) => {
      if (r.event === 'generation' || r.event === 'export') console.log(JSON.stringify(r));
    },
  });
  console.log(
    JSON.stringify({ event: 'done', stoppedBy: result.stoppedBy, generation: result.generation, sha256: result.manifest.sha256, outDir: result.outDir }),
  );
}

const isMain = process.argv[1] !== undefined && fileURLToPath(import.meta.url) === process.argv[1];
if (isMain) {
  main(process.argv.slice(2)).then(
    () => process.exit(0),
    (e: unknown) => {
      const known = e instanceof EvoConfigError || e instanceof EvoCheckpointError;
      console.error(`evo: ${known ? (e as Error).message : ((e as Error).stack ?? String(e))}`);
      process.exit(1);
    },
  );
}
