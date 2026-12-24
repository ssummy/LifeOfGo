/**
 * Warm start game generator (Requirement 28).
 *
 *   node --import tsx src/warmstart/cli.ts --evo <dir> --out <file> --seed <n> [--first-game 0] [--games 200]
 *     [--board-size 19] [--max-turns 300] [--explore 0.1]
 *
 * Loads the Evo Bot artifact in `--evo` through the shared loader (all load checks apply), plays `games`
 * Evo-versus-Evo games with indexes first-game .. first-game + games - 1 and writes one sample file (see `games.ts`
 * for the meaning of the fields). Exits non-zero with a message on a bad argument, an invalid artifact or a failed game.
 */
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { SIZE_CAP_BYTES, fsSource, loadArtifact, writeSamples } from '@go-life/learned';
import type { HeuristicManifest, Sample } from '@go-life/learned';
import { playWarmGame } from './games';

export interface WarmCliOptions {
  evo: string;
  out: string;
  seed: number;
  firstGame: number;
  games: number;
  boardSize: 9 | 13 | 19;
  maxTurns: number;
  explore: number;
}

const INT_FLAGS = new Set(['seed', 'first-game', 'games', 'board-size', 'max-turns']);
const STR_FLAGS = new Set(['evo', 'out']);

export function parseArgs(argv: readonly string[]): WarmCliOptions {
  const raw = new Map<string, string>();
  for (let i = 0; i < argv.length; i += 2) {
    const flag = argv[i]!;
    if (!flag.startsWith('--')) throw new Error(`unexpected argument ${flag}`);
    const name = flag.slice(2);
    if (!INT_FLAGS.has(name) && !STR_FLAGS.has(name) && name !== 'explore') throw new Error(`unknown option ${flag}`);
    const value = argv[i + 1];
    if (value === undefined) throw new Error(`option ${flag} needs a value`);
    raw.set(name, value);
  }
  const int = (name: string, def: number | undefined, min: number): number => {
    const v = raw.get(name);
    if (v === undefined) {
      if (def === undefined) throw new Error(`option --${name} is required`);
      return def;
    }
    const n = Number(v);
    if (!/^-?\d+$/.test(v) || !Number.isSafeInteger(n) || n < min) throw new Error(`option --${name} must be an integer >= ${min}`);
    return n;
  };
  const str = (name: string): string => {
    const v = raw.get(name);
    if (!v) throw new Error(`option --${name} is required`);
    return v;
  };
  const exploreRaw = raw.get('explore');
  const explore = exploreRaw === undefined ? 0.1 : Number(exploreRaw);
  if (exploreRaw !== undefined && (exploreRaw.trim() === '' || !Number.isFinite(explore) || explore < 0 || explore > 1)) {
    throw new Error('option --explore must be a number from 0 to 1');
  }
  const size = int('board-size', 19, 2);
  if (size !== 9 && size !== 13 && size !== 19) throw new Error('option --board-size must be 9, 13 or 19');
  return {
    evo: str('evo'),
    out: str('out'),
    seed: int('seed', undefined, 0),
    firstGame: int('first-game', 0, 0),
    games: int('games', 200, 1),
    boardSize: size,
    maxTurns: int('max-turns', 300, 1),
    explore,
  };
}

/** Plays the games and writes the sample file. Returns the number of samples written. */
export async function runCli(opts: WarmCliOptions): Promise<number> {
  const res = await loadArtifact(fsSource(opts.evo), {
    player: 'evo-bot',
    kind: 'heuristic-weights',
    sizeCapBytes: SIZE_CAP_BYTES['evo-bot'],
  });
  if (!res.ok) throw new Error(`cannot load the Evo Bot artifact from ${opts.evo}: ${res.reason} (${res.detail})`);
  const manifest = res.model.manifest as HeuristicManifest;
  if (!manifest.supportedSizes.includes(opts.boardSize)) {
    throw new Error(`the Evo Bot artifact in ${opts.evo} does not support board size ${opts.boardSize}`);
  }
  const samples: Sample[] = [];
  for (let g = opts.firstGame; g < opts.firstGame + opts.games; g++) {
    const game = playWarmGame(opts.seed, g, res.model.weights, manifest, {
      boardSize: opts.boardSize,
      maxTurns: opts.maxTurns,
      explore: opts.explore,
    });
    for (const s of game.samples) samples.push(s);
  }
  await mkdir(dirname(opts.out), { recursive: true });
  await writeFile(opts.out, writeSamples(opts.boardSize, samples));
  return samples.length;
}

const isMain = process.argv[1] !== undefined && fileURLToPath(import.meta.url) === process.argv[1];
if (isMain) {
  try {
    const n = await runCli(parseArgs(process.argv.slice(2)));
    console.log(JSON.stringify({ samples: n }));
  } catch (e) {
    console.error(`warmstart: ${(e as Error).message}`);
    process.exit(1);
  }
}
