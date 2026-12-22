/**
 * Node reference self-play CLI (node-reference backend).
 *
 *   node --import tsx src/selfplay/cli.ts --net <dir> --out <file> --seed <n> [--iteration 0]
 *     [--first-game 0] [--chunk-games 25] [--workers 1] [--board-size 19] [--max-turns 300]
 *     [--temp-early 1] [--temp-moves 30] [--temp-late 0.5]
 *     [--openings <library.json> --opening-share 0.5 [--opening-min-ply 1] [--opening-max-ply 1000000]]
 *
 * Plays `chunk-games` games with indexes first-game .. first-game + chunk-games - 1 and writes one sample file.
 * Exits non-zero with a message on a bad argument or a failed game.
 */
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { availableParallelism } from 'node:os';
import { writeSamples } from '@go-life/learned';
import type { Sample } from '@go-life/learned';
import { DEFAULT_SELFPLAY_TEMPS } from './game';
import { parseLibrary } from '../openings/format';
import { runSelfPlayChunk } from './pool';

export interface CliOptions {
  net: string;
  out: string;
  seed: number;
  iteration: number;
  firstGame: number;
  chunkGames: number;
  workers: number;
  boardSize: 9 | 13 | 19;
  maxTurns: number;
  tempEarly: number;
  tempMoves: number;
  tempLate: number;
  /** Opening_Library file; used only when openingShare > 0. */
  openings?: string;
  openingShare: number;
  openingMinPly: number;
  openingMaxPly: number;
}

const INT_FLAGS = new Set(['seed', 'iteration', 'first-game', 'chunk-games', 'workers', 'board-size', 'max-turns', 'temp-moves', 'opening-min-ply', 'opening-max-ply']);
const NUM_FLAGS = new Set(['temp-early', 'temp-late']);
const SHARE_FLAG = 'opening-share';
const STR_FLAGS = new Set(['net', 'out', 'openings']);

function boardSize(n: number): 9 | 13 | 19 {
  if (n !== 9 && n !== 13 && n !== 19) throw new Error('option --board-size must be 9, 13 or 19');
  return n;
}

/** Parses argv (without node and script). Throws an `Error` naming the invalid argument. */
export function parseArgs(argv: readonly string[]): CliOptions {
  const raw = new Map<string, string>();
  for (let i = 0; i < argv.length; i += 2) {
    const flag = argv[i]!;
    if (!flag.startsWith('--')) throw new Error(`unexpected argument ${flag}`);
    const name = flag.slice(2);
    if (!INT_FLAGS.has(name) && !NUM_FLAGS.has(name) && !STR_FLAGS.has(name) && name !== SHARE_FLAG) throw new Error(`unknown option ${flag}`);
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
  const num = (name: string, def: number): number => {
    const v = raw.get(name);
    if (v === undefined) return def;
    const n = Number(v);
    if (!Number.isFinite(n) || n <= 0) throw new Error(`option --${name} must be a positive number`);
    return n;
  };
  const str = (name: string): string => {
    const v = raw.get(name);
    if (!v) throw new Error(`option --${name} is required`);
    return v;
  };
  const shareRaw = raw.get(SHARE_FLAG);
  const openingShare = shareRaw === undefined ? 0 : Number(shareRaw);
  if (shareRaw !== undefined && (shareRaw.trim() === '' || !Number.isFinite(openingShare) || openingShare < 0 || openingShare > 1)) {
    throw new Error('option --opening-share must be a number from 0 to 1');
  }
  const openings = raw.get('openings');
  if (openingShare > 0 && !openings) throw new Error('option --openings is required when --opening-share is above 0');
  return {
    net: str('net'),
    out: str('out'),
    seed: int('seed', undefined, 0),
    iteration: int('iteration', 0, 0),
    firstGame: int('first-game', 0, 0),
    chunkGames: int('chunk-games', 25, 1),
    workers: int('workers', Math.max(1, availableParallelism() - 1), 1),
    boardSize: boardSize(int('board-size', 19, 2)),
    maxTurns: int('max-turns', DEFAULT_SELFPLAY_TEMPS.maxTurns, 1),
    tempEarly: num('temp-early', DEFAULT_SELFPLAY_TEMPS.tempEarly),
    tempMoves: int('temp-moves', DEFAULT_SELFPLAY_TEMPS.tempMoves, 0),
    tempLate: num('temp-late', DEFAULT_SELFPLAY_TEMPS.tempLate),
    ...(openings ? { openings } : {}),
    openingShare,
    openingMinPly: int('opening-min-ply', 1, 0),
    openingMaxPly: int('opening-max-ply', Number.MAX_SAFE_INTEGER, 0),
  };
}

/** Reads the library and returns the move lists inside the ply range. Not called when the share is 0. */
async function loadOpeningMoves(opts: CliOptions): Promise<number[][]> {
  const path = opts.openings!;
  const lib = parseLibrary(await readFile(path, 'utf8').catch((e: Error) => { throw new Error('cannot read opening library ' + path + ': ' + e.message); }));
  if (lib.header.boardSize !== opts.boardSize) {
    throw new Error('opening library ' + path + ' is for board size ' + lib.header.boardSize + ', not ' + opts.boardSize);
  }
  const moves = lib.positions.filter((p) => p.ply >= opts.openingMinPly && p.ply <= opts.openingMaxPly).map((p) => p.moves);
  if (moves.length === 0) throw new Error('opening library ' + path + ' has no position in the ply range');
  return moves;
}

/** Plays the chunk and writes the sample file. Returns the number of samples written. */
export async function runCli(opts: CliOptions): Promise<number> {
  const openings = opts.openingShare > 0 && opts.openings ? { share: opts.openingShare, moves: await loadOpeningMoves(opts) } : undefined;
  const games = await runSelfPlayChunk({
    netDir: opts.net,
    masterSeed: opts.seed,
    iteration: opts.iteration,
    firstGame: opts.firstGame,
    games: opts.chunkGames,
    workers: opts.workers,
    config: {
      game: { size: opts.boardSize },
      maxTurns: opts.maxTurns,
      tempEarly: opts.tempEarly,
      tempMoves: opts.tempMoves,
      tempLate: opts.tempLate,
      ...(openings ? { openings } : {}),
    },
  });
  const samples: Sample[] = games.flatMap((g) => g.samples);
  const bytes = writeSamples(opts.boardSize, samples);
  await mkdir(dirname(opts.out), { recursive: true });
  await writeFile(opts.out, bytes);
  return samples.length;
}

const isMain = process.argv[1] !== undefined && fileURLToPath(import.meta.url) === process.argv[1];
if (isMain) {
  try {
    const n = await runCli(parseArgs(process.argv.slice(2)));
    console.log(JSON.stringify({ samples: n }));
  } catch (e) {
    console.error(`selfplay: ${(e as Error).message}`);
    process.exit(1);
  }
}
