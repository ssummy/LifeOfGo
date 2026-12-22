import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { exportArtifact, fsSource, makeFixtureNetwork, readSamples, writeSamples } from '@go-life/learned';
import { parseArgs, runCli } from './cli';
import { runSelfPlayChunk } from './pool';

let dir: string;
let netDir: string;

beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'gl-selfplay-'));
  netDir = join(dir, 'net');
  const net = makeFixtureNetwork({ blocks: 1, channels: 4, seed: 3 });
  await exportArtifact(fsSource(netDir), {
    weights: net.weights,
    manifest: {
      kind: 'policy-value',
      player: 'rl-bot',
      supportedSizes: [9, 13, 19],
      seed: 1,
      trainedAt: '2024-01-01T00:00:00.000Z',
      progress: { unit: 'iteration', count: 0, trainingSeconds: 0 },
      encodingVersion: 'enc-v1',
      layers: net.layers,
      policy: { passMinTurn: 20 },
    },
  });
});

afterAll(async () => {
  await rm(dir, { recursive: true, force: true });
});

const config = { game: { size: 9 as const }, maxTurns: 30, tempEarly: 1, tempMoves: 8, tempLate: 0.5 };
const run = (workers: number, games = 4) =>
  runSelfPlayChunk({ netDir, masterSeed: 11, iteration: 2, firstGame: 5, games, workers, config });

describe('self-play pool', () => {
  it('gives byte-equal sample files with 1 and 3 workers', async () => {
    const one = await run(1);
    const three = await run(3);
    const bytes = (gs: typeof one) => writeSamples(9, gs.flatMap((g) => g.samples));
    expect(one.length).toBe(4);
    expect(bytes(three)).toEqual(bytes(one));
  }, 60_000);

  it('rejects a missing net with a readable error', async () => {
    await expect(
      runSelfPlayChunk({ netDir: join(dir, 'missing'), masterSeed: 1, iteration: 0, firstGame: 0, games: 1, workers: 1, config }),
    ).rejects.toThrow(/cannot load net/);
  }, 60_000);
});

describe('self-play CLI', () => {
  it('parses arguments and rejects bad ones', () => {
    const o = parseArgs(['--net', 'a', '--out', 'b', '--seed', '3', '--workers', '2']);
    expect(o).toMatchObject({ net: 'a', out: 'b', seed: 3, workers: 2, chunkGames: 25, boardSize: 19 });
    expect(() => parseArgs(['--out', 'b', '--seed', '3'])).toThrow(/--net/);
    expect(() => parseArgs(['--net', 'a', '--out', 'b', '--seed', 'x'])).toThrow(/--seed/);
    expect(() => parseArgs(['--bogus', '1'])).toThrow(/unknown option/);
  });

  it('writes a readable sample file for a chunk', async () => {
    const out = join(dir, 'out', 'chunk.bin');
    const n = await runCli(
      parseArgs(['--net', netDir, '--out', out, '--seed', '11', '--iteration', '2', '--first-game', '5',
        '--chunk-games', '2', '--workers', '2', '--board-size', '9', '--max-turns', '30']),
    );
    const { header, samples } = readSamples(new Uint8Array(await readFile(out)));
    expect(samples.length).toBe(n);
    expect(header.boardSize).toBe(9);
    expect(n).toBeGreaterThan(0);
  }, 60_000);
});
