import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { exportArtifact, fsSource, makeFixtureAfterstateNetwork, parseManifest } from '@go-life/learned';
import { createAgent } from './agents';
import { finalizeManifest } from './finalize';
import { measureAgentLatency } from './latency';
import { playMatchGame } from './match';
import { newGame } from '@go-life/engine';

let dir: string;
beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'gl-lookahead-'));
  const net = makeFixtureAfterstateNetwork({ blocks: 1, channels: 4, hidden: 8, seed: 3 });
  await exportArtifact(fsSource(join(dir, 'rl-bot')), {
    weights: net.weights,
    manifest: {
      kind: 'afterstate-value',
      player: 'rl-bot',
      supportedSizes: [9, 13, 19],
      seed: 1,
      trainedAt: '2024-01-01T00:00:00.000Z',
      progress: { unit: 'iteration', count: 0, trainingSeconds: 0 },
      encodingVersion: 'enc-v1',
      layers: net.layers,
      search: { radius: 2, maxCandidates: 8 },
      policy: { passMinTurn: 10 },
      valuePerspective: 'to-move-negated',
    },
  });
});
afterAll(async () => {
  await rm(dir, { recursive: true, force: true });
});

describe('afterstate-value kind in the Arena', () => {
  it('builds a lookahead agent that plays a game, and is measured and finalized', async () => {
    const agent = await createAgent('rl-bot', { modelsDir: dir });
    const r = playMatchGame(agent, agent, 3, { maxTurns: 10, game: { size: 9 as const } });
    expect(r).toBeDefined();
    const lat = measureAgentLatency('rl-bot', agent, [{ phase: 'early', state: newGame({ size: 9 }) }], {
      budgetMs: 100,
      repetitions: 2,
    });
    expect(lat.samples).toBe(2);
    const m = await finalizeManifest(join(dir, 'rl-bot'), null);
    expect(m.kind).toBe('afterstate-value');
    expect(m.experimental).toBe(true);
    const text = await fsSource(join(dir, 'rl-bot')).readText('manifest.json');
    expect(parseManifest(text).ok).toBe(true);
  });
});
