import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { exportArtifact, fsSource, makeFixtureNetwork, makeFixtureWeights } from '@go-life/learned';
import { createAgent, parseAgentSpec, uctSpec } from './agents';
import { outcomeFor, playMatchGame } from './match';
import { createArenaPool, matchupTasks, runMatchup } from './pool';

let dir: string;
beforeAll(async () => {
  dir = await mkdtemp(join(tmpdir(), 'gl-arena-'));
  const net = makeFixtureNetwork({ blocks: 1, channels: 4, seed: 3 });
  await exportArtifact(fsSource(join(dir, 'rl-bot')), {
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
  await exportArtifact(fsSource(join(dir, 'evo-bot')), {
    weights: makeFixtureWeights({ L: 20, seed: 5 }),
    manifest: {
      kind: 'heuristic-weights',
      player: 'evo-bot',
      supportedSizes: [9, 13, 19],
      seed: 1,
      trainedAt: '2024-01-01T00:00:00.000Z',
      progress: { unit: 'generation', count: 0, trainingSeconds: 0 },
      featureSetVersion: 'feat-v1/20',
      weightCount: 20,
      search: { radius: 2, maxCandidates: 20 },
    },
  });
});
afterAll(async () => {
  await rm(dir, { recursive: true, force: true });
});

const MATCH = { maxTurns: 14, game: { size: 9 as const } };

describe('agent specs', () => {
  it('parses names and UCT budgets', () => {
    expect(parseAgentSpec('uct-mcts')).toEqual({ kind: 'uct-mcts', budgetMs: 3000 });
    expect(parseAgentSpec(uctSpec(20))).toEqual({ kind: 'uct-mcts', budgetMs: 20 });
    expect(parseAgentSpec('rl-bot')).toEqual({ kind: 'rl-bot' });
    expect(() => parseAgentSpec('uct-mcts@0')).toThrow();
    expect(() => parseAgentSpec('nobody')).toThrow();
  });

  it('loads learned agents through the shared loader and fails on a missing artifact', async () => {
    const rl = await createAgent('rl-bot', { modelsDir: dir });
    const evo = await createAgent('evo-bot', { modelsDir: dir });
    expect(typeof rl).toBe('function');
    expect(typeof evo).toBe('function');
    await expect(createAgent('rl-bot', { modelsDir: join(dir, 'missing') })).rejects.toThrow(/cannot load rl-bot/);
  });
});

describe('arena games', () => {
  it('the same seed gives the same game, and maxTurns truncates', async () => {
    const bob = await createAgent('do-better-bob');
    const pro = await createAgent('proliferator');
    const a = playMatchGame(bob, pro, 11, MATCH);
    const b = playMatchGame(bob, pro, 11, MATCH);
    expect(b).toEqual(a);
    expect(a.truncated).toBe(true);
    expect(a.plies).toBe(MATCH.maxTurns - 1); // turnNumber starts at 1
  });

  it('learned agents play a complete game on the Engine', async () => {
    const rl = await createAgent('rl-bot', { modelsDir: dir });
    const evo = await createAgent('evo-bot', { modelsDir: dir });
    const r = playMatchGame(rl, evo, 3, MATCH);
    expect(['black', 'white', 'draw']).toContain(r.winner);
  });

  it('maps winners to outcomes', () => {
    expect(outcomeFor('black', 'black')).toBe('win');
    expect(outcomeFor('black', 'white')).toBe('loss');
    expect(outcomeFor('draw', 'white')).toBe('draw');
  });
});

describe('arena pool', () => {
  const spec = { id: 7, learned: 'do-better-bob', opponent: 'proliferator', games: 4, seed: 42 };

  it('alternates colors and derives seeds per game', () => {
    const t = matchupTasks(spec);
    expect(t.map((x) => x.black)).toEqual(['do-better-bob', 'proliferator', 'do-better-bob', 'proliferator']);
    expect(new Set(t.map((x) => x.seed)).size).toBe(4);
  });

  it('gives equal results for 1 and 2 workers, and the same seed twice', async () => {
    const one = createArenaPool(1, MATCH);
    const two = createArenaPool(2, MATCH);
    try {
      const a = await runMatchup(one, spec);
      const b = await runMatchup(two, spec);
      const c = await runMatchup(one, spec);
      expect(b.stats).toEqual(a.stats);
      expect(c.stats).toEqual(a.stats);
      expect(a.plies).toEqual(b.plies);
      expect(a.stats.games).toBe(4);
      expect(a.truncated).toBe(4);
    } finally {
      await one.close();
      await two.close();
    }
  }, 60_000);

  it('retries a failed game once, then rejects', async () => {
    const pool = createArenaPool(1, MATCH, { modelsDir: join(dir, 'missing') });
    try {
      await expect(pool.play([{ seed: 1, black: 'rl-bot', white: 'do-better-bob' }])).rejects.toThrow(/failed twice/);
    } finally {
      await pool.close();
    }
  }, 60_000);
});
