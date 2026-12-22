import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import fc from 'fast-check';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { exportArtifact, fsSource, makeFixtureWeights, parseManifest } from '@go-life/learned';
import { createArenaPool, matchupTasks, runMatchup } from './pool';
import type { MatchupResult } from './pool';
import { BARS, barFor, meetsMin, meetsTarget } from './bars';
import type { LearnedId } from './bars';
import { DEFAULT_GAMES, matchupPlan, parseArenaArgs } from './cli';
import { REQUIRED_OPPONENTS, experimentalFromReport, finalizeManifest } from './finalize';
import type { PlayerLatency } from './latency';
import { buildReport, parseReport, renderMarkdown, serializeReport } from './report';
import type { EvalReport } from './report';
import { matchStats } from './stats';

const MACHINE = { cpu: 'test', logicalCores: 1, node: 'v0', os: 'test' };
const SHA = 'a'.repeat(64);

function latency(p95Ms: number, budgetMs = 100): PlayerLatency {
  const s = { samples: 1, medianMs: p95Ms, p95Ms };
  return { player: 'evo-bot', ...s, budgetMs, overBudget: p95Ms > budgetMs, byPhase: { early: s, middle: s, late: s } };
}

function matchup(opponent: string, winRate: number): MatchupResult {
  const games = 100;
  const wins = Math.round(winRate * games);
  return {
    spec: { id: 0, learned: 'evo-bot', opponent, games, seed: 1 },
    stats: matchStats({ wins, losses: games - wins, draws: 0 }),
    plies: [],
    truncated: 0,
    wallClockSeconds: 1,
  };
}

function report(player: LearnedId, rates: Record<string, number>, lat: PlayerLatency | null = latency(10), sha = SHA): EvalReport {
  return buildReport({
    player,
    modelSha256: sha,
    progress: { unit: 'generation', count: 3, trainingSeconds: 9 },
    referenceMachine: MACHINE,
    board: { size: 19, maxTurns: 300 },
    seed: 1,
    latency: lat,
    matchups: Object.entries(rates).map(([o, r]) => matchup(o === 'uct-mcts' ? 'uct-mcts@3000' : o, r)),
  });
}

const PASSING = { 'uct-mcts': 0.5, 'do-better-bob': 0.6, proliferator: 0.6 };

describe('bars and experimental flag (Property 25)', () => {
  it('meetsMin and meetsTarget are inclusive comparisons', () => {
    fc.assert(
      fc.property(fc.double({ min: 0, max: 1, noNaN: true }), fc.double({ min: 0, max: 1, noNaN: true }), (rate, min) => {
        const bar = { min, target: Math.min(1, min + 0.1) };
        expect(meetsMin(rate, bar)).toBe(rate >= bar.min);
        expect(meetsTarget(rate, bar)).toBe(rate >= bar.target);
      }),
    );
  });

  it('experimentalFromReport is false iff checksum, bars and latency all pass', () => {
    const rate = fc.double({ min: 0, max: 1, noNaN: true });
    fc.assert(
      fc.property(
        fc.constantFrom<LearnedId>('rl-bot', 'evo-bot'),
        rate, rate, rate,
        fc.double({ min: 0, max: 300, noNaN: true }),
        fc.boolean(),
        (player, uct, bob, pro, p95, sameSha) => {
          const r = report(player, { 'uct-mcts': uct, 'do-better-bob': bob, proliferator: pro }, latency(p95));
          const expected =
            !(
              sameSha &&
              p95 <= 100 &&
              r.matchups.every((m) => m.meetsMin === true)
            );
          // The rounding to whole wins in `matchup` is part of the stored rate, so compare to the stored bars directly.
          const stored = r.matchups.every((m) => m.winRate >= barFor(player, m.opponentId)!.min);
          expect(stored).toBe(r.matchups.every((m) => m.meetsMin === true));
          expect(experimentalFromReport(r, { sha256: sameSha ? SHA : 'b'.repeat(64) })).toBe(expected);
        },
      ),
    );
  });

  it('is true without a report, without latency, or with a missing required matchup', () => {
    expect(experimentalFromReport(null, { sha256: SHA })).toBe(true);
    expect(experimentalFromReport(report('evo-bot', PASSING), { sha256: SHA })).toBe(false);
    expect(experimentalFromReport(report('evo-bot', PASSING, null), { sha256: SHA })).toBe(true);
    expect(experimentalFromReport(report('evo-bot', PASSING, latency(150)), { sha256: SHA })).toBe(true);
    expect(experimentalFromReport(report('evo-bot', { 'uct-mcts': 0.5, 'do-better-bob': 0.6 }), { sha256: SHA })).toBe(true);
    expect(experimentalFromReport(report('evo-bot', { ...PASSING, 'uct-mcts': 0.05 }), { sha256: SHA })).toBe(true);
  });

  it('ignores the matchup against the other learned player', () => {
    expect(experimentalFromReport(report('rl-bot', { ...PASSING, 'evo-bot': 0 }), { sha256: SHA })).toBe(false);
    expect(REQUIRED_OPPONENTS).toEqual(['uct-mcts', 'do-better-bob', 'proliferator']);
    expect(BARS['rl-bot']['uct-mcts'].min).toBe(0.25);
  });
});

describe('report', () => {
  it('round trips through JSON and renders Markdown with the missed matchups and the UCT budget', () => {
    const r = report('evo-bot', { ...PASSING, proliferator: 0.1 });
    expect(parseReport(serializeReport(r))).toEqual(r);
    expect(r.missed.map((m) => m.opponent)).toEqual(['proliferator']);
    expect(r.matchups[0]!.uctBudgetMs).toBe(3000);
    const md = renderMarkdown(r);
    expect(md).toContain(SHA);
    expect(md).toContain('3000 ms');
    expect(md).toContain('Missed minimum bars');
  });

  it('rejects malformed reports', () => {
    expect(() => parseReport('{')).toThrow();
    expect(() => parseReport('{"formatVersion":2}')).toThrow(/formatVersion/);
  });
});

describe('arena plan and options', () => {
  it('lists the matchups with the default game counts', () => {
    const o = { games: { ...DEFAULT_GAMES }, seed: 1, uctBudgetMs: 3000 };
    const rl = matchupPlan('rl-bot', o).map((m) => [m.opponent, m.games]);
    expect(rl).toEqual([['uct-mcts@3000', 50], ['do-better-bob', 100], ['proliferator', 100], ['evo-bot', 100]]);
    expect(matchupPlan('evo-bot', o)).toHaveLength(3);
  });

  it('parses options and rejects bad ones', () => {
    const o = parseArenaArgs(['--player', 'evo-bot', '--games-uct', '4', '--uct-budget', '20', '--board-size', '9']);
    expect(o.players).toEqual(['evo-bot']);
    expect(o.games.uct).toBe(4);
    expect(o.uctBudgetMs).toBe(20);
    expect(() => parseArenaArgs(['--board-size', '10'])).toThrow();
    expect(() => parseArenaArgs(['--nope', '1'])).toThrow();
  });
});

describe('arena runs and finalize', () => {
  let dir: string;
  beforeAll(async () => {
    dir = await mkdtemp(join(tmpdir(), 'gl-report-'));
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

  it('gives equal results for Bob versus Proliferator with the same seed, and records the UCT budget', async () => {
    const match = { maxTurns: 20, game: { size: 9 as const } };
    const pool = createArenaPool(2, match, { modelsDir: dir });
    try {
      const spec = { id: 1, learned: 'do-better-bob', opponent: 'proliferator', games: 4, seed: 7 };
      const a = await runMatchup(pool, spec);
      const b = await runMatchup(pool, spec);
      expect(b.stats).toEqual(a.stats);
      expect(b.plies).toEqual(a.plies);
      expect(matchupTasks(spec)).toHaveLength(4);
      const uct = await runMatchup(pool, { id: 0, learned: 'do-better-bob', opponent: 'uct-mcts@20', games: 2, seed: 7 });
      const row = buildReport({
        player: 'evo-bot',
        modelSha256: SHA,
        progress: { unit: 'generation', count: 0, trainingSeconds: 0 },
        referenceMachine: MACHINE,
        board: { size: 9, maxTurns: 20 },
        seed: 7,
        latency: null,
        matchups: [uct],
      }).matchups[0]!;
      expect(row.uctBudgetMs).toBe(20);
    } finally {
      await pool.close();
    }
  }, 60_000);

  it('rewrites only the experimental field of the manifest', async () => {
    const file = join(dir, 'evo-bot', 'manifest.json');
    const before = parseManifest(await readFile(file, 'utf8'));
    if (!before.ok) throw new Error('fixture manifest must parse');
    expect(before.manifest.experimental).toBe(true);
    const good = report('evo-bot', PASSING, latency(10), before.manifest.sha256);
    const after = await finalizeManifest(join(dir, 'evo-bot'), good);
    expect(after).toEqual({ ...before.manifest, experimental: false });
    const reread = parseManifest(await readFile(file, 'utf8'));
    expect(reread.ok && reread.manifest).toEqual({ ...before.manifest, experimental: false });
    const none = await finalizeManifest(join(dir, 'evo-bot'), null);
    expect(none.experimental).toBe(true);
  });
});
