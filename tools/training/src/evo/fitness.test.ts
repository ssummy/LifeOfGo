import { describe, expect, it } from 'vitest';
import { deriveSeed } from '@go-life/learned';
import { defaultEvoConfig } from './config';
import { computeFitness, playEvoGame } from './fitness';
import { createEvoPool } from './pool';
import { buildSchedule } from './schedule';
import { bobPrior, initialPopulation } from './operators';

const small = { ...defaultEvoConfig(), seed: 5, populationSize: 6, featureCount: 20, tournamentRounds: 2, anchorGames: 2, maxTurns: 12 };
const gameCfg = { maxTurns: 12, featureCount: 20, maxCandidates: 30, game: { size: 9 as const } };

describe('buildSchedule', () => {
  it('is pure and has the expected shape', () => {
    const a = buildSchedule(small, 3);
    expect(buildSchedule(small, 3)).toEqual(a);
    expect(a.length).toBe(2 * (6 / 2) + 6 * 2);
    a.forEach((s, i) => {
      expect(s.index).toBe(i);
      expect(s.seed).toBe(deriveSeed(5, 3, i));
    });
    // each round pairs every individual exactly once
    for (let r = 0; r < 2; r++) {
      const ids = a.slice(r * 3, r * 3 + 3).flatMap((s) => [s.blackId, s.whiteId]);
      expect([...ids].sort()).toEqual([0, 1, 2, 3, 4, 5]);
    }
    // anchor games alternate colors per individual
    const anchors = a.slice(6);
    expect(anchors.filter((s) => s.blackId === 'bob').length).toBe(6);
    expect(anchors.filter((s) => s.whiteId === 'bob').length).toBe(6);
    expect(buildSchedule(small, 4)).not.toEqual(a);
  });
});

describe('playEvoGame and fitness', () => {
  it('is deterministic and ends by maxTurns on an open board', () => {
    const w = bobPrior(20);
    const spec = { seed: 99 };
    const r1 = playEvoGame(spec, w, 'bob', gameCfg);
    expect(playEvoGame(spec, w, 'bob', gameCfg)).toEqual(r1);
    expect(r1.plies).toBeGreaterThan(0);
    expect(['black', 'white', 'draw']).toContain(r1.winner);
  });

  it('computes mean scores with win 1, draw 0.5, loss 0', () => {
    const specs = [
      { index: 0, blackId: 0, whiteId: 1, seed: 0 },
      { index: 1, blackId: 'bob' as const, whiteId: 0, seed: 0 },
      { index: 2, blackId: 1, whiteId: 'bob' as const, seed: 0 },
    ];
    const f = computeFitness(specs, [{ winner: 'black' }, { winner: 'draw' }, { winner: 'white' }], 3);
    expect(f).toEqual([(1 + 0.5) / 2, 0, 0]);
  });

  it('gives the same fitness with 1 and 3 workers', async () => {
    const pop = initialPopulation(small);
    const specs = buildSchedule(small, 0);
    const run = async (workers: number) => {
      const pool = createEvoPool(workers, gameCfg);
      try {
        return computeFitness(specs, await pool.play(specs, pop), small.populationSize);
      } finally {
        await pool.close();
      }
    };
    const one = await run(1);
    expect(await run(3)).toEqual(one);
    expect(one.every((x) => x >= 0 && x <= 1)).toBe(true);
  }, 120_000);
});
