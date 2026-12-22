import { describe, expect, it } from 'vitest';
import { applyAction, newGame } from '@go-life/engine';
import { buildPolicyValueModel, makeFixtureNetwork, readSamples, writeSamples } from '@go-life/learned';
import type { PolicyValueManifest } from '@go-life/learned';
import { chooseOpening } from '../openings/choose';
import { playGame } from './game';
import type { SelfPlayConfig } from './game';

const net = makeFixtureNetwork({ blocks: 1, channels: 4, seed: 7 });
const manifest: PolicyValueManifest = {
  formatVersion: 1,
  kind: 'policy-value',
  player: 'rl-bot',
  supportedSizes: [9, 13, 19],
  weightsFile: 'weights.bin',
  weightBytes: 0,
  sha256: '0'.repeat(64),
  sizeCapBytes: 1024 * 1024,
  seed: 1,
  trainedAt: '2024-01-01T00:00:00.000Z',
  progress: { unit: 'iteration', count: 0, trainingSeconds: 0 },
  experimental: true,
  encodingVersion: 'enc-v1',
  layers: net.layers,
  policy: { passMinTurn: 20 },
};
const model = buildPolicyValueModel(manifest, net.weights);
const cfg: SelfPlayConfig = {
  game: { size: 9 },
  maxTurns: 40,
  tempEarly: 1,
  tempMoves: 10,
  tempLate: 0.5,
  manifest,
};

describe('playGame', () => {
  it('is deterministic and records consistent samples', () => {
    const a = playGame(5, 1, 2, model, cfg);
    const b = playGame(5, 1, 2, model, cfg);
    expect(writeSamples(9, a.samples)).toEqual(writeSamples(9, b.samples));
    expect(a.samples.length).toBeGreaterThan(0);
    expect(readSamples(writeSamples(9, a.samples)).samples).toHaveLength(a.plies);
    a.samples.forEach((s, i) => {
      expect(s.temperature).toBe(i < 10 ? 1 : 0.5);
      expect([-1, 0, 1]).toContain(s.reward);
      expect(s.action).toBeGreaterThanOrEqual(0);
      expect(s.action).toBeLessThanOrEqual(81);
    });
  });

  it('differs between game indexes and stops at maxTurns', () => {
    const a = playGame(5, 1, 0, model, cfg);
    const b = playGame(5, 1, 1, model, cfg);
    expect(writeSamples(9, a.samples)).not.toEqual(writeSamples(9, b.samples));
    if (a.truncated) expect(a.plies).toBeLessThanOrEqual(40);
  });

  it('gives opposite rewards to the two sides and never resigns', () => {
    const g = playGame(9, 0, 0, model, cfg);
    // Alternating movers: consecutive samples have opposite rewards unless draw.
    for (let i = 1; i < g.samples.length; i++) {
      expect(g.samples[i]!.reward).toBe(-g.samples[i - 1]!.reward);
    }
    // Replaying the actions through the Engine is always accepted.
    let s = newGame(cfg.game);
    for (const smp of g.samples) {
      const r = applyAction(s, smp.action === 81 ? { type: 'pass' } : { type: 'place', point: smp.action });
      expect(r.ok).toBe(true);
      if (r.ok) s = r.state;
    }
  });
});

describe('playGame with openings', () => {
  // A short legal opening on 9x9: Black and White alternate on separate points (ply 4, Black to move).
  const moves = [[10, 70, 12, 68]];
  const base = { ...cfg, maxTurns: 40 };

  it('is unchanged when the share is 0 or no provider is given', () => {
    const plain = writeSamples(9, playGame(5, 1, 2, model, base).samples);
    const zero = writeSamples(9, playGame(5, 1, 2, model, { ...base, openings: { share: 0, moves } }).samples);
    const none = writeSamples(9, playGame(5, 1, 2, model, { ...base, openings: { share: 1, moves: [] } }).samples);
    expect(zero).toEqual(plain);
    expect(none).toEqual(plain);
  });

  it('records only network plies, counts the temperature in them and the turn number with the opening', () => {
    const g = playGame(5, 1, 2, model, { ...base, openings: { share: 1, moves } });
    expect(chooseOpening(5, 1, 2, 1, 1)).toBe(0);
    expect(g.plies).toBeLessThanOrEqual(base.maxTurns - moves[0]!.length);
    g.samples.forEach((s, i) => expect(s.temperature).toBe(i < 10 ? 1 : 0.5));
    // The recorded actions continue the opening and are all accepted by the Engine.
    let s = newGame(base.game);
    for (const m of moves[0]!) {
      const r = applyAction(s, { type: 'place', point: m });
      if (r.ok) s = r.state;
    }
    for (const smp of g.samples) {
      const r = applyAction(s, smp.action === 81 ? { type: 'pass' } : { type: 'place', point: smp.action });
      expect(r.ok).toBe(true);
      if (r.ok) s = r.state;
    }
  });
});
