import { beforeEach, describe, expect, it, vi } from 'vitest';
import { applyAction, newGame } from '@go-life/engine';
import {
  exportArtifact,
  makeFixtureAfterstateNetwork,
  makeFixtureNetwork,
  memorySource,
  type ArtifactSource,
} from '@go-life/learned';
import { createRng } from '../search';
import { learnedAction } from './learnedAction';
import { ModelRegistry } from './modelRegistry';

// Wrap the two choosers so the test can see which one the client picked, and still run the real code.
vi.mock('@go-life/learned', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@go-life/learned')>();
  return {
    ...actual,
    chooseLookaheadMove: vi.fn(actual.chooseLookaheadMove),
    chooseRlMove: vi.fn(actual.chooseRlMove),
  };
});
import * as learned from '@go-life/learned';

/** A policy-value rl-bot artifact, the kind the first RL Bot release shipped. */
async function policySource(): Promise<ArtifactSource> {
  const net = makeFixtureNetwork({ blocks: 1, channels: 8, seed: 3 });
  const src = memorySource();
  await exportArtifact(src, {
    manifest: {
      kind: 'policy-value',
      player: 'rl-bot',
      supportedSizes: [19],
      seed: 1,
      trainedAt: '2024-01-01T00:00:00.000Z',
      progress: { unit: 'iteration', count: 1, trainingSeconds: 1 },
      encodingVersion: 'enc-v1',
      layers: net.layers,
      policy: { passMinTurn: 60 },
    },
    weights: net.weights,
  });
  return src;
}

async function afterstateSource(): Promise<ArtifactSource> {
  const net = makeFixtureAfterstateNetwork({ blocks: 1, channels: 8, seed: 4 });
  const src = memorySource();
  await exportArtifact(src, {
    manifest: {
      kind: 'afterstate-value',
      player: 'rl-bot',
      supportedSizes: [9, 19],
      seed: 1,
      trainedAt: '2024-01-01T00:00:00.000Z',
      progress: { unit: 'iteration', count: 1, trainingSeconds: 1 },
      encodingVersion: 'enc-v1',
      layers: net.layers,
      search: { radius: 2, maxCandidates: 32 },
      policy: { passMinTurn: 60 },
      valuePerspective: 'to-move-negated',
    },
    weights: net.weights,
  });
  return src;
}

function midGame(size: 9 | 19 = 9) {
  const c = (size * size - 1) / 2;
  let s = newGame({ size });
  for (const p of [c, c + 1, c - size, c + size, c - size - 1]) {
    const r = applyAction(s, { type: 'place', point: p });
    if (r.ok) s = r.state;
  }
  return s;
}

describe('learnedAction routing for the RL Bot', () => {
  beforeEach(() => {
    vi.mocked(learned.chooseLookaheadMove).mockClear();
    vi.mocked(learned.chooseRlMove).mockClear();
  });

  it('routes an afterstate-value model to the lookahead chooser and plays a legal move', async () => {
    const src = await afterstateSource();
    const registry = new ModelRegistry(() => src);
    const status = await registry.ensure('rl-bot');
    expect(status.state === 'ready' && status.model.manifest.kind).toBe('afterstate-value');

    const state = midGame();
    const res = learnedAction('rl-bot', state, 5, registry, { createRng });
    expect(learned.chooseLookaheadMove).toHaveBeenCalledTimes(1);
    expect(learned.chooseRlMove).not.toHaveBeenCalled();
    expect(res.fallback).toBeUndefined();
    expect(applyAction(state, res.action).ok).toBe(true);
  });

  it('keeps routing a policy-value rl-bot to the policy chooser', async () => {
    const src = await policySource();
    const registry = new ModelRegistry(() => src);
    const status = await registry.ensure('rl-bot');
    expect(status.state === 'ready' && status.model.manifest.kind).toBe('policy-value');

    const state = midGame(19);
    const res = learnedAction('rl-bot', state, 5, registry, { createRng });
    expect(learned.chooseRlMove).toHaveBeenCalledTimes(1);
    expect(learned.chooseLookaheadMove).not.toHaveBeenCalled();
    expect(res.fallback).toBeUndefined();
    expect(applyAction(state, res.action).ok).toBe(true);
  });

  it('falls back to Bob when the afterstate-value artifact is corrupt', async () => {
    const src = await afterstateSource();
    const bad = new Uint8Array(await src.readBytes('weights.bin'));
    bad[0] = bad[0]! ^ 0xff;
    const corrupt: ArtifactSource = { readText: (n) => src.readText(n), readBytes: async (n) => (n === 'weights.bin' ? bad : src.readBytes(n)) };
    const registry = new ModelRegistry(() => corrupt);
    await registry.ensure('rl-bot');
    const res = learnedAction('rl-bot', midGame(), 5, registry, { createRng });
    expect(res.fallback?.reason).toBe('checksum');
    expect(learned.chooseLookaheadMove).not.toHaveBeenCalled();
  });
});
