import { describe, expect, it } from 'vitest';
import { SIZE_CAP_BYTES } from '../constants';
import { makeFixtureNetwork, makeFixtureWeights } from '../fixtures';
import { exportArtifact } from './exporter';
import { loadArtifact } from './loader';
import { memorySource } from './source';

const rlExpect = { player: 'rl-bot', kind: 'policy-value', sizeCapBytes: SIZE_CAP_BYTES['rl-bot'] } as const;
const evoExpect = { player: 'evo-bot', kind: 'heuristic-weights', sizeCapBytes: SIZE_CAP_BYTES['evo-bot'] } as const;
const common = { seed: 1, trainedAt: '2024-01-01T00:00:00.000Z', supportedSizes: [19] };

describe('artifact export and load', () => {
  it('round trips an RL network', async () => {
    const net = makeFixtureNetwork({ blocks: 1, channels: 8, seed: 3 });
    const src = memorySource();
    await exportArtifact(src, {
      manifest: {
        ...common,
        kind: 'policy-value',
        player: 'rl-bot',
        progress: { unit: 'iteration', count: 1, trainingSeconds: 2 },
        encodingVersion: 'enc-v1',
        layers: net.layers,
        policy: { passMinTurn: 60 },
      },
      weights: net.weights,
    });
    const r = await loadArtifact(src, rlExpect);
    expect(r.ok).toBe(true);
    if (r.ok) {
      expect(Array.from(r.model.weights)).toEqual(Array.from(net.weights));
      expect(r.model.manifest.experimental).toBe(true);
    }
  });

  it('round trips Evo weights and rejects a flipped byte', async () => {
    const w = makeFixtureWeights({ L: 24, seed: 5 });
    const src = memorySource();
    await exportArtifact(src, {
      manifest: {
        ...common,
        kind: 'heuristic-weights',
        player: 'evo-bot',
        progress: { unit: 'generation', count: 1, trainingSeconds: 2 },
        featureSetVersion: 'feat-v1/24',
        weightCount: 24,
        search: { radius: 2, maxCandidates: 80 },
      },
      weights: w,
    });
    expect((await loadArtifact(src, evoExpect)).ok).toBe(true);
    const bad = src.files.get('weights.bin') as Uint8Array;
    bad[0] = (bad[0] as number) ^ 1;
    const r = await loadArtifact(src, evoExpect);
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.reason).toBe('checksum');
  });

  it('reports fetch-failed for a missing manifest and owner-mismatch for the wrong player', async () => {
    const missing = await loadArtifact(memorySource(), evoExpect);
    expect(missing.ok === false && missing.reason).toBe('fetch-failed');

    const src = memorySource();
    await exportArtifact(src, {
      manifest: {
        ...common,
        kind: 'heuristic-weights',
        player: 'evo-bot',
        progress: { unit: 'generation', count: 1, trainingSeconds: 2 },
        featureSetVersion: 'feat-v1/20',
        weightCount: 20,
        search: { radius: 2, maxCandidates: 80 },
      },
      weights: makeFixtureWeights({ L: 20, seed: 1 }),
    });
    const r = await loadArtifact(src, { ...evoExpect, player: 'rl-bot' });
    expect(r.ok === false && r.reason).toBe('owner-mismatch');
  });
});
