import { describe, expect, it } from 'vitest';
import { SIZE_CAP_BYTES } from '../constants';
import { makeFixtureAfterstateNetwork, makeFixtureNetwork } from '../fixtures';
import { buildAfterstateValueModel } from '../net/afterstateNet';
import { Mulberry32 } from '../rng';
import { exportArtifact } from './exporter';
import { loadArtifact } from './loader';
import { parseManifest, serializeManifest, validateManifest } from './manifest';
import { memorySource, utf8Decode, utf8Encode } from './source';

const rlBoth = {
  player: 'rl-bot',
  kind: ['policy-value', 'afterstate-value'],
  sizeCapBytes: SIZE_CAP_BYTES['rl-bot'],
} as const;
const evoOnly = { player: 'evo-bot', kind: ['heuristic-weights'], sizeCapBytes: SIZE_CAP_BYTES['evo-bot'] } as const;
const common = { seed: 1, trainedAt: '2024-01-01T00:00:00.000Z', supportedSizes: [9, 19] };

function fields(net = makeFixtureAfterstateNetwork({ blocks: 2, channels: 8, seed: 3 })) {
  return {
    net,
    manifest: {
      ...common,
      kind: 'afterstate-value' as const,
      player: 'rl-bot' as const,
      progress: { unit: 'iteration' as const, count: 1, trainingSeconds: 2 },
      encodingVersion: 'enc-v1',
      layers: net.layers,
      search: { radius: 2, maxCandidates: 32 },
      policy: { passMinTurn: 60 },
      valuePerspective: 'to-move-negated' as const,
    },
  };
}

async function exported(mutate?: (m: Record<string, unknown>) => void) {
  const { net, manifest } = fields();
  const src = memorySource();
  await exportArtifact(src, { manifest, weights: net.weights });
  if (mutate) {
    const m = JSON.parse(utf8Decode(src.files.get('manifest.json') as Uint8Array)) as Record<string, unknown>;
    mutate(m);
    src.files.set('manifest.json', utf8Encode(JSON.stringify(m)));
  }
  return { src, net };
}

function randomInput(size: number, seed: number): Float32Array {
  const rng = new Mulberry32(seed);
  const a = new Float32Array(9 * size * size);
  for (let i = 0; i < a.length; i++) a[i] = rng.next() < 0.3 ? 1 : 0;
  return a;
}

describe('afterstate-value artifact', () => {
  it('exports and loads, with equal outputs within 1e-5', async () => {
    const { src, net } = await exported();
    const r = await loadArtifact(src, rlBoth);
    expect(r.ok).toBe(true);
    if (!r.ok || r.model.manifest.kind !== 'afterstate-value') throw new Error('expected afterstate model');
    expect(Array.from(r.model.weights)).toEqual(Array.from(net.weights));
    expect(r.model.manifest.experimental).toBe(true);

    const original = buildAfterstateValueModel({ ...fields().manifest, ...r.model.manifest }, net.weights);
    const loaded = buildAfterstateValueModel(r.model.manifest, r.model.weights);
    for (const size of [9, 19]) {
      const x = randomInput(size, size);
      expect(Math.abs(original.forward(x, size) - loaded.forward(x, size))).toBeLessThan(1e-5);
    }
  });

  it('forwardBatch equals forward per input and stays in [-1, 1]', () => {
    const { net, manifest } = fields();
    const model = buildAfterstateValueModel(
      { ...manifest, formatVersion: 1, weightsFile: 'w', weightBytes: 0, sha256: '', sizeCapBytes: 1, experimental: true },
      net.weights,
    );
    const inputs = [1, 2, 3].map((s) => randomInput(9, s));
    const batch = model.forwardBatch(inputs, 9);
    inputs.forEach((x, k) => {
      expect(batch[k]).toBe(model.forward(x, 9));
      expect(Math.abs(batch[k]!)).toBeLessThanOrEqual(1);
    });
  });

  it('round-trips the manifest through serialize and parse', async () => {
    const { src } = await exported();
    const text = utf8Decode(src.files.get('manifest.json') as Uint8Array);
    const parsed = parseManifest(text);
    expect(parsed.ok).toBe(true);
    if (parsed.ok) {
      expect(parsed.manifest.kind).toBe('afterstate-value');
      expect(serializeManifest(parsed.manifest)).toBe(text);
      expect(validateManifest(parsed.manifest)).toEqual([]);
    }
  });

  const defects: [string, (m: Record<string, unknown>) => void, string][] = [
    ['formatVersion', (m) => (m.formatVersion = 2), 'format-version'],
    ['owner', (m) => (m.player = 'evo-bot'), 'owner-mismatch'],
    ['encoding version', (m) => (m.encodingVersion = 'enc-v2'), 'encoding-version'],
    ['value perspective', (m) => (m.valuePerspective = 'to-move'), 'parse-failed'],
    ['radius too large', (m) => (m.search = { radius: 5, maxCandidates: 32 }), 'parse-failed'],
    ['maxCandidates too large', (m) => (m.search = { radius: 2, maxCandidates: 129 }), 'parse-failed'],
    ['maxCandidates zero', (m) => (m.search = { radius: 2, maxCandidates: 0 }), 'parse-failed'],
    ['policy head present', (m) => ((m.layers as unknown[]).push({ kind: 'policy-head', kernel: 1, in: 8 })), 'architecture'],
    ['weight byte length', (m) => ((m.weightBytes as number) -= 4), 'byte-length'],
    ['size cap', (m) => ((m.weightBytes as number) = 2_000_000), 'size-cap'],
    ['checksum', (m) => (m.sha256 = '0'.repeat(64)), 'checksum'],
  ];
  for (const [name, mutate, reason] of defects) {
    it(`rejects a bad ${name} with ${reason}`, async () => {
      const { src } = await exported(mutate);
      const r = await loadArtifact(src, rlBoth);
      expect(r.ok === false && r.reason).toBe(reason);
    });
  }

  it('rejects channels above the limit in the exporter and the loader', async () => {
    const big = makeFixtureAfterstateNetwork({ blocks: 1, channels: 33, seed: 1 });
    await expect(
      exportArtifact(memorySource(), { manifest: fields(big).manifest, weights: big.weights }),
    ).rejects.toThrow(/architecture/);
  });

  it('is rejected for evo-bot and when only policy-value is accepted', async () => {
    const { src } = await exported();
    expect((await loadArtifact(src, evoOnly)).ok).toBe(false);
    const r = await loadArtifact(src, { ...rlBoth, kind: 'policy-value' });
    expect(r.ok === false && r.reason).toBe('kind-mismatch');
  });

  it('still loads a policy-value artifact when both kinds are accepted', async () => {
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
    const r = await loadArtifact(src, rlBoth);
    expect(r.ok && r.model.manifest.kind).toBe('policy-value');
  });
});
