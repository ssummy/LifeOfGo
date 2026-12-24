import type { LayerSpec } from './artifact/layers';
import { STEM_INPUT_PLANES, tensorSpecs, tensorSize } from './artifact/layers';
import { deriveSeed, Mulberry32 } from './rng';

export interface FixtureNetworkOptions {
  /** Residual blocks, 0 to 4. */
  blocks: number;
  /** Channels, 1 to 32. */
  channels: number;
  seed: number;
  /** Value head hidden width. Default 16. */
  hidden?: number;
}

export interface FixtureNetwork {
  layers: LayerSpec[];
  weights: Float32Array;
}

/** Architecture for the given block and channel counts. */
export function fixtureLayers(blocks: number, channels: number, hidden = 16): LayerSpec[] {
  const layers: LayerSpec[] = [{ kind: 'stem', kernel: 3, in: STEM_INPUT_PLANES, out: channels }];
  for (let i = 0; i < blocks; i++) layers.push({ kind: 'res-block', kernel: 3, channels });
  layers.push({ kind: 'policy-head', kernel: 1, in: channels });
  layers.push({ kind: 'value-head', in: channels, hidden });
  return layers;
}

/** Fan-in of the weight tensor `name`, used to keep activations bounded. Biases get a small fixed scale. */
function scaleFor(name: string, shape: number[]): number {
  if (name.startsWith('b')) return 0.05;
  const fanIn = name.startsWith('W') && shape.length === 4 ? 9 * (shape[2] as number) : (shape[0] as number);
  return 1 / Math.sqrt(Math.max(1, fanIn));
}

/** Seeded network weights in `tensorSpecs` order. Values are uniform in +-1/sqrt(fan-in), so outputs stay finite. */
export function makeFixtureNetwork(opts: FixtureNetworkOptions): FixtureNetwork {
  const layers = fixtureLayers(opts.blocks, opts.channels, opts.hidden);
  const rng = new Mulberry32(deriveSeed(opts.seed, opts.blocks, opts.channels, opts.hidden ?? 16));
  const parts: number[] = [];
  for (const layer of layers) {
    for (const t of tensorSpecs(layer)) {
      const s = scaleFor(t.name, t.shape);
      const n = tensorSize(t);
      for (let i = 0; i < n; i++) parts.push((rng.next() * 2 - 1) * s);
    }
  }
  return { layers, weights: Float32Array.from(parts) };
}

/** Afterstate-value architecture: stem, residual blocks and a value head, no policy head. */
export function fixtureAfterstateLayers(blocks: number, channels: number, hidden = 16): LayerSpec[] {
  return fixtureLayers(blocks, channels, hidden).filter((l) => l.kind !== 'policy-head');
}

/** Seeded afterstate-value network weights in `tensorSpecs` order. */
export function makeFixtureAfterstateNetwork(opts: FixtureNetworkOptions): FixtureNetwork {
  const layers = fixtureAfterstateLayers(opts.blocks, opts.channels, opts.hidden);
  const rng = new Mulberry32(deriveSeed(opts.seed, opts.blocks, opts.channels, opts.hidden ?? 16, 0x6166));
  const parts: number[] = [];
  for (const layer of layers) {
    for (const t of tensorSpecs(layer)) {
      const s = scaleFor(t.name, t.shape);
      const n = tensorSize(t);
      for (let i = 0; i < n; i++) parts.push((rng.next() * 2 - 1) * s);
    }
  }
  return { layers, weights: Float32Array.from(parts) };
}

/** Seeded Weight_Vector of length L (20 to 50) with entries in [-1, 1]. */
export function makeFixtureWeights(opts: { L: number; seed: number }): Float32Array {
  const rng = new Mulberry32(deriveSeed(opts.seed, opts.L, 0x65766f));
  const out = new Float32Array(opts.L);
  for (let i = 0; i < opts.L; i++) out[i] = rng.next() * 2 - 1;
  return out;
}
