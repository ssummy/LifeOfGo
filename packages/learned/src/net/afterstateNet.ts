import { validateAfterstateArchitecture, weightCount, type LayerSpec } from '../artifact/layers';
import type { AfterstateValueManifest } from '../artifact/manifest';
import { conv3, sliceLayer } from './policyValueNet';

export interface AfterstateValueModel {
  readonly channels: number;
  readonly blocks: number;
  /**
   * `input` is `[plane][y][x]` (the `expandPacked` layout) with `9 * size * size` entries, the encoding of the
   * afterstate relative to the player to move in it. Returns the value in [-1, 1] for that player (tanh).
   */
  forward(input: Float32Array, size: number): number;
  /** Values of several inputs of the same size. Equal to calling `forward` on each input. */
  forwardBatch(inputs: readonly Float32Array[], size: number): Float64Array;
}

type StemL = Extract<LayerSpec, { kind: 'stem' }>;
type BlockL = Extract<LayerSpec, { kind: 'res-block' }>;
type ValueL = Extract<LayerSpec, { kind: 'value-head' }>;

interface Scratch {
  inBuf: Float64Array;
  a: Float64Array;
  b: Float64Array;
  c: Float64Array;
  acc: Float64Array;
  mean: Float64Array;
  max: Float64Array;
}

/** Builds the forward function of the afterstate-value network from a validated manifest and its weights. */
export function buildAfterstateValueModel(m: AfterstateValueManifest, weights: Float32Array): AfterstateValueModel {
  const check = validateAfterstateArchitecture(m.layers);
  if (!check.ok) throw new Error(`invalid architecture: ${check.detail}`);
  if (weights.length !== weightCount(m.layers)) throw new Error('weight length does not match the architecture');

  let off = 0;
  let t: Record<string, Float32Array>;
  const stemL = m.layers[0] as StemL;
  [t, off] = sliceLayer(stemL, weights, off);
  const stem = t;
  const blocks: Record<string, Float32Array>[] = [];
  let i = 1;
  while (m.layers[i]!.kind === 'res-block') {
    [t, off] = sliceLayer(m.layers[i] as BlockL, weights, off);
    blocks.push(t);
    i++;
  }
  const valueL = m.layers[i] as ValueL;
  [t, off] = sliceLayer(valueL, weights, off);
  const value = t;

  const C = stemL.out;
  const P = stemL.in;
  const H = valueL.hidden;
  const scratch = new Map<number, Scratch>();

  function scratchFor(size: number): Scratch {
    let s = scratch.get(size);
    if (!s) {
      const n = (size + 2) * (size + 2) * C;
      s = {
        inBuf: new Float64Array((size + 2) * (size + 2) * P),
        a: new Float64Array(n),
        b: new Float64Array(n),
        c: new Float64Array(n),
        acc: new Float64Array(C),
        mean: new Float64Array(C),
        max: new Float64Array(C),
      };
      scratch.set(size, s);
    }
    return s;
  }

  function run(input: Float32Array, size: number, s: Scratch): number {
    const N = size * size;
    if (input.length !== P * N) throw new Error(`input length ${input.length} does not match ${P} planes of ${N}`);
    const stride = size + 2;

    // The border of the scratch buffers stays zero; only interior points are written.
    const inBuf = s.inBuf;
    for (let p = 0; p < P; p++) {
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          inBuf[((y + 1) * stride + (x + 1)) * P + p] = input[p * N + y * size + x]!;
        }
      }
    }
    let cur = s.a;
    let tmp = s.b;
    let out = s.c;
    conv3(inBuf, P, stem.W!, stem.b!, C, cur, size, s.acc, null);
    for (const blk of blocks) {
      conv3(cur, C, blk.W1!, blk.b1!, C, tmp, size, s.acc, null);
      conv3(tmp, C, blk.W2!, blk.b2!, C, out, size, s.acc, cur);
      const swap = cur;
      cur = out;
      out = swap;
    }

    // Value head: [mean(C), max(C)] -> dense H with ReLU -> dense 1 -> tanh.
    const mean = s.mean;
    const max = s.max;
    mean.fill(0);
    max.fill(-Infinity);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const base = ((y + 1) * stride + (x + 1)) * C;
        for (let c = 0; c < C; c++) {
          const v = cur[base + c]!;
          mean[c] = mean[c]! + v;
          if (v > max[c]!) max[c] = v;
        }
      }
    }
    for (let c = 0; c < C; c++) mean[c] = mean[c]! / N;

    let v = value.bv2![0]!;
    for (let h = 0; h < H; h++) {
      let z = value.bv1![h]!;
      for (let c = 0; c < C; c++) z += mean[c]! * value.Wv1![c * H + h]! + max[c]! * value.Wv1![(C + c) * H + h]!;
      if (z > 0) v += z * value.Wv2![h]!;
    }
    return Math.tanh(v);
  }

  return {
    channels: C,
    blocks: blocks.length,
    forward(input, size) {
      return run(input, size, scratchFor(size));
    },
    forwardBatch(inputs, size) {
      const s = scratchFor(size);
      const out = new Float64Array(inputs.length);
      for (let k = 0; k < inputs.length; k++) out[k] = run(inputs[k]!, size, s);
      return out;
    },
  };
}
