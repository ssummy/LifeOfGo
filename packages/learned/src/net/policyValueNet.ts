import { tensorSpecs, tensorSize, weightCount, validateArchitecture, type LayerSpec } from '../artifact/layers';
import type { PolicyValueManifest } from '../artifact/manifest';

export interface PolicyValueModel {
  readonly channels: number;
  readonly blocks: number;
  /**
   * `input` is `[plane][y][x]` (the `expandPacked` layout) with `9 * size * size` entries.
   * `logits` is indexed `y * size + x`.
   */
  forward(
    input: Float32Array,
    size: number,
    opts?: { value?: boolean },
  ): { logits: Float64Array; pass: number; value?: number };
}

interface Scratch {
  a: Float64Array;
  b: Float64Array;
  c: Float64Array;
  acc: Float64Array;
}

type StemL = Extract<LayerSpec, { kind: 'stem' }>;
type BlockL = Extract<LayerSpec, { kind: 'res-block' }>;
type PolicyL = Extract<LayerSpec, { kind: 'policy-head' }>;
type ValueL = Extract<LayerSpec, { kind: 'value-head' }>;

/** Splits the flat weight array into named tensor views, in file order. */
export function sliceLayer(layer: LayerSpec, weights: Float32Array, offset: number): [Record<string, Float32Array>, number] {
  const out: Record<string, Float32Array> = {};
  let o = offset;
  for (const t of tensorSpecs(layer)) {
    const n = tensorSize(t);
    out[t.name] = weights.subarray(o, o + n);
    o += n;
  }
  return [out, o];
}

/**
 * 3x3 convolution on zero padded `[y][x][c]` buffers. Weights are `[ky][kx][cin][cout]`.
 * Only interior points of `dst` are written, so its border stays zero.
 */
export function conv3(
  src: Float64Array,
  cin: number,
  W: Float32Array,
  b: Float32Array,
  cout: number,
  dst: Float64Array,
  size: number,
  acc: Float64Array,
  residual: Float64Array | null,
): void {
  const stride = size + 2;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      for (let co = 0; co < cout; co++) acc[co] = b[co]!;
      for (let ky = 0; ky < 3; ky++) {
        for (let kx = 0; kx < 3; kx++) {
          const sBase = ((y + ky) * stride + (x + kx)) * cin;
          const wBase = (ky * 3 + kx) * cin * cout;
          for (let ci = 0; ci < cin; ci++) {
            const v = src[sBase + ci]!;
            if (v === 0) continue;
            const wo = wBase + ci * cout;
            for (let co = 0; co < cout; co++) acc[co] = acc[co]! + v * W[wo + co]!;
          }
        }
      }
      const dBase = ((y + 1) * stride + (x + 1)) * cout;
      if (residual) {
        for (let co = 0; co < cout; co++) {
          const v = acc[co]! + residual[dBase + co]!;
          dst[dBase + co] = v > 0 ? v : 0;
        }
      } else {
        for (let co = 0; co < cout; co++) {
          const v = acc[co]!;
          dst[dBase + co] = v > 0 ? v : 0;
        }
      }
    }
  }
}

/** Builds the forward function of the RL Bot network from a validated manifest and its weights. */
export function buildPolicyValueModel(m: PolicyValueManifest, weights: Float32Array): PolicyValueModel {
  const check = validateArchitecture(m.layers);
  if (!check.ok) throw new Error(`invalid architecture: ${check.detail}`);
  if (weights.length !== weightCount(m.layers)) throw new Error('weight length does not match the architecture');

  let off = 0;
  const stemL = m.layers[0] as StemL;
  let t: Record<string, Float32Array>;
  [t, off] = sliceLayer(stemL, weights, off);
  const stem = t;
  const blocks: Record<string, Float32Array>[] = [];
  let i = 1;
  while (m.layers[i]!.kind === 'res-block') {
    [t, off] = sliceLayer(m.layers[i] as BlockL, weights, off);
    blocks.push(t);
    i++;
  }
  const policyL = m.layers[i] as PolicyL;
  [t, off] = sliceLayer(policyL, weights, off);
  const policy = t;
  const valueL = m.layers[i + 1] as ValueL;
  [t, off] = sliceLayer(valueL, weights, off);
  const value = t;

  const C = stemL.out;
  const H = valueL.hidden;
  const scratch = new Map<number, Scratch>();

  function scratchFor(size: number): Scratch {
    let s = scratch.get(size);
    if (!s) {
      const n = (size + 2) * (size + 2) * C;
      s = { a: new Float64Array(n), b: new Float64Array(n), c: new Float64Array(n), acc: new Float64Array(C) };
      scratch.set(size, s);
    }
    return s;
  }

  return {
    channels: C,
    blocks: blocks.length,
    forward(input, size, opts) {
      const N = size * size;
      const P = stemL.in;
      if (input.length !== P * N) throw new Error(`input length ${input.length} does not match ${P} planes of ${N}`);
      const s = scratchFor(size);
      const stride = size + 2;

      // Stem: input is [plane][y][x]; build a zero padded [y][x][plane] buffer.
      const inBuf = new Float64Array(stride * stride * P);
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

      // Policy head.
      const Wp = policy.Wp!;
      const bp = policy.bp![0]!;
      const logits = new Float64Array(N);
      const mean = new Float64Array(C);
      const max = new Float64Array(C).fill(-Infinity);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const base = ((y + 1) * stride + (x + 1)) * C;
          let z = bp;
          for (let c = 0; c < C; c++) {
            const v = cur[base + c]!;
            z += v * Wp[c]!;
            mean[c] = mean[c]! + v;
            if (v > max[c]!) max[c] = v;
          }
          logits[y * size + x] = z;
        }
      }
      let pass = policy.bpass![0]!;
      for (let c = 0; c < C; c++) {
        mean[c] = mean[c]! / N;
        pass += mean[c]! * policy.Wpass![c]!;
      }

      if (!opts?.value) return { logits, pass };

      // Value head: [mean(C), max(C)] -> dense H with ReLU -> dense 1 -> tanh.
      let v = value.bv2![0]!;
      for (let h = 0; h < H; h++) {
        let z = value.bv1![h]!;
        for (let c = 0; c < C; c++) z += mean[c]! * value.Wv1![c * H + h]! + max[c]! * value.Wv1![(C + c) * H + h]!;
        if (z > 0) v += z * value.Wv2![h]!;
      }
      return { logits, pass, value: Math.tanh(v) };
    },
  };
}
