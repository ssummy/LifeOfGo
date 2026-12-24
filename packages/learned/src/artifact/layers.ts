import { ARCH_LIMITS, SIZE_CAP_BYTES } from '../constants';

export type LayerSpec =
  | { kind: 'stem'; kernel: 3; in: number; out: number }
  | { kind: 'res-block'; kernel: 3; channels: number }
  | { kind: 'policy-head'; kernel: 1; in: number }
  | { kind: 'value-head'; in: number; hidden: number };

export interface TensorSpec {
  name: string;
  shape: number[];
}

/** Number of input planes of the `enc-v1` encoding that the stem consumes. */
export const STEM_INPUT_PLANES = 9;

/** Largest hidden width of the value head. */
export const MAX_VALUE_HIDDEN = 64;

/** Tensors of one layer in file order. Each is flattened in the stated index order. */
export function tensorSpecs(layer: LayerSpec): TensorSpec[] {
  switch (layer.kind) {
    case 'stem':
      return [
        { name: 'W', shape: [3, 3, layer.in, layer.out] },
        { name: 'b', shape: [layer.out] },
      ];
    case 'res-block': {
      const c = layer.channels;
      return [
        { name: 'W1', shape: [3, 3, c, c] },
        { name: 'b1', shape: [c] },
        { name: 'W2', shape: [3, 3, c, c] },
        { name: 'b2', shape: [c] },
      ];
    }
    case 'policy-head':
      return [
        { name: 'Wp', shape: [layer.in] },
        { name: 'bp', shape: [1] },
        { name: 'Wpass', shape: [layer.in] },
        { name: 'bpass', shape: [1] },
      ];
    case 'value-head':
      return [
        { name: 'Wv1', shape: [2 * layer.in, layer.hidden] },
        { name: 'bv1', shape: [layer.hidden] },
        { name: 'Wv2', shape: [layer.hidden] },
        { name: 'bv2', shape: [1] },
      ];
  }
}

export function tensorSize(t: TensorSpec): number {
  let n = 1;
  for (const d of t.shape) n *= d;
  return n;
}

/** Total number of Float32 weights of an architecture. */
export function weightCount(layers: readonly LayerSpec[]): number {
  let n = 0;
  for (const layer of layers) for (const t of tensorSpecs(layer)) n += tensorSize(t);
  return n;
}

export type ArchitectureCheck = { ok: true } | { ok: false; detail: string };

function isPosInt(n: unknown): n is number {
  return typeof n === 'number' && Number.isInteger(n) && n >= 1;
}

/**
 * Checks the fixed RL architecture: one stem, 0 to 4 residual blocks, one policy head, one value head,
 * consistent channel counts, channels at most 32, and a weight file within the size cap
 * (together with `manifestBytes`, the size of the manifest text, default 0).
 */
export function validateArchitecture(layers: readonly LayerSpec[], manifestBytes = 0): ArchitectureCheck {
  const fail = (detail: string): ArchitectureCheck => ({ ok: false, detail });
  if (!Array.isArray(layers) || layers.length < 3) return fail('too few layers');

  const stem = layers[0];
  if (!stem || stem.kind !== 'stem') return fail('first layer must be a stem');
  if (stem.kernel !== 3) return fail('stem kernel must be 3');
  if (stem.in !== STEM_INPUT_PLANES) return fail(`stem.in must be ${STEM_INPUT_PLANES}`);
  if (!isPosInt(stem.out) || stem.out > ARCH_LIMITS.maxChannels) {
    return fail(`stem.out must be an integer in 1..${ARCH_LIMITS.maxChannels}`);
  }
  const channels = stem.out;

  let i = 1;
  let blocks = 0;
  while (i < layers.length && layers[i]?.kind === 'res-block') {
    const b = layers[i] as Extract<LayerSpec, { kind: 'res-block' }>;
    if (b.kernel !== 3) return fail('res-block kernel must be 3');
    if (b.channels !== channels) return fail('res-block channels must equal stem.out');
    blocks++;
    i++;
  }
  if (blocks > ARCH_LIMITS.maxResidualBlocks) {
    return fail(`at most ${ARCH_LIMITS.maxResidualBlocks} residual blocks`);
  }

  const policy = layers[i];
  if (!policy || policy.kind !== 'policy-head') return fail('expected a policy-head after the blocks');
  if (policy.kernel !== 1) return fail('policy-head kernel must be 1');
  if (policy.in !== channels) return fail('policy-head.in must equal stem.out');
  i++;

  const value = layers[i];
  if (!value || value.kind !== 'value-head') return fail('expected a value-head after the policy-head');
  if (value.in !== channels) return fail('value-head.in must equal stem.out');
  if (!isPosInt(value.hidden) || value.hidden > MAX_VALUE_HIDDEN) {
    return fail(`value-head.hidden must be an integer in 1..${MAX_VALUE_HIDDEN}`);
  }
  i++;

  if (i !== layers.length) return fail('unexpected layers after the value-head');

  const bytes = weightCount(layers) * 4 + manifestBytes;
  if (bytes > SIZE_CAP_BYTES['rl-bot']) {
    return fail(`artifact would be ${bytes} bytes, above the ${SIZE_CAP_BYTES['rl-bot']} byte cap`);
  }
  return { ok: true };
}

/**
 * Checks the afterstate-value architecture: one stem, 0 to 4 residual blocks and one value head (no policy head),
 * with the same channel, hidden-width and size-cap limits as {@link validateArchitecture}.
 */
export function validateAfterstateArchitecture(layers: readonly LayerSpec[], manifestBytes = 0): ArchitectureCheck {
  const fail = (detail: string): ArchitectureCheck => ({ ok: false, detail });
  if (!Array.isArray(layers) || layers.length < 2) return fail('too few layers');

  const stem = layers[0];
  if (!stem || stem.kind !== 'stem') return fail('first layer must be a stem');
  if (stem.kernel !== 3) return fail('stem kernel must be 3');
  if (stem.in !== STEM_INPUT_PLANES) return fail(`stem.in must be ${STEM_INPUT_PLANES}`);
  if (!isPosInt(stem.out) || stem.out > ARCH_LIMITS.maxChannels) {
    return fail(`stem.out must be an integer in 1..${ARCH_LIMITS.maxChannels}`);
  }
  const channels = stem.out;

  let i = 1;
  let blocks = 0;
  while (i < layers.length && layers[i]?.kind === 'res-block') {
    const b = layers[i] as Extract<LayerSpec, { kind: 'res-block' }>;
    if (b.kernel !== 3) return fail('res-block kernel must be 3');
    if (b.channels !== channels) return fail('res-block channels must equal stem.out');
    blocks++;
    i++;
  }
  if (blocks > ARCH_LIMITS.maxResidualBlocks) {
    return fail(`at most ${ARCH_LIMITS.maxResidualBlocks} residual blocks`);
  }

  const value = layers[i];
  if (!value || value.kind !== 'value-head') return fail('expected a value-head after the blocks');
  if (value.in !== channels) return fail('value-head.in must equal stem.out');
  if (!isPosInt(value.hidden) || value.hidden > MAX_VALUE_HIDDEN) {
    return fail(`value-head.hidden must be an integer in 1..${MAX_VALUE_HIDDEN}`);
  }
  i++;

  if (i !== layers.length) return fail('unexpected layers after the value-head');

  const bytes = weightCount(layers) * 4 + manifestBytes;
  if (bytes > SIZE_CAP_BYTES['rl-bot']) {
    return fail(`artifact would be ${bytes} bytes, above the ${SIZE_CAP_BYTES['rl-bot']} byte cap`);
  }
  return { ok: true };
}
