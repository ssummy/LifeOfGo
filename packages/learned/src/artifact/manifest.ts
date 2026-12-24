import type { LayerSpec } from './layers';

export const MANIFEST_FORMAT_VERSION = 1;

export type LearnedPlayerId = 'rl-bot' | 'evo-bot';
export type ModelKind = 'policy-value' | 'heuristic-weights' | 'afterstate-value';

/** The one supported value convention: the network scores the position for the player to move, the candidate score is the negation. */
export const VALUE_PERSPECTIVE = 'to-move-negated';

/** Bounds of the search fields of the afterstate-value kind. */
export const AFTERSTATE_RADIUS_RANGE = [1, 4] as const;
export const AFTERSTATE_MAX_CANDIDATES_RANGE = [1, 128] as const;

/** Board sizes a manifest may list. */
export const MANIFEST_SIZES = [9, 13, 19] as const;

export interface ManifestBase {
  formatVersion: 1;
  /**
   * Owning player. Typed as either learned player for both kinds so that a manifest that names the
   * wrong owner can be parsed and then rejected by the loader with the `owner-mismatch` reason.
   */
  player: LearnedPlayerId;
  supportedSizes: number[];
  weightsFile: string;
  weightBytes: number;
  /** Lowercase hex SHA-256 of the weight file. */
  sha256: string;
  sizeCapBytes: number;
  /** Unsigned 32-bit training seed. */
  seed: number;
  /** ISO 8601 timestamp. */
  trainedAt: string;
  progress: { unit: 'iteration' | 'generation'; count: number; trainingSeconds: number };
  experimental: boolean;
}

export interface PolicyValueManifest extends ManifestBase {
  kind: 'policy-value';
  encodingVersion: string;
  layers: LayerSpec[];
  policy: { passMinTurn: number };
}

export interface HeuristicManifest extends ManifestBase {
  kind: 'heuristic-weights';
  /** For example "feat-v1/32". */
  featureSetVersion: string;
  weightCount: number;
  search: { radius: number; maxCandidates: number };
}

export interface AfterstateValueManifest extends ManifestBase {
  kind: 'afterstate-value';
  encodingVersion: string;
  /** Stem, residual blocks, value head. No policy head. */
  layers: LayerSpec[];
  search: { radius: number; maxCandidates: number };
  policy: { passMinTurn: number };
  valuePerspective: typeof VALUE_PERSPECTIVE;
}

export type ModelManifest = PolicyValueManifest | HeuristicManifest | AfterstateValueManifest;

export type ManifestParseResult =
  | { ok: true; manifest: ModelManifest }
  | { ok: false; reason: 'parse-failed' | 'format-version'; detail: string };

class ManifestError extends Error {
  constructor(
    readonly reason: 'parse-failed' | 'format-version',
    detail: string,
  ) {
    super(detail);
  }
}

const bad = (detail: string): never => {
  throw new ManifestError('parse-failed', detail);
};

type Obj = Record<string, unknown>;

function asObject(v: unknown, path: string): Obj {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) return bad(`${path} must be an object`);
  return v as Obj;
}

function exactKeys(o: Obj, keys: readonly string[], path: string): void {
  for (const k of keys) if (!(k in o)) bad(`${path}.${k} is missing`);
  for (const k of Object.keys(o)) if (!keys.includes(k)) bad(`${path}.${k} is not allowed`);
}

function num(o: Obj, key: string, path: string): number {
  const v = o[key];
  if (typeof v !== 'number' || !Number.isFinite(v)) return bad(`${path}.${key} must be a finite number`);
  return v;
}

function int(o: Obj, key: string, path: string, min: number): number {
  const v = num(o, key, path);
  if (!Number.isInteger(v) || v < min) return bad(`${path}.${key} must be an integer >= ${min}`);
  return v;
}

function str(o: Obj, key: string, path: string): string {
  const v = o[key];
  if (typeof v !== 'string') return bad(`${path}.${key} must be a string`);
  return v;
}

function bool(o: Obj, key: string, path: string): boolean {
  const v = o[key];
  if (typeof v !== 'boolean') return bad(`${path}.${key} must be a boolean`);
  return v;
}

function parseLayer(v: unknown, path: string): LayerSpec {
  const o = asObject(v, path);
  const kind = o.kind;
  switch (kind) {
    case 'stem': {
      exactKeys(o, ['kind', 'kernel', 'in', 'out'], path);
      if (o.kernel !== 3) bad(`${path}.kernel must be 3`);
      return { kind: 'stem', kernel: 3, in: int(o, 'in', path, 1), out: int(o, 'out', path, 1) };
    }
    case 'res-block': {
      exactKeys(o, ['kind', 'kernel', 'channels'], path);
      if (o.kernel !== 3) bad(`${path}.kernel must be 3`);
      return { kind: 'res-block', kernel: 3, channels: int(o, 'channels', path, 1) };
    }
    case 'policy-head': {
      exactKeys(o, ['kind', 'kernel', 'in'], path);
      if (o.kernel !== 1) bad(`${path}.kernel must be 1`);
      return { kind: 'policy-head', kernel: 1, in: int(o, 'in', path, 1) };
    }
    case 'value-head': {
      exactKeys(o, ['kind', 'in', 'hidden'], path);
      return { kind: 'value-head', in: int(o, 'in', path, 1), hidden: int(o, 'hidden', path, 1) };
    }
    default:
      return bad(`${path}.kind is unknown`);
  }
}

const BASE_KEYS = [
  'formatVersion',
  'kind',
  'player',
  'supportedSizes',
  'weightsFile',
  'weightBytes',
  'sha256',
  'sizeCapBytes',
  'seed',
  'trainedAt',
  'progress',
  'experimental',
] as const;

const SHA_RE = /^[0-9a-f]{64}$/;

function parseValue(raw: unknown): ModelManifest {
  const o = asObject(raw, 'manifest');
  if (o.formatVersion !== MANIFEST_FORMAT_VERSION) {
    throw new ManifestError('format-version', `unsupported formatVersion ${JSON.stringify(o.formatVersion)}`);
  }
  const kind = o.kind;
  if (kind !== 'policy-value' && kind !== 'heuristic-weights' && kind !== 'afterstate-value') {
    return bad('manifest.kind is unknown');
  }
  exactKeys(
    o,
    kind === 'policy-value'
      ? [...BASE_KEYS, 'encodingVersion', 'layers', 'policy']
      : kind === 'afterstate-value'
        ? [...BASE_KEYS, 'encodingVersion', 'layers', 'search', 'policy', 'valuePerspective']
        : [...BASE_KEYS, 'featureSetVersion', 'weightCount', 'search'],
    'manifest',
  );

  const player = o.player;
  if (player !== 'rl-bot' && player !== 'evo-bot') return bad('manifest.player is unknown');

  const sizesRaw = o.supportedSizes;
  if (!Array.isArray(sizesRaw) || sizesRaw.length === 0) return bad('manifest.supportedSizes must be a non-empty array');
  const supportedSizes = sizesRaw.map((s, i) => {
    if (typeof s !== 'number' || !(MANIFEST_SIZES as readonly number[]).includes(s)) {
      return bad(`manifest.supportedSizes[${i}] must be 9, 13 or 19`);
    }
    return s;
  });

  const weightsFile = str(o, 'weightsFile', 'manifest');
  if (weightsFile.length === 0 || /[\\/]/.test(weightsFile) || weightsFile.startsWith('.')) {
    bad('manifest.weightsFile must be a plain file name');
  }
  const sha256 = str(o, 'sha256', 'manifest');
  if (!SHA_RE.test(sha256)) bad('manifest.sha256 must be 64 lowercase hex characters');
  const seed = int(o, 'seed', 'manifest', 0);
  if (seed > 0xffffffff) bad('manifest.seed must be an unsigned 32-bit integer');
  const trainedAt = str(o, 'trainedAt', 'manifest');
  if (Number.isNaN(Date.parse(trainedAt))) bad('manifest.trainedAt must be an ISO 8601 date');

  const p = asObject(o.progress, 'manifest.progress');
  exactKeys(p, ['unit', 'count', 'trainingSeconds'], 'manifest.progress');
  if (p.unit !== 'iteration' && p.unit !== 'generation') bad('manifest.progress.unit must be iteration or generation');
  const progress = {
    unit: p.unit as 'iteration' | 'generation',
    count: int(p, 'count', 'manifest.progress', 0),
    trainingSeconds: num(p, 'trainingSeconds', 'manifest.progress'),
  };
  if (progress.trainingSeconds < 0) bad('manifest.progress.trainingSeconds must be >= 0');

  const base: ManifestBase = {
    formatVersion: 1,
    player,
    supportedSizes,
    weightsFile,
    weightBytes: int(o, 'weightBytes', 'manifest', 0),
    sha256,
    sizeCapBytes: int(o, 'sizeCapBytes', 'manifest', 1),
    seed,
    trainedAt,
    progress,
    experimental: bool(o, 'experimental', 'manifest'),
  };

  if (kind === 'policy-value') {
    const layersRaw = o.layers;
    if (!Array.isArray(layersRaw)) return bad('manifest.layers must be an array');
    const policy = asObject(o.policy, 'manifest.policy');
    exactKeys(policy, ['passMinTurn'], 'manifest.policy');
    return {
      ...base,
      kind,
      encodingVersion: str(o, 'encodingVersion', 'manifest'),
      layers: layersRaw.map((l, i) => parseLayer(l, `manifest.layers[${i}]`)),
      policy: { passMinTurn: int(policy, 'passMinTurn', 'manifest.policy', 0) },
    };
  }

  const search = asObject(o.search, 'manifest.search');
  exactKeys(search, ['radius', 'maxCandidates'], 'manifest.search');
  if (kind === 'afterstate-value') {
    const layersRaw = o.layers;
    if (!Array.isArray(layersRaw)) return bad('manifest.layers must be an array');
    const policy = asObject(o.policy, 'manifest.policy');
    exactKeys(policy, ['passMinTurn'], 'manifest.policy');
    if (o.valuePerspective !== VALUE_PERSPECTIVE) bad(`manifest.valuePerspective must be ${VALUE_PERSPECTIVE}`);
    const [rMin, rMax] = AFTERSTATE_RADIUS_RANGE;
    const [cMin, cMax] = AFTERSTATE_MAX_CANDIDATES_RANGE;
    const radius = int(search, 'radius', 'manifest.search', rMin);
    const maxCandidates = int(search, 'maxCandidates', 'manifest.search', cMin);
    if (radius > rMax) bad(`manifest.search.radius must be in ${rMin}..${rMax}`);
    if (maxCandidates > cMax) bad(`manifest.search.maxCandidates must be in ${cMin}..${cMax}`);
    return {
      ...base,
      kind,
      encodingVersion: str(o, 'encodingVersion', 'manifest'),
      layers: layersRaw.map((l, i) => parseLayer(l, `manifest.layers[${i}]`)),
      search: { radius, maxCandidates },
      policy: { passMinTurn: int(policy, 'passMinTurn', 'manifest.policy', 0) },
      valuePerspective: VALUE_PERSPECTIVE,
    };
  }
  return {
    ...base,
    kind,
    featureSetVersion: str(o, 'featureSetVersion', 'manifest'),
    weightCount: int(o, 'weightCount', 'manifest', 1),
    search: {
      radius: int(search, 'radius', 'manifest.search', 1),
      maxCandidates: int(search, 'maxCandidates', 'manifest.search', 1),
    },
  };
}

/**
 * Strict manifest parser. Rejects unknown or missing fields, wrong types, non-finite numbers,
 * unsupported `formatVersion` and kind, malformed `sha256` and unsupported sizes.
 * Never throws.
 */
export function parseManifest(text: string): ManifestParseResult {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (e) {
    return { ok: false, reason: 'parse-failed', detail: `manifest is not valid JSON: ${(e as Error).message}` };
  }
  try {
    return { ok: true, manifest: parseValue(raw) };
  } catch (e) {
    if (e instanceof ManifestError) return { ok: false, reason: e.reason, detail: e.message };
    return { ok: false, reason: 'parse-failed', detail: String(e) };
  }
}

/** Returns a list of problems with a manifest object (empty when valid). Checks field values only. */
export function validateManifest(m: ModelManifest): string[] {
  const problems: string[] = [];
  // Round trip through the strict parser so that one set of rules defines validity.
  let text: string;
  try {
    text = serializeManifest(m);
  } catch (e) {
    return [`manifest cannot be serialized: ${(e as Error).message}`];
  }
  const r = parseManifest(text);
  if (!r.ok) problems.push(r.detail);
  if (new Set(m.supportedSizes).size !== m.supportedSizes.length) problems.push('supportedSizes has duplicates');
  return problems;
}

function orderedLayer(l: LayerSpec): LayerSpec {
  switch (l.kind) {
    case 'stem':
      return { kind: 'stem', kernel: l.kernel, in: l.in, out: l.out };
    case 'res-block':
      return { kind: 'res-block', kernel: l.kernel, channels: l.channels };
    case 'policy-head':
      return { kind: 'policy-head', kernel: l.kernel, in: l.in };
    case 'value-head':
      return { kind: 'value-head', in: l.in, hidden: l.hidden };
  }
}

/** Canonical manifest text: fixed key order, two-space indentation, trailing newline. */
export function serializeManifest(m: ModelManifest): string {
  const head = {
    formatVersion: m.formatVersion,
    kind: m.kind,
    player: m.player,
    supportedSizes: [...m.supportedSizes],
    weightsFile: m.weightsFile,
    weightBytes: m.weightBytes,
    sha256: m.sha256,
    sizeCapBytes: m.sizeCapBytes,
    seed: m.seed,
    trainedAt: m.trainedAt,
    progress: {
      unit: m.progress.unit,
      count: m.progress.count,
      trainingSeconds: m.progress.trainingSeconds,
    },
    experimental: m.experimental,
  };
  const tail =
    m.kind === 'policy-value'
      ? {
          encodingVersion: m.encodingVersion,
          layers: m.layers.map(orderedLayer),
          policy: { passMinTurn: m.policy.passMinTurn },
        }
      : m.kind === 'afterstate-value'
        ? {
            encodingVersion: m.encodingVersion,
            layers: m.layers.map(orderedLayer),
            search: { radius: m.search.radius, maxCandidates: m.search.maxCandidates },
            policy: { passMinTurn: m.policy.passMinTurn },
            valuePerspective: m.valuePerspective,
          }
      : {
          featureSetVersion: m.featureSetVersion,
          weightCount: m.weightCount,
          search: { radius: m.search.radius, maxCandidates: m.search.maxCandidates },
        };
  return JSON.stringify({ ...head, ...tail }, null, 2) + '\n';
}
