import { SIZE_CAP_BYTES } from '../constants';
import { sha256Hex } from '../sha256';
import { FEATURE_SET_PREFIX, parseFeatureSetVersion } from './loader';
import { validateAfterstateArchitecture, validateArchitecture, weightCount } from './layers';
import {
  AFTERSTATE_MAX_CANDIDATES_RANGE,
  AFTERSTATE_RADIUS_RANGE,
  serializeManifest,
  validateManifest,
  type AfterstateValueManifest,
  type HeuristicManifest,
  type ModelManifest,
  type PolicyValueManifest,
} from './manifest';
import { utf8Encode, type ArtifactSink } from './source';
import { encodeWeights } from './weights';

export const MANIFEST_FILE = 'manifest.json';
export const WEIGHTS_FILE = 'weights.bin';

type FilledByExporter = 'formatVersion' | 'weightsFile' | 'weightBytes' | 'sha256' | 'sizeCapBytes' | 'experimental';
type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

/** Manifest fields the caller supplies. The exporter fills in the rest. */
export type ManifestFields = DistributiveOmit<ModelManifest, FilledByExporter>;

export interface ExportRequest {
  manifest: ManifestFields;
  weights: ArrayLike<number>;
}

/**
 * Writes `manifest.json` and `weights.bin` to the sink and returns the manifest. Computes `weightBytes` and
 * `sha256`, enforces the size cap and the architecture limits, and writes `experimental: true`.
 * Throws an `Error` with a readable message when the request is invalid; nothing is written in that case.
 */
export async function exportArtifact(sink: ArtifactSink, req: ExportRequest): Promise<ModelManifest> {
  const { weights } = req;
  for (let i = 0; i < weights.length; i++) {
    if (!Number.isFinite(weights[i] as number)) throw new Error(`weight ${i} is not finite`);
  }
  const bytes = encodeWeights(weights);

  const common = {
    formatVersion: 1 as const,
    weightsFile: WEIGHTS_FILE,
    weightBytes: bytes.length,
    sha256: sha256Hex(bytes),
    experimental: true,
  };
  const f = req.manifest;
  let manifest: ModelManifest;
  if (f.kind === 'afterstate-value') {
    if (f.player !== 'rl-bot') throw new Error('afterstate-value artifacts belong to rl-bot');
    const m: AfterstateValueManifest = { ...f, ...common, sizeCapBytes: SIZE_CAP_BYTES['rl-bot'] };
    const arch = validateAfterstateArchitecture(m.layers);
    if (!arch.ok) throw new Error(`invalid architecture: ${arch.detail}`);
    if (weights.length !== weightCount(m.layers)) {
      throw new Error(`expected ${weightCount(m.layers)} weights for the layers, got ${weights.length}`);
    }
    const { radius, maxCandidates } = m.search;
    if (radius < AFTERSTATE_RADIUS_RANGE[0] || radius > AFTERSTATE_RADIUS_RANGE[1]) {
      throw new Error(`search.radius must be in ${AFTERSTATE_RADIUS_RANGE.join('..')}`);
    }
    if (maxCandidates < AFTERSTATE_MAX_CANDIDATES_RANGE[0] || maxCandidates > AFTERSTATE_MAX_CANDIDATES_RANGE[1]) {
      throw new Error(`search.maxCandidates must be in ${AFTERSTATE_MAX_CANDIDATES_RANGE.join('..')}`);
    }
    manifest = m;
  } else if (f.kind === 'policy-value') {
    if (f.player !== 'rl-bot') throw new Error('policy-value artifacts belong to rl-bot');
    const m: PolicyValueManifest = { ...f, ...common, sizeCapBytes: SIZE_CAP_BYTES['rl-bot'] };
    const arch = validateArchitecture(m.layers);
    if (!arch.ok) throw new Error(`invalid architecture: ${arch.detail}`);
    if (weights.length !== weightCount(m.layers)) {
      throw new Error(`expected ${weightCount(m.layers)} weights for the layers, got ${weights.length}`);
    }
    manifest = m;
  } else {
    if (f.player !== 'evo-bot') throw new Error('heuristic-weights artifacts belong to evo-bot');
    const m: HeuristicManifest = { ...f, ...common, sizeCapBytes: SIZE_CAP_BYTES['evo-bot'] };
    const l = parseFeatureSetVersion(m.featureSetVersion);
    if (l === null) throw new Error(`featureSetVersion must look like ${FEATURE_SET_PREFIX}L with L in 20..50`);
    if (m.weightCount !== l || weights.length !== l) {
      throw new Error(`weightCount and weight length must both equal ${l}`);
    }
    manifest = m;
  }

  const problems = validateManifest(manifest);
  if (problems.length > 0) throw new Error(`invalid manifest: ${problems.join('; ')}`);

  const text = serializeManifest(manifest);
  const total = utf8Encode(text).length + bytes.length;
  if (total > manifest.sizeCapBytes) {
    throw new Error(`artifact is ${total} bytes, above the ${manifest.sizeCapBytes} byte cap`);
  }

  await sink.writeBytes(WEIGHTS_FILE, bytes);
  await sink.writeText(MANIFEST_FILE, text);
  return manifest;
}
