import { sha256Hex } from '../sha256';
import { validateArchitecture, weightCount } from './layers';
import {
  parseManifest,
  type HeuristicManifest,
  type LearnedPlayerId,
  type ModelKind,
  type PolicyValueManifest,
} from './manifest';
import { utf8Encode, type ArtifactSource } from './source';
import { decodeWeights } from './weights';

export const ENCODING_VERSION = 'enc-v1';
export const FEATURE_SET_PREFIX = 'feat-v1/';
export const FEATURE_COUNT_MIN = 20;
export const FEATURE_COUNT_MAX = 50;

/** Reasons a model cannot be used. The client adds further reasons for runtime problems. */
export type LoadFailureReason =
  | 'fetch-failed'
  | 'parse-failed'
  | 'format-version'
  | 'kind-mismatch'
  | 'owner-mismatch'
  | 'size-cap'
  | 'byte-length'
  | 'checksum'
  | 'encoding-version'
  | 'feature-set'
  | 'weight-length'
  | 'architecture';

export type LoadedModel =
  | { manifest: PolicyValueManifest; weights: Float32Array }
  | { manifest: HeuristicManifest; weights: Float32Array };

export interface LoadExpectation {
  player: LearnedPlayerId;
  kind: ModelKind;
  sizeCapBytes: number;
}

export type LoadResult =
  | { ok: true; model: LoadedModel }
  | { ok: false; reason: LoadFailureReason; detail: string };

const fail = (reason: LoadFailureReason, detail: string): LoadResult => ({ ok: false, reason, detail });

/** Parses `feat-v1/L`; returns L or null. */
export function parseFeatureSetVersion(v: string): number | null {
  if (!v.startsWith(FEATURE_SET_PREFIX)) return null;
  const rest = v.slice(FEATURE_SET_PREFIX.length);
  if (!/^\d+$/.test(rest)) return null;
  const n = Number(rest);
  return n >= FEATURE_COUNT_MIN && n <= FEATURE_COUNT_MAX ? n : null;
}

/** Loads and verifies an artifact. Cheap checks run before the weight file is read. Never rejects. */
export async function loadArtifact(source: ArtifactSource, expected: LoadExpectation): Promise<LoadResult> {
  let text: string;
  try {
    text = await source.readText('manifest.json');
  } catch (e) {
    return fail('fetch-failed', `manifest.json could not be read: ${(e as Error).message}`);
  }
  const parsed = parseManifest(text);
  if (!parsed.ok) return fail(parsed.reason, parsed.detail);
  const manifest = parsed.manifest;

  if (manifest.kind !== expected.kind) {
    return fail('kind-mismatch', `manifest kind ${manifest.kind} is not ${expected.kind}`);
  }
  if (manifest.player !== expected.player) {
    return fail('owner-mismatch', `manifest belongs to ${manifest.player}, not ${expected.player}`);
  }

  const manifestBytes = utf8Encode(text).length;
  const total = manifestBytes + manifest.weightBytes;
  if (total > expected.sizeCapBytes) {
    return fail('size-cap', `artifact is ${total} bytes, above the ${expected.sizeCapBytes} byte cap`);
  }

  let expectedCount: number;
  if (manifest.kind === 'policy-value') {
    if (manifest.encodingVersion !== ENCODING_VERSION) {
      return fail('encoding-version', `encoding ${manifest.encodingVersion} is not ${ENCODING_VERSION}`);
    }
    const arch = validateArchitecture(manifest.layers, manifestBytes);
    if (!arch.ok) return fail('architecture', arch.detail);
    expectedCount = weightCount(manifest.layers);
  } else {
    const l = parseFeatureSetVersion(manifest.featureSetVersion);
    if (l === null) return fail('feature-set', `unsupported feature set ${manifest.featureSetVersion}`);
    if (manifest.weightCount !== l) {
      return fail('weight-length', `weightCount ${manifest.weightCount} differs from the feature count ${l}`);
    }
    expectedCount = l;
  }

  let bytes: Uint8Array;
  try {
    bytes = await source.readBytes(manifest.weightsFile);
  } catch (e) {
    return fail('fetch-failed', `${manifest.weightsFile} could not be read: ${(e as Error).message}`);
  }
  if (bytes.byteLength !== manifest.weightBytes || bytes.byteLength !== expectedCount * 4) {
    return fail(
      'byte-length',
      `weight file has ${bytes.byteLength} bytes, manifest says ${manifest.weightBytes}, layout needs ${expectedCount * 4}`,
    );
  }
  const digest = sha256Hex(bytes);
  if (digest !== manifest.sha256) return fail('checksum', 'weight file SHA-256 does not match the manifest');

  const weights = decodeWeights(bytes);
  return { ok: true, model: { manifest, weights } as LoadedModel };
}
