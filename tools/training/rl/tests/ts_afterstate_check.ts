// Helper for test_export.py: loads an exported afterstate-value artifact with the shared TypeScript loader,
// re-exports it with the TypeScript exporter (same weights, same metadata) and reports whether the bytes are
// equal, then prints the outputs of buildAfterstateValueModel for the inputs in a JSON file.
// Usage: tsx ts_afterstate_check.ts <artifactDir> <inputs.json>
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  buildAfterstateValueModel,
  exportArtifact,
  fsSource,
  loadArtifact,
  memorySource,
  SIZE_CAP_BYTES,
} from '@go-life/learned';

const [dir, inputsPath] = process.argv.slice(2);
const inputs = JSON.parse(readFileSync(inputsPath!, 'utf8')) as { size: number; input: number[] }[];

const r = await loadArtifact(fsSource(dir!), {
  player: 'rl-bot',
  kind: 'afterstate-value',
  sizeCapBytes: SIZE_CAP_BYTES['rl-bot'],
});
if (!r.ok) {
  console.log(JSON.stringify({ ok: false, reason: r.reason, detail: r.detail }));
  process.exit(0);
}
if (r.model.manifest.kind !== 'afterstate-value') throw new Error('unexpected manifest kind');

const sink = memorySource();
await exportArtifact(sink, { manifest: r.model.manifest, weights: r.model.weights });
const sameBytes = (a: Uint8Array, b: Uint8Array): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
const bytesEqual = {
  weights: sameBytes(await sink.readBytes('weights.bin'), new Uint8Array(readFileSync(join(dir!, 'weights.bin')))),
  manifest: sameBytes(await sink.readBytes('manifest.json'), new Uint8Array(readFileSync(join(dir!, 'manifest.json')))),
};

const model = buildAfterstateValueModel(r.model.manifest, r.model.weights);
const values = inputs.map(({ size, input }) => model.forward(Float32Array.from(input), size));
console.log(JSON.stringify({ ok: true, bytesEqual, values }));
