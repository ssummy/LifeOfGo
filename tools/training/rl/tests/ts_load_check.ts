// Helper for test_export.py: loads an exported artifact with the shared TypeScript loader and prints the
// outputs of buildPolicyValueModel for the inputs in a JSON file.
// Usage: tsx ts_load_check.ts <artifactDir> <inputs.json>
import { readFileSync } from 'node:fs';
import { buildPolicyValueModel, fsSource, loadArtifact, SIZE_CAP_BYTES } from '@go-life/learned';

const [dir, inputsPath] = process.argv.slice(2);
const inputs = JSON.parse(readFileSync(inputsPath!, 'utf8')) as { size: number; input: number[] }[];

const r = await loadArtifact(fsSource(dir!), {
  player: 'rl-bot',
  kind: 'policy-value',
  sizeCapBytes: SIZE_CAP_BYTES['rl-bot'],
});
if (!r.ok) {
  console.log(JSON.stringify({ ok: false, reason: r.reason, detail: r.detail }));
  process.exit(0);
}
if (r.model.manifest.kind !== 'policy-value') throw new Error('unexpected manifest kind');
const model = buildPolicyValueModel(r.model.manifest, r.model.weights);
const outputs = inputs.map(({ size, input }) => {
  const o = model.forward(Float32Array.from(input), size, { value: true });
  return { logits: Array.from(o.logits), pass: o.pass, value: o.value };
});
console.log(JSON.stringify({ ok: true, outputs }));
